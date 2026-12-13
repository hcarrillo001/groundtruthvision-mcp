"""Recognition by evaluation: find an object with the evaluator alone, no YOLO.

The evaluator (retriEVAL, or a vision model judge) is the only thing that looks.
It is asked the same question about smaller and smaller parts of the frame, and
the search follows the score:

  1. The whole frame: "is there a kid in a grey shirt?"
  2. Split the region into five overlapping tiles (four corners and the
     centre), ask about each, and move into the best one.
  3. Before the target is seen, keep zooming while the score rises: a small or
     distant target fills more of a smaller tile, so a rising score means
     something is there. A flat score means it isn't (6 looks, then stop).
  4. Once seen, stop when zooming in no longer helps: the best tile scores
     clearly lower, so the tile has become smaller than the target. The last
     region that still scored high is the box.

It needs no list of classes, so it finds anything that can be described in
words ("the dog's red ball", "my blue water bottle"), and every box comes with
the evaluator's reason. It costs about 6-16 evaluator calls, so it is for a
hovering drone, not live video.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional

from .perception import Detection, crop_frame, object_noun

FULL = (0.0, 0.0, 1.0, 1.0)


def tiles(region, size: float = 0.6):
    """Five overlapping tiles of a region: four corners and the centre, each
    `size` of the region's width and height."""
    x0, y0, x1, y1 = region
    w, h = (x1 - x0) * size, (y1 - y0) * size
    xs = (x0, x1 - w, x0 + (x1 - x0 - w) / 2)
    ys = (y0, y1 - h, y0 + (y1 - y0 - h) / 2)
    out = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[0], ys[1]), (xs[1], ys[1]), (xs[2], ys[2])]
    return [tuple(round(v, 4) for v in (x, y, x + w, y + h)) for x, y in out]


class EvalSearchDetector:
    """A Detector built only from a Verifier. Returns at most one candidate per
    target (the region the search settled on), with the verdict that found it
    in `ref`, so it need not be judged twice."""

    def __init__(self, verifier, present_at: float = 0.5, depth: int = 3, tile_size: float = 0.6,
                 give_up: float = 0.1, rising: float = 0.05, on_step: Optional[Callable] = None):
        self.verifier = verifier
        self.present_at = present_at   # a score at least this means "it's in here"
        self.depth = depth             # zoom levels below the whole frame
        self.tile_size = tile_size
        self.give_up = give_up         # stop zooming when the best tile scores this much lower
        self.rising = rising           # before it's seen: keep zooming while the score rises this much
        self.on_step = on_step         # on_step(box, verdict, level): to show the search live
        self.calls = 0

    def _ask(self, frame: str, region, query: str, level: int):
        image = frame if region == FULL else crop_frame(frame, region, pad=0.0)
        v = self.verifier.verify(image, query)
        self.calls += 1
        if self.on_step:
            self.on_step(region, v, level)
        return v, image

    def _rising(self, before: float, after: float) -> bool:
        """A closer look helps: the score rose by `rising`, or by half again
        (a small target's score grows by multiplying as tiles shrink around it)."""
        return after >= before + self.rising or (after >= 0.05 and after >= before * 1.5)

    def detect(self, drone, query: str) -> List[Detection]:
        if not drone.state.flying:
            return []
        self.calls = 0
        t0 = time.perf_counter()
        frame = drone.capture("search")
        best_v, best_img = self._ask(frame, FULL, query, 0)
        region, level, accepted = FULL, 0, []
        while level < self.depth:
            found = [(r, *self._ask(frame, r, query, level + 1))
                     for r in tiles(region, self.tile_size)]
            r, v, img = max(found, key=lambda f: f[1].confidence)
            if best_v.confidence >= self.present_at:
                # tracking a target we've seen: stop once the tiles cut it
                if v.confidence < self.present_at or v.confidence < best_v.confidence - self.give_up:
                    break
            elif not self._rising(best_v.confidence, v.confidence):
                break                  # not seen, and looking closer doesn't help: absent
            region, best_v, best_img, accepted = r, v, img, found
            level += 1
        if best_v.confidence < self.present_at:
            return []
        # one tile can cut the target and still pass; every tile at the final
        # level that scored as well covers the rest of it
        hits = [r for r, v, _ in accepted
                if v.confidence >= max(self.present_at, best_v.confidence - self.give_up)]
        if len(hits) > 1:
            region = (min(h[0] for h in hits), min(h[1] for h in hits),
                      max(h[2] for h in hits), max(h[3] for h in hits))
        x0, y0, x1, y1 = region
        angle = ((x0 + x1) / 2 - 0.5) * 82.0
        return [Detection(object_noun(query), round(best_v.confidence, 2), round(angle, 1),
                          _distance(region, query), best_img,
                          ref={"query": query, "verdict": best_v, "calls": self.calls,
                               "seconds": round(time.perf_counter() - t0, 2)},
                          box=region)]


def _distance(region, query) -> float:
    """Rough, from how much of the frame's height the target fills."""
    import math
    try:
        from .yolo import HEIGHT_CM, TYPICAL_HEIGHT_CM, target_class
        height = HEIGHT_CM.get(target_class(query), TYPICAL_HEIGHT_CM)
    except Exception:
        height = 45.0
    frac = max(0.05, region[3] - region[1])
    # vertical field of view about 62 degrees on a 4:3 camera
    return round(height / (2 * frac * math.tan(math.radians(31))))


class SmartDetector:
    """YOLO when it can, the evaluator's own search when it can't.

    - The target is something YOLO knows (person, dog, cup, ...): YOLO boxes,
      each judged on its crop. A confirmed box is returned straight away.
    - YOLO found nothing, none of its boxes passed, or the target is outside
      YOLO's classes ("the toy drone", "the dog's red ball"): eval search.

    Every candidate it returns has already been judged (`ref["verdict"]`), so
    missions and Oversight don't judge it twice."""

    def __init__(self, verifier, yolo=None, on_step=None, on_candidate=None, on_pair=None,
                 confirm_at: float = 0.7):
        self.verifier, self.yolo = verifier, yolo
        self.search = EvalSearchDetector(verifier, on_step=on_step)
        self.on_candidate = on_candidate      # on_candidate(detection, verdict): YOLO box judged
        self.on_pair = on_pair                # on_pair(subject_box, reference_box, geometry)
        self.confirm_at = confirm_at
        self.route = ""                       # "yolo" or "eval": how the last target was found
        self.rejected: list = []              # YOLO boxes the judge turned down, last detect

    def detect(self, drone, query: str) -> List[Detection]:
        from .relations import RelationDetector, parse_relation
        from .yolo import COCO, target_class
        self.rejected = []
        if self.yolo is not None and parse_relation(query):
            # "backpack on top of a chair": both things boxed, geometry, judge sees both
            rel = RelationDetector(self.yolo, self.verifier, on_pair=self.on_pair,
                                   on_candidate=self.on_candidate, confirm_at=self.confirm_at)
            found = rel.detect(drone, query)
            if found and found[0].ref["verdict"].match and \
                    found[0].ref["verdict"].confidence >= self.confirm_at:
                self.route = "relation"
                return found[:1]
            self.rejected = found
        elif self.yolo is not None and target_class(query) in COCO:
            for d in self.yolo.detect(drone, query)[:3]:
                img = crop_frame(d.frame, d.box) if d.box else d.frame
                v = self.verifier.verify(img, query)
                if self.on_candidate:
                    self.on_candidate(d, v)
                d.frame, d.ref = img, {"query": query, "verdict": v, "route": "yolo"}
                if v.match and v.confidence >= self.confirm_at:
                    self.route = "yolo"
                    return [d]
                self.rejected.append(d)
        self.route = "eval"
        found = self.search.detect(drone, query)
        for d in found:
            d.ref["route"] = "eval"
        return found or self.rejected[:1]     # a judged rejection still shows what was seen
