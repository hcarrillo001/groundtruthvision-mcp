"""Recognition by evaluation: find an object with the evaluator alone, no YOLO.

The evaluator (retriEVAL, or a vision model judge) is the only thing that looks.
It is asked the same question about smaller and smaller parts of the frame, and
the search follows the score:

  1. The whole frame: "is there a kid in a grey shirt?" If not, look a little
     closer anyway (a small or distant target can be missed in a big frame):
     check the five tiles of the first split. Nothing there: not present.
  2. Split the region into five overlapping tiles (four corners and the
     centre), ask about each, and move into the best one.
  3. Stop when zooming in no longer helps: the best tile scores clearly lower
     than the region it came from, which means the tile has become smaller than
     the target. The last region that still scored high is the box.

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
                 give_up: float = 0.1, on_step: Optional[Callable] = None):
        self.verifier = verifier
        self.present_at = present_at   # a score at least this means "it's in here"
        self.depth = depth             # zoom levels below the whole frame
        self.tile_size = tile_size
        self.give_up = give_up         # stop zooming when the best tile scores this much lower
        self.on_step = on_step         # on_step(box, verdict, level): to show the search live
        self.calls = 0

    def _ask(self, frame: str, region, query: str, level: int):
        image = frame if region == FULL else crop_frame(frame, region, pad=0.0)
        v = self.verifier.verify(image, query)
        self.calls += 1
        if self.on_step:
            self.on_step(region, v, level)
        return v, image

    def detect(self, drone, query: str) -> List[Detection]:
        if not drone.state.flying:
            return []
        self.calls = 0
        t0 = time.perf_counter()
        frame = drone.capture("search")
        best_v, best_img = self._ask(frame, FULL, query, 0)
        region = FULL
        if best_v.confidence < self.present_at:
            # look closer once before giving up: small targets hide in big frames
            found = [(r, *self._ask(frame, r, query, 1)) for r in tiles(FULL, self.tile_size)]
            r, v, img = max(found, key=lambda f: f[1].confidence)
            if v.confidence < self.present_at:
                return []
            region, best_v, best_img = r, v, img
        level = 1 if region != FULL else 0
        while level < self.depth:
            found = [(r, *self._ask(frame, r, query, level + 1))
                     for r in tiles(region, self.tile_size)]
            r, v, img = max(found, key=lambda f: f[1].confidence)
            if v.confidence < self.present_at or v.confidence < best_v.confidence - self.give_up:
                break                  # the tiles got smaller than the target
            region, best_v, best_img = r, v, img
            level += 1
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
