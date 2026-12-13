"""Relationships: "backpack on top of a chair", "kid holding a red ball",
"cup next to the laptop". What plain detection can't do.

A detector names things. A relationship needs two things and how they sit
together, and the judge needs to see both. So:

  1. split the target: "backpack on top of a chair" -> backpack | on top of | chair
  2. the detector finds every backpack and every chair
  3. geometry, instantly: could this backpack be on top of this chair? (bottom
     edge resting in the chair's upper part, overlapping it sideways). Pairs
     that can't be right are dropped without a judge call
  4. the judge sees a crop holding BOTH boxes and the whole sentence, and
     checks every part, the relationship included
  5. when the reference can't be boxed ("on the floor", "on the desk"), the
     judge gets a wide crop around the subject, so the surroundings are in view

Boxes are (x0, y0, x1, y1) fractions of the frame, y growing downwards.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .perception import Detection, crop_frame

# longest first, so "on top of" wins over "on"
RELATIONS = {
    "on top of": "on", "sitting on": "on", "lying on": "on", "resting on": "on", "on": "on",
    "under": "under", "underneath": "under", "beneath": "under", "below": "under",
    "above": "above", "over": "above",
    "next to": "beside", "beside": "beside", "by": "beside", "near": "beside",
    "close to": "beside",
    "inside": "in", "in": "in", "within": "in",
    "holding": "holding", "carrying": "holding",
    "to the left of": "left", "left of": "left", "on the left of": "left",
    "to the right of": "right", "right of": "right", "on the right of": "right",
    "in front of": "front", "behind": "behind",
}
# "in" as a relation only for places, not clothing: "kid in a grey shirt" is an attribute
CLOTHING = {"shirt", "t-shirt", "tshirt", "hoodie", "jacket", "coat", "dress", "sweater", "hat",
            "cap", "jeans", "pants", "shorts", "skirt", "uniform", "costume", "glasses", "top",
            "suit", "scarf", "boots", "shoes", "pajamas", "colour", "color", "red", "blue",
            "green", "black", "white", "grey", "gray", "yellow", "pink", "purple", "orange",
            "brown"}


@dataclass
class Relation:
    subject: str        # "backpack"
    relation: str       # normalised: on, under, above, beside, in, holding, left, right, front, behind
    words: str          # as written: "on top of"
    reference: str      # "a chair"


def parse_relation(target: str) -> Optional[Relation]:
    """Split "backpack on top of a chair". None when the target has no relationship."""
    text = " ".join(target.lower().split())
    for phrase in sorted(RELATIONS, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(phrase)}\b", text)
        if not m or m.start() == 0:
            continue
        subject, reference = text[:m.start()].strip(), text[m.end():].strip()
        if not subject or not reference:
            continue
        if RELATIONS[phrase] == "in" and set(reference.split()) & CLOTHING:
            continue          # "in a grey shirt" describes the subject
        return Relation(subject, RELATIONS[phrase], phrase, reference)
    return None


def _overlap_x(a, b) -> float:
    """How much of the narrower box overlaps the other sideways, 0..1."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    return w / max(1e-6, min(a[2] - a[0], b[2] - b[0]))


def _overlap_y(a, b) -> float:
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return h / max(1e-6, min(a[3] - a[1], b[3] - b[1]))


def geometry(relation: str, s, o) -> Optional[float]:
    """Could subject box `s` stand in `relation` to reference box `o`?
    1.0 plausible, 0.0 impossible, None when a flat picture can't tell
    (in front of / behind): the judge decides."""
    sw, sh = s[2] - s[0], s[3] - s[1]
    ow, oh = o[2] - o[0], o[3] - o[1]
    scx, scy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    ocx, ocy = (o[0] + o[2]) / 2, (o[1] + o[3]) / 2
    if relation == "on":
        # the subject's bottom edge rests in the top part of the reference, overlapping it
        rests = o[1] - 0.15 * oh <= s[3] <= o[1] + 0.65 * oh
        return float(rests and scy < ocy and _overlap_x(s, o) >= 0.3)
    if relation == "under":
        return float(scy > ocy and s[1] >= o[1] + 0.3 * oh and _overlap_x(s, o) >= 0.3)
    if relation == "above":
        return float(s[3] <= o[1] + 0.25 * oh and _overlap_x(s, o) >= 0.2)
    if relation == "beside":
        gap = max(0.0, max(s[0], o[0]) - min(s[2], o[2]))
        return float(gap <= max(sw, ow) * 1.2 and _overlap_y(s, o) >= 0.2)
    if relation == "in":
        inside = (max(0.0, min(s[2], o[2]) - max(s[0], o[0])) *
                  max(0.0, min(s[3], o[3]) - max(s[1], o[1]))) / max(1e-6, sw * sh)
        return float(inside >= 0.6)
    if relation == "holding":
        return float(_overlap_x(s, o) > 0 and _overlap_y(s, o) > 0)
    if relation == "left":
        return float(scx < ocx)
    if relation == "right":
        return float(scx > ocx)
    return None


def union(a, b, pad: float = 0.08):
    return (max(0.0, min(a[0], b[0]) - pad), max(0.0, min(a[1], b[1]) - pad),
            min(1.0, max(a[2], b[2]) + pad), min(1.0, max(a[3], b[3]) + pad))


def widen(box, k: float = 1.0):
    """The box grown by `k` times its size on every side: its surroundings."""
    w, h = box[2] - box[0], box[3] - box[1]
    return (max(0.0, box[0] - w * k), max(0.0, box[1] - h * k),
            min(1.0, box[2] + w * k), min(1.0, box[3] + h * k))


class RelationDetector:
    """Finds "<subject> <relation> <reference>" with a box detector for the
    two things, geometry for where they are, and the judge for the rest.

    Returns judged candidates (`ref["verdict"]`), best first; each carries the
    subject box, the reference box it was paired with, and the geometry."""

    def __init__(self, detector, verifier, on_pair=None, on_candidate=None,
                 confirm_at: float = 0.7, max_pairs: int = 3):
        self.detector, self.verifier = detector, verifier
        self.on_pair = on_pair              # on_pair(subject_box, reference_box, geometry)
        self.on_candidate = on_candidate    # on_candidate(detection, verdict)
        self.confirm_at, self.max_pairs = confirm_at, max_pairs
        self.calls = 0

    def detect(self, drone, query: str) -> List[Detection]:
        rel = parse_relation(query)
        if rel is None:
            return []
        self.calls = 0
        subjects = [d for d in self.detector.detect(drone, rel.subject) if d.box]
        if not subjects:
            return []
        references = [d for d in self.detector.detect(drone, rel.reference) if d.box]
        pairs = []
        for s in subjects[:4]:
            if references:
                for o in references[:4]:
                    if s.box == o.box:
                        continue            # the same thing can't be on itself
                    g = geometry(rel.relation, s.box, o.box)
                    if self.on_pair:
                        self.on_pair(s.box, o.box, g)
                    if g is None or g > 0:
                        pairs.append((s, o, 1.0 if g is None else g))
            else:
                pairs.append((s, None, None))   # can't box "the floor": judge on the surroundings
        pairs.sort(key=lambda p: -(p[0].confidence * (p[1].confidence if p[1] else 0.5)))
        out = []
        for s, o, g in pairs[:self.max_pairs]:
            region = union(s.box, o.box) if o else widen(s.box)
            img = crop_frame(s.frame, region, pad=0.0)
            v = self.verifier.verify(img, query)
            self.calls += 1
            d = Detection(s.label, s.confidence, s.angle, s.distance_cm, img, box=s.box,
                          ref={"query": query, "verdict": v, "route": "relation",
                               "reference_box": o.box if o else None, "geometry": g,
                               "relation": rel.words, "context_box": region})
            if self.on_candidate:
                self.on_candidate(d, v)
            out.append(d)
            if v.match and v.confidence >= self.confirm_at:
                break
        return sorted(out, key=lambda d: -d.ref["verdict"].confidence)
