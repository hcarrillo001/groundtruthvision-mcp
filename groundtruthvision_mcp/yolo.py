"""Tier-1 detector for real flights: YOLO-World, an open-vocabulary detector.

You give it the words to look for ("backpack") instead of retraining it, and it
runs fast enough for live video. UNTESTED here: it needs `pip install ultralytics`
and downloads its weights on first use.

Distance is a rough estimate from how tall the object looks in the frame, so
approach() moves in steps and re-checks rather than trusting one number.
"""
from __future__ import annotations

import math
import os

from .perception import Detection, object_noun

FOV = 82.0                                   # Tello horizontal field of view
TYPICAL_HEIGHT_CM = float(os.environ.get("DRONE_TARGET_HEIGHT_CM", "45"))

# YOLO-World finds "person" far more reliably than "kid", "man" or "girl", so
# every word for a person is boxed as a person; the evaluator then judges the
# details ("a kid", "in a grey shirt") on the crop.
PERSON_WORDS = {"person", "people", "human", "humans", "kid", "kids", "child", "children",
                "boy", "boys", "girl", "girls", "man", "men", "woman", "women", "adult",
                "adults", "baby", "toddler", "teen", "teenager", "guy", "lady", "someone"}
HEIGHT_CM = {"person": 150.0}                # rough, for the distance estimate


def detector_class(noun: str) -> str:
    """The class YOLO-World is asked for, for an object noun from a target."""
    return "person" if noun in PERSON_WORDS else noun


class YoloWorldDetector:
    def __init__(self, weights: str | None = None, min_conf: float = 0.15):
        from ultralytics import YOLOWorld    # imported lazily: only real flights need it
        self.model = YOLOWorld(weights or os.environ.get("YOLO_WORLD_WEIGHTS", "yolov8s-world.pt"))
        self.min_conf = min_conf
        self._classes = None

    def detect(self, drone, query: str):
        # YOLO-World is told the object type; the verifier checks the details
        noun = detector_class(object_noun(query))
        if self._classes != [noun]:
            self.model.set_classes([noun])
            self._classes = [noun]
        frame = drone.capture("detect")
        result = self.model.predict(frame, verbose=False)[0]
        h, w = result.orig_shape
        focal = (w / 2) / math.tan(math.radians(FOV / 2))
        out = []
        for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            if conf < self.min_conf:
                continue
            x0, y0, x1, y1 = box
            angle = ((x0 + x1) / 2 / w - 0.5) * FOV
            dist = HEIGHT_CM.get(noun, TYPICAL_HEIGHT_CM) * focal / max(1.0, y1 - y0)
            out.append(Detection(noun, round(conf, 2), round(angle, 1), round(dist), frame,
                                 box=(round(x0 / w, 4), round(y0 / h, 4),
                                      round(x1 / w, 4), round(y1 / h, 4))))
        return sorted(out, key=lambda d: -d.confidence)

    def boxes(self, image, nouns):
        """All boxes for several object types in one pass, for live overlays.
        `image` is a path or a PIL image. Boxes are fractions of the frame."""
        nouns = sorted({detector_class(n) for n in nouns if n})
        if not nouns:
            return []
        if self._classes != nouns:
            self.model.set_classes(nouns)
            self._classes = nouns
        result = self.model.predict(image, verbose=False)[0]
        h, w = result.orig_shape
        out = []
        for box, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                  result.boxes.cls.tolist()):
            if conf < self.min_conf:
                continue
            x0, y0, x1, y1 = box
            out.append({"label": nouns[int(cls)], "confidence": round(conf, 2),
                        "box": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]})
        return sorted(out, key=lambda d: -d["confidence"])
