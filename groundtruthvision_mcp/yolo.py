"""Tier-1 detector for real pictures: two YOLO models, each where it is strongest.

- People and common animals (and the other everyday things in the COCO set:
  person, dog, cat, bird, horse, cup, chair, ...) go to a standard YOLO model
  trained on exactly those classes. It finds them far more reliably than an
  open-vocabulary model, especially people in odd poses, kids, and pets.
- Anything else ("backpack" is in COCO too, but "drone", "toolbox", "plant pot"
  are not) goes to YOLO-World, which is told the word to look for.

Words are mapped to the class to box: "kid", "man", "toddler" -> person;
"puppy", "labrador" -> dog; "kitten" -> cat. The evaluator then judges the
details ("a kid in a grey shirt") on each box's crop.

Needs `pip install ultralytics`; weights download on first use
(yolo11s.pt ~19 MB, yolov8s-worldv2.pt ~25 MB). Override with
DRONE_COCO_WEIGHTS and YOLO_WORLD_WEIGHTS.

Distance is a rough estimate from how tall the object looks in the frame, so
approach() moves in steps and re-checks rather than trusting one number.
"""
from __future__ import annotations

import math
import os

from .perception import Detection, object_noun

FOV = 82.0                                   # Tello horizontal field of view
TYPICAL_HEIGHT_CM = float(os.environ.get("DRONE_TARGET_HEIGHT_CM", "45"))

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush"]

_PEOPLE = "person people human humans kid kids child children boy boys girl girls man men " \
          "woman women adult adults baby babies toddler toddlers teen teenager guy lady " \
          "someone somebody player runner hiker"
_DOGS = "dog dogs puppy puppies pup pups doggy labrador retriever lab poodle beagle bulldog " \
        "terrier shepherd husky corgi dachshund chihuahua pug rottweiler boxer collie spaniel"
_CATS = "cat cats kitten kittens kitty tabby"
_BIRDS = "bird birds pigeon pigeons crow crows sparrow robin parrot seagull gull duck ducks " \
         "goose geese chicken chickens hen owl hawk eagle"
SYNONYMS = {**{w: "person" for w in _PEOPLE.split()},
            **{w: "dog" for w in _DOGS.split()},
            **{w: "cat" for w in _CATS.split()},
            **{w: "bird" for w in _BIRDS.split()},
            "pony": "horse", "foal": "horse", "lamb": "sheep", "calf": "cow", "cattle": "cow",
            "sofa": "couch", "phone": "cell phone", "plant": "potted plant", "table": "dining table",
            "television": "tv", "ball": "sports ball", "bike": "bicycle", "mug": "cup",
            "bag": "handbag", "purse": "handbag", "teddy": "teddy bear"}
# a word for a person still reads as a person, so PERSON_WORDS stays for callers
PERSON_WORDS = {w for w, c in SYNONYMS.items() if c == "person"} | {"person"}

HEIGHT_CM = {"person": 150.0, "dog": 50.0, "cat": 30.0, "bird": 20.0, "horse": 160.0,
             "cow": 140.0, "sheep": 80.0, "backpack": 45.0}


def detector_class(noun: str) -> str:
    """The class to box for an object noun from a target."""
    return SYNONYMS.get(noun, noun)


def target_class(target: str) -> str:
    """The class to box for a whole target: "kid in a grey shirt" -> person,
    "brown teddy bear" -> teddy bear (not the animal), "blue backpack" -> backpack."""
    import re
    from .perception import _LINKS
    words = re.findall(r"[a-z][a-z-]*", target.lower())
    for i, w in enumerate(words):
        if w in _LINKS and i > 0:
            words = words[:i]
            break
    if len(words) >= 2:
        two = " ".join(words[-2:])
        if two in COCO or two in SYNONYMS:
            return detector_class(two)
    return detector_class(words[-1]) if words else object_noun(target)


class YoloWorldDetector:
    """Standard YOLO for COCO classes (people, animals, everyday objects),
    YOLO-World for anything else. Each model loads the first time it is needed."""

    def __init__(self, weights: str | None = None, min_conf: float = 0.15,
                 coco_weights: str | None = None, coco_min_conf: float = 0.25):
        self.world_weights = weights or os.environ.get("YOLO_WORLD_WEIGHTS", "yolov8s-worldv2.pt")
        self.coco_weights = coco_weights or os.environ.get("DRONE_COCO_WEIGHTS", "yolo11s.pt")
        self.min_conf, self.coco_min_conf = min_conf, coco_min_conf
        self._world = self._coco = None
        self._classes = None

    # -- models ------------------------------------------------------------------
    def _coco_model(self):
        if self._coco is None:
            from ultralytics import YOLO       # imported lazily: only real pictures need it
            self._coco = YOLO(self.coco_weights)
        return self._coco

    def _world_model(self, classes):
        if self._world is None:
            from ultralytics import YOLOWorld
            self._world = YOLOWorld(self.world_weights)
        if self._classes != classes:
            self._world.set_classes(classes)
            self._classes = classes
        return self._world

    def _run(self, image, classes):
        """[(class, conf, (x0, y0, x1, y1) in pixels)], plus the frame size."""
        coco = [c for c in classes if c in COCO]
        world = [c for c in classes if c not in COCO]
        found, size = [], None
        if coco:
            r = self._coco_model().predict(image, classes=[COCO.index(c) for c in coco],
                                           conf=self.coco_min_conf, verbose=False)[0]
            size = r.orig_shape
            for box, conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                      r.boxes.cls.tolist()):
                found.append((COCO[int(cls)], conf, tuple(box)))
        if world:
            r = self._world_model(world).predict(image, conf=self.min_conf, verbose=False)[0]
            size = r.orig_shape
            for box, conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                      r.boxes.cls.tolist()):
                found.append((world[int(cls)], conf, tuple(box)))
        return found, size

    # -- the Detector interface ------------------------------------------------------
    def detect(self, drone, query: str):
        """Candidates for one target; the verifier checks the details."""
        noun = target_class(query)
        frame = drone.capture("detect")
        found, size = self._run(frame, [noun])
        if not found:
            return []
        h, w = size
        focal = (w / 2) / math.tan(math.radians(FOV / 2))
        out = []
        for label, conf, (x0, y0, x1, y1) in found:
            angle = ((x0 + x1) / 2 / w - 0.5) * FOV
            dist = HEIGHT_CM.get(label, TYPICAL_HEIGHT_CM) * focal / max(1.0, y1 - y0)
            out.append(Detection(label, round(conf, 2), round(angle, 1), round(dist), frame,
                                 box=(round(x0 / w, 4), round(y0 / h, 4),
                                      round(x1 / w, 4), round(y1 / h, 4))))
        return sorted(out, key=lambda d: -d.confidence)

    def boxes(self, image, targets):
        """All boxes for several targets at once, for live overlays.
        `image` is a path or a PIL image. Boxes are fractions of the frame."""
        classes = sorted({target_class(t) for t in targets if t.strip()})
        if not classes:
            return []
        found, size = self._run(image, classes)
        if not found:
            return []
        h, w = size
        return sorted(({"label": label, "confidence": round(conf, 2),
                        "box": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]}
                       for label, conf, (x0, y0, x1, y1) in found),
                      key=lambda d: -d["confidence"])
