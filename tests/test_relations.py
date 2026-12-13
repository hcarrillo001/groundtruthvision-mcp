"""Relationships: "backpack on top of a chair", what plain detection can't do."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruthvision_mcp.drone import DroneState                       # noqa: E402
from groundtruthvision_mcp.perception import Detection, Verdict          # noqa: E402
from groundtruthvision_mcp.relations import (RelationDetector, geometry,  # noqa: E402
                                             parse_relation)

CHAIR = (0.20, 0.40, 0.45, 0.95)
ON_CHAIR = (0.25, 0.22, 0.40, 0.55)       # bottom edge rests on the seat
ON_FLOOR = (0.65, 0.75, 0.80, 0.97)       # off to the side, on the floor


def test_parse_relation():
    r = parse_relation("black backpack on top of a chair")
    assert (r.subject, r.relation, r.words, r.reference) == \
        ("black backpack", "on", "on top of", "a chair")
    assert parse_relation("kid holding a red ball").relation == "holding"
    assert parse_relation("cup next to the laptop").relation == "beside"
    assert parse_relation("dog under the table").relation == "under"
    assert parse_relation("kid in a grey shirt") is None          # clothing, not a place
    assert parse_relation("toy in the box").relation == "in"
    assert parse_relation("blue backpack") is None
    assert parse_relation("person wearing glasses") is None


def test_geometry():
    assert geometry("on", ON_CHAIR, CHAIR) == 1.0
    assert geometry("on", ON_FLOOR, CHAIR) == 0.0
    assert geometry("under", ON_CHAIR, CHAIR) == 0.0
    assert geometry("beside", ON_FLOOR, CHAIR) == 1.0
    assert geometry("left", ON_CHAIR, ON_FLOOR) == 1.0
    assert geometry("behind", ON_CHAIR, CHAIR) is None             # a flat picture can't tell


class Still:
    def __init__(self, frame):
        self.frame, self.state = frame, DroneState(flying=True, z=80)

    def capture(self, tag=""):
        return self.frame


class Boxes:
    """Stands in for YOLO: two backpacks and one chair."""
    def detect(self, drone, query):
        f = drone.capture()
        if "backpack" in query:
            return [Detection("backpack", 0.9, 0, 100, f, box=ON_FLOOR),
                    Detection("backpack", 0.8, 0, 100, f, box=ON_CHAIR)]
        if "chair" in query:
            return [Detection("chair", 0.85, 0, 150, f, box=CHAIR)]
        return []


class Judge:
    """Says yes when it is shown both a backpack and a chair (it sees the crop)."""
    model = "stand-in"

    def __init__(self):
        self.seen = []

    def verify(self, frame, query, ref=None):
        self.seen.append(frame)
        return Verdict(True, 0.9, "backpack resting on the chair seat", 0.01, self.model)


def _frame(tmp_path):
    from PIL import Image
    f = tmp_path / "room.png"
    Image.new("RGB", (640, 480), (220, 215, 205)).save(f)
    return str(f)


def test_backpack_on_chair_found_floor_one_skipped(tmp_path):
    pairs = []
    judge = Judge()
    det = RelationDetector(Boxes(), judge, on_pair=lambda s, o, g: pairs.append((s, g)))
    (d,) = det.detect(Still(_frame(tmp_path)), "backpack on top of a chair")
    assert d.box == ON_CHAIR and d.ref["reference_box"] == CHAIR
    assert (ON_FLOOR, 0.0) in pairs                       # geometry ruled it out
    assert judge.seen and det.calls == 1                  # one judge call, not two
    x0, y0, x1, y1 = d.ref["context_box"]                 # the judge saw both things
    assert x0 <= CHAIR[0] and y1 >= CHAIR[3] and y0 <= ON_CHAIR[1]


def test_unboxable_reference_gets_a_wide_crop(tmp_path):
    judge = Judge()
    found = RelationDetector(Boxes(), judge).detect(Still(_frame(tmp_path)),
                                                     "backpack on the floor")
    assert found and found[0].ref["reference_box"] is None
    x0, y0, x1, y1 = found[0].ref["context_box"]
    bx = found[0].box
    assert (x1 - x0) > (bx[2] - bx[0]) * 2                # surroundings in view
