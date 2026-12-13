"""Recognition by evaluation: the evaluator alone finds the target by zooming in."""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruthvision_mcp.drone import DroneState                 # noqa: E402
from groundtruthvision_mcp.evalsearch import EvalSearchDetector, tiles  # noqa: E402
from groundtruthvision_mcp.perception import Verdict               # noqa: E402


class Still:
    def __init__(self, frame):
        self.frame, self.state = frame, DroneState(flying=True, z=80)

    def capture(self, tag=""):
        return self.frame


class BlueShareJudge:
    """Scores how much of the image is the blue target: a stand-in judge whose
    score rises as the view closes in on the object."""
    model = "blue-share"

    def __init__(self):
        self.calls = 0

    def verify(self, frame, query, ref=None):
        from PIL import Image
        self.calls += 1
        im = Image.open(frame).convert("RGB").resize((64, 48))
        raw = im.tobytes()
        px = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
        share = sum(1 for r, g, b in px if b > r + 60) / len(px)
        score = min(1.0, share * 6)
        return Verdict(score >= 0.5, score, f"blue covers {share:.0%}", 0.01, self.model)


def scene(tmp_path, where):
    from PIL import Image
    im = Image.new("RGB", (640, 480), (225, 220, 210))
    if where:
        x, y = where
        im.paste((30, 70, 220), (x, y, x + 90, y + 110))
    f = tmp_path / "scene.png"
    im.save(f)
    return str(f)


def test_tiles_cover_the_region():
    t = tiles((0, 0, 1, 1), 0.6)
    assert len(t) == 5 and t[0] == (0, 0, 0.6, 0.6) and t[3] == (0.4, 0.4, 1.0, 1.0)


def test_search_zooms_in_on_the_target(tmp_path):
    frame = scene(tmp_path, (480, 300))             # bottom right
    judge, steps = BlueShareJudge(), []
    det = EvalSearchDetector(judge, on_step=lambda r, v, lvl: steps.append((r, lvl)))
    (d,) = det.detect(Still(frame), "blue backpack")
    x0, y0, x1, y1 = d.box
    cx, cy = (480 + 45) / 640, (300 + 55) / 480
    assert x0 <= cx <= x1 and y0 <= cy <= y1        # the box holds the target
    assert (x1 - x0) * (y1 - y0) < 0.2              # and is much smaller than the frame
    assert d.ref["verdict"].match and d.ref["calls"] == judge.calls == len(steps)
    assert judge.calls <= 16


def test_absent_target_costs_few_calls(tmp_path):
    judge = BlueShareJudge()
    assert EvalSearchDetector(judge).detect(Still(scene(tmp_path, None)), "blue backpack") == []
    assert judge.calls == 6                          # whole frame + one closer look


def test_mission_reuses_the_search_verdict(tmp_path):
    from groundtruthvision_mcp.mission import Mission
    from groundtruthvision_mcp.safety import FlightBox, SafetyGate
    frame = scene(tmp_path, (100, 80))
    judge = BlueShareJudge()

    class FrameDrone(Still):
        def takeoff(self):
            self.state.flying = True

        def rotate(self, d):
            pass

        def hover(self, s):
            pass

    drone = FrameDrone(frame)
    search = EvalSearchDetector(judge)
    m = Mission(drone, SafetyGate(FlightBox.around(0, 0, 200, 200)), search,
                judge, runs_dir=str(tmp_path / "runs"))
    r = m.scan_for("blue backpack")
    assert r["found"] is True and r["verify"]["confirmed"] is True
    assert judge.calls == search.calls               # verify reused the search's verdict


def test_small_far_target_is_found_by_following_a_rising_score(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (1280, 480), (225, 220, 210))
    im.paste((30, 70, 220), (1100, 300, 1150, 360))       # ~0.5% of the frame
    f = tmp_path / "wide.png"
    im.save(f)
    judge = BlueShareJudge()
    (d,) = EvalSearchDetector(judge).detect(Still(str(f)), "blue backpack")
    x0, y0, x1, y1 = d.box
    assert x0 <= 1125 / 1280 <= x1 and y0 <= 330 / 480 <= y1


class SureNoJudge:
    """Like gemma3:4b in Oversight: answers "no" with confidence 0.6 to every
    view ("fairly sure it's not there")."""
    model = "sure-no"

    def __init__(self):
        self.calls = 0

    def verify(self, frame, query, ref=None):
        self.calls += 1
        return Verdict(False, 0.6, "no such thing", 0.01, self.model)


def test_a_confident_no_is_not_a_yes(tmp_path):
    from groundtruthvision_mcp.perception import presence
    assert presence(Verdict(False, 0.6, "", 0, "m")) == 0.4
    assert presence(Verdict(False, 0.1, "", 0, "m")) == 0.1
    assert presence(Verdict(True, 0.8, "", 0, "m")) == 0.8
    judge = SureNoJudge()
    found = EvalSearchDetector(judge).detect(Still(scene(tmp_path, None)), "kid with blue pants")
    assert found == []
    assert judge.calls == 6          # whole frame + one level of tiles, not 16 looks
