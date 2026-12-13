"""Oversight: the checks behind the camera page, without a browser."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruthvision_mcp.perception import Verdict        # noqa: E402
from groundtruthvision_mcp.oversight import Bench           # noqa: E402

PHOTO = (ROOT / "sim/photos/blue_backpack.png").read_bytes()


class ColourJudge:
    """Says yes only to blue, like a judge looking at the blue backpack photo."""
    model = "colour"

    def verify(self, frame, query, ref=None):
        ok = "blue" in query
        return Verdict(ok, 0.9 if ok else 0.2, "blue" if ok else "not that colour", 0.4, self.model)


def test_check_confirms_target_rejects_lookalike(tmp_path):
    b = Bench(tmp_path)
    b._verifiers[("colour", "")] = ColourJudge()
    out = b.check(PHOTO, ["blue backpack", "black backpack", " "], "colour")
    blue, black = out["results"]
    assert blue["confirmed"] is True and blue["score"] == 0.9 and blue["candidates"] == 1
    assert black["confirmed"] is False and black["why"] == "not that colour"
    assert Path(out["frame"]).read_bytes() == PHOTO
    log = (tmp_path / "checks.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["results"][0]["target"] == "blue backpack"


def test_evaluator_errors_are_reported_not_raised(tmp_path):
    class Down:
        def verify(self, *a, **k):
            raise ConnectionError("Ollama is not running")
    b = Bench(tmp_path)
    b._verifiers[("down", "")] = Down()
    (r,) = b.check(PHOTO, ["blue backpack"], "down")["results"]
    assert r["confirmed"] is False and "not running" in r["error"]


def test_needs_a_target(tmp_path):
    with pytest.raises(ValueError):
        Bench(tmp_path).check(PHOTO, ["", "  "], "sim")


# ---- boxes: each candidate judged on its own crop ----------------------------------

class TwoBoxYolo:
    """Stands in for YOLO-World: two backpacks, left and right."""
    BOXES = [(0.1, 0.2, 0.4, 0.8), (0.6, 0.2, 0.9, 0.8)]

    def detect(self, drone, query):
        from groundtruthvision_mcp.perception import Detection
        f = drone.capture()
        return [Detection("backpack", 0.8, 0, 150, f, box=b) for b in self.BOXES]

    def boxes(self, image, nouns):
        return [{"label": "backpack", "confidence": 0.8, "box": list(b)} for b in self.BOXES]


class CropColourJudge:
    """Looks at the crop it is given: blue if the blue channel dominates."""
    model = "crop-colour"

    def __init__(self):
        self.seen = []

    def verify(self, frame, query, ref=None):
        from PIL import Image, ImageStat
        self.seen.append(frame)
        r, g, b = ImageStat.Stat(Image.open(frame).convert("RGB")).mean
        ok = ("blue" in query) == (b > r + 25)
        return Verdict(ok, 0.9 if ok else 0.1, "", 0.1, self.model)


def _two_backpacks():
    import io
    from PIL import Image
    im = Image.new("RGB", (200, 100), (230, 225, 215))
    im.paste((20, 20, 25), (25, 25, 75, 75))       # black, left
    im.paste((30, 80, 220), (125, 25, 175, 75))    # blue, right
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_each_box_gets_its_own_verdict(tmp_path):
    b = Bench(tmp_path)
    b._detectors["yolo"] = TwoBoxYolo()
    judge = b._verifiers[("crop", "")] = CropColourJudge()
    events = b.listen()
    out = b.check(_two_backpacks(), ["blue backpack"], "crop", detector="yolo")
    (row,) = out["results"]
    assert row["confirmed"] is True
    left, right = row["boxes"]
    assert left["confirmed"] is False and right["confirmed"] is True
    assert all("-crop-" in f for f in judge.seen)            # judged crops, not the frame
    kinds = []
    while not events.empty():
        kinds.append(events.get()["kind"])
    assert kinds.count("box_verdict") == 2


def test_live_boxes(tmp_path):
    b = Bench(tmp_path)
    b._detectors["yolo"] = TwoBoxYolo()
    out = b.live_boxes(_two_backpacks(), ["blue backpack"], "yolo")
    assert len(out["boxes"]) == 2 and out["boxes"][0]["label"] == "backpack"
    assert "note" in b.live_boxes(_two_backpacks(), ["blue backpack"], "frame")


def test_old_frames_are_pruned(tmp_path, monkeypatch):
    b = Bench(tmp_path)
    monkeypatch.setattr(Bench, "KEEP_FRAMES", 3)
    for i in range(6):
        p = Path(b.save_frame(PHOTO))
        p.rename(p.with_name(f"0000{i}-{p.name}"))                     # make the order certain
        Path(p.with_name(f"0000{i}-{p.stem}-crop-ab.jpg")).write_bytes(b"x")
    b._prune()
    names = sorted(f.name for f in (tmp_path / "frames").iterdir())
    assert len([n for n in names if "-crop-" not in n]) == 3
    assert all(n.startswith(("00003", "00004", "00005")) for n in names)


def test_object_noun():
    from groundtruthvision_mcp.perception import object_noun
    assert object_noun("blue backpack") == "backpack"
    assert object_noun("person wearing glasses") == "person"
    assert object_noun("Person without glasses") == "person"
    assert object_noun("backpack on the couch") == "backpack"
    assert object_noun("red cup") == "cup"


def test_people_and_animals_map_to_strong_classes():
    from groundtruthvision_mcp.yolo import COCO, target_class
    cases = {"kid with grey shirt": "person", "man wearing glasses": "person",
             "toddler": "person", "golden retriever": "dog", "black puppy": "dog",
             "orange kitten on the couch": "cat", "pigeon": "bird", "brown teddy bear": "teddy bear",
             "grizzly bear": "bear", "blue backpack": "backpack", "red drone": "drone",
             "white cell phone": "cell phone", "green plant": "potted plant"}
    for target, cls in cases.items():
        assert target_class(target) == cls, target
    assert "drone" not in COCO                                   # goes to YOLO-World


def test_small_crops_are_enlarged(tmp_path):
    from PIL import Image
    from groundtruthvision_mcp.oversight import crop
    f = tmp_path / "f.png"
    Image.new("RGB", (640, 480), (200, 200, 200)).save(f)
    small = Image.open(crop(str(f), (0.45, 0.45, 0.55, 0.6)))       # ~64x72 px box
    assert min(small.size) >= 200
    big = Image.open(crop(str(f), (0.1, 0.1, 0.9, 0.9)))
    assert min(big.size) >= 448


def test_verdict_parsing_keeps_what_was_seen():
    from groundtruthvision_mcp.perception import _parse_verdict
    v = _parse_verdict('{"seen": "a kid in a light grey t-shirt", "match": "true", '
                       '"confidence": 0.85, "why": "kid and grey shirt both visible"}', 1.0, "m")
    assert v.match is True and v.confidence == 0.85 and "light grey" in v.why


def test_changing_targets_stops_a_running_check(tmp_path):
    """A small local model can take minutes per check; new targets must not wait for it."""
    b = Bench(tmp_path)

    class SlowJudge:
        model = "slow"
        calls = 0

        def verify(self, frame, query, ref=None):
            SlowJudge.calls += 1
            if SlowJudge.calls == 2:
                b.cancel()           # the user typed new targets mid-search
            return Verdict(False, 0.3, "not here", 0.01, self.model)

    b._verifiers[("slow", "")] = SlowJudge()
    out = b.check(PHOTO, ["kid with blue pants", "red ball"], "slow", detector="eval")
    assert out["cancelled"] is True
    assert out["results"] == [] and SlowJudge.calls == 2


def test_several_models_judge_the_same_frame(tmp_path):
    """'gemma3:4b, moondream' in the Model box: every model judges every target."""
    b = Bench(tmp_path)

    class Named:
        def __init__(self, model, says):
            self.model, self.says = model, says

        def verify(self, frame, query, ref=None):
            return Verdict(self.says, 0.9 if self.says else 0.2, "", 0.1, self.model)

    b._verifiers[("x", "big")] = Named("big", True)
    b._verifiers[("x", "tiny")] = Named("tiny", False)
    seen = b.listen()
    out = b.check(PHOTO, ["blue backpack"], "x", model="big, tiny")
    rows = {r["judge"]: r["confirmed"] for r in out["results"]}
    assert rows == {"big": True, "tiny": False}
    events = []
    while not seen.empty():
        events.append(seen.get())
    frame = next(e for e in events if e["kind"] == "frame")
    assert frame["judges"] == ["big", "tiny"]
    assert {e["judge"] for e in events if e["kind"] == "verdict"} == {"big", "tiny"}


def test_short_answers_and_plain_yes_no(monkeypatch):
    from groundtruthvision_mcp.perception import OllamaVerifier, _parse_verdict
    assert _parse_verdict("Yes.", 1, "moondream").match is True
    v = _parse_verdict("No, it is a red chair.", 1, "moondream")
    assert v.match is False and v.confidence == 0.25
    sent = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": '{"match": true, "confidence": 0.8}'}}).encode()

    def fake_urlopen(req, timeout=0):
        sent.update(json.loads(req.data))
        return Resp()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    photo = str(ROOT / "sim/photos/blue_backpack.png")
    v = OllamaVerifier(model="moondream", short=True).verify(photo, "blue backpack")
    assert v.match and v.confidence == 0.8
    assert sent["keep_alive"] == "30m" and sent["options"]["num_predict"] == 80
    assert "describe" not in sent["messages"][0]["content"].lower()
    assert sent["messages"][0]["content"].startswith("Is this in the image: blue backpack")


def test_live_judge_checks_one_tracked_box(tmp_path):
    """Live video: YOLO tags each box with the targets it could be; the judge
    then checks one box at a time on its own crop."""
    b = Bench(tmp_path)
    b._detectors["yolo"] = TwoBoxYolo()
    b._verifiers[("crop", "")] = CropColourJudge()
    boxes = b.live_boxes(_two_backpacks(), ["blue backpack", "kid in grey shirt"], "yolo")["boxes"]
    assert all(x["targets"] == ["blue backpack"] for x in boxes)   # not the person target
    left, right = (b.judge_box(_two_backpacks(), x["box"], "blue backpack", "crop", track=i)
                   for i, x in enumerate(boxes))
    assert left["confirmed"] is False and right["confirmed"] is True and right["track"] == 1
    with pytest.raises(ValueError):
        b.judge_box(_two_backpacks(), None, "blue backpack", "crop")


def test_ollama_model_is_one_you_have(monkeypatch):
    from groundtruthvision_mcp import perception
    monkeypatch.delenv("OLLAMA_VISION_MODEL", raising=False)
    monkeypatch.setattr(perception, "installed_ollama_models",
                        lambda url=None: ["moondream:latest", "gemma3:4b", "llama3:8b"])
    assert perception.pick_ollama_model() == "gemma3:4b"
    assert perception.OllamaVerifier().model == "gemma3:4b"
    monkeypatch.setenv("OLLAMA_VISION_MODEL", "moondream")
    assert perception.pick_ollama_model() == "moondream"


def test_missing_ollama_model_says_what_to_do(monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from groundtruthvision_mcp import perception

    def not_found(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", not_found)
    monkeypatch.setattr(perception, "installed_ollama_models", lambda url=None: ["gemma3:4b"])
    v = perception.OllamaVerifier(model="qwen3-vl:4b")
    with pytest.raises(RuntimeError) as e:
        v.verify(str(ROOT / "sim/photos/blue_backpack.png"), "blue backpack")
    assert "qwen3-vl:4b" in str(e.value) and "gemma3:4b" in str(e.value)


def test_two_things_in_one_line_become_two_targets(tmp_path):
    from groundtruthvision_mcp.perception import split_targets
    assert split_targets(["man with glasses and kid with blue pants."]) == \
        ["man with glasses", "kid with blue pants"]
    one = "kid with white shirt with letters blue and red"
    assert split_targets([one, " ", "backpack on top of a chair"]) == [one, "backpack on top of a chair"]
    b = Bench(tmp_path)
    b._verifiers[("colour", "")] = ColourJudge()
    out = b.check(PHOTO, ["blue backpack and black backpack"], "colour")
    assert [r["target"] for r in out["results"]] == ["blue backpack", "black backpack"]


def test_threshold_turns_a_weak_yes_into_maybe(tmp_path):
    b = Bench(tmp_path)
    b._detectors["yolo"] = TwoBoxYolo()

    class WeakYes:
        model = "weak"

        def verify(self, frame, query, ref=None):
            return Verdict(True, 0.75, "looks like it", 0.1, self.model)

    b._verifiers[("weak", "")] = WeakYes()
    box = TwoBoxYolo.BOXES[0]
    at70 = b.judge_box(_two_backpacks(), box, "blue backpack", "weak")
    at90 = b.judge_box(_two_backpacks(), box, "blue backpack", "weak", confirm_at=90)
    assert at70["confirmed"] is True and at70["decision"] == "confirmed"
    assert at90["confirmed"] is False and at90["decision"] == "uncertain" and at90["confirm_at"] == 0.9
    row = b.check(PHOTO, ["blue backpack"], "weak", confirm_at=0.95)["results"][0]
    assert row["confirmed"] is False and row["decision"] == "uncertain"
