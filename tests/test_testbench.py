"""Test bench: the checks behind the camera page, without a browser."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruthvision_mcp.perception import Verdict        # noqa: E402
from groundtruthvision_mcp.testbench import Bench           # noqa: E402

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
