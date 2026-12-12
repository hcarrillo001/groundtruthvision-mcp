"""Camera mode: real pictures, nothing flies. Uses the sim photos as the
"camera", so no webcam, network or API key is needed."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruthvision_mcp.camera import CameraDrone                # noqa: E402
from groundtruthvision_mcp.mission import Mission                   # noqa: E402
from groundtruthvision_mcp.perception import Verdict, WholeFrameDetector  # noqa: E402
from groundtruthvision_mcp.safety import FlightBox, Limits, SafetyGate    # noqa: E402

PHOTOS = ROOT / "sim/photos"


class FileNameVerifier:
    """Stands in for retriEVAL: a frame matches when every word of the query is
    in its file name (blue_backpack.png matches "blue backpack")."""
    model = "filename"

    def verify(self, frame, query, ref=None):
        name = Path(frame).stem.replace("_", " ")
        ok = all(w in name.split() for w in query.lower().split())
        return Verdict(ok, 0.9 if ok else 0.1, f"frame is {name}", 0.5, self.model)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "views"
    d.mkdir()
    for i, name in enumerate(["empty_room", "black_backpack", "blue_backpack", "couch"]):
        shutil.copy(PHOTOS / f"{name}.png", d / f"{i}_{name}.png")
    return d


def mission(drone, tmp_path, verifier=None):
    gate = SafetyGate(FlightBox.around(0, 0, 200, 200), Limits())
    return Mission(drone, gate, WholeFrameDetector(), verifier or FileNameVerifier(),
                   runs_dir=str(tmp_path / "runs"), goal="find the blue backpack")


def test_folder_steps_through_photos(folder, tmp_path):
    d = CameraDrone(str(folder), frames_dir=str(tmp_path / "f"))
    assert d.kind == "folder"
    assert d.capture().endswith("0_empty_room.png")
    d.takeoff()
    d.rotate(45)
    assert d.capture().endswith("1_black_backpack.png")
    for _ in range(10):
        d.rotate(45)
    assert d.capture().endswith("3_couch.png")       # stays on the last photo


def test_scan_rejects_lookalike_and_confirms_target(folder, tmp_path):
    m = mission(CameraDrone(str(folder), frames_dir=str(tmp_path / "f")), tmp_path)
    m.takeoff()
    r = m.scan_for("blue backpack")
    assert r["found"] is True
    assert r["frame"].endswith("2_blue_backpack.png")
    rejected = [x["candidate"]["frame"] for x in r["rejected"]]
    assert any(f.endswith("1_black_backpack.png") for f in rejected)
    a = m.approach("blue backpack")
    assert a["arrived"] is True and a["moved_cm"] == 0
    m.land()
    rep = m.report("Found the blue backpack.")
    assert Path(rep["log"]).is_file()
    assert any(i["src"].endswith("2_blue_backpack.png") for i in rep["retrieval_case"]["images"])


def test_whole_frame_detector_needs_flight(folder, tmp_path):
    d = CameraDrone(str(folder), frames_dir=str(tmp_path / "f"))
    assert WholeFrameDetector().detect(d, "blue backpack") == []
    d.takeoff()
    (det,) = WholeFrameDetector().detect(d, "blue backpack")
    assert det.label == "backpack" and det.confidence >= 0.4


def test_safety_gate_still_applies(folder, tmp_path):
    m = mission(CameraDrone(str(folder), frames_dir=str(tmp_path / "f")), tmp_path)
    assert m.move("forward", 50)["ok"] is False        # not flying
    m.takeoff()
    assert m.move("forward", 200)["ok"] is False       # past the wall margin of a 400 cm box


def test_bad_source_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="webcam index"):
        CameraDrone(str(tmp_path / "nope.mp4"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No photos"):
        CameraDrone(str(empty))


def test_video_plays_along_mission_clock(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(100):                               # 10 s: brightness = second * 25
        w.write(np.full((48, 64, 3), (i // 10) * 25, np.uint8))
    w.release()

    d = CameraDrone(str(path), frames_dir=str(tmp_path / "f"))
    assert d.kind == "video"
    d.takeoff()                                        # clock 2 s
    first = cv2.imread(d.capture("a"))
    d.rotate(360)                                      # +4 s at 90 deg/s
    later = cv2.imread(d.capture("b"))
    assert abs(int(first.mean()) - 50) <= 6
    assert abs(int(later.mean()) - 150) <= 6
    d.close()


def test_server_builds_camera_mission(folder, tmp_path, monkeypatch):
    monkeypatch.setenv("DRONE_DRIVER", "camera")
    monkeypatch.setenv("DRONE_CAMERA", str(folder))
    monkeypatch.setenv("DRONE_DETECTOR", "frame")
    monkeypatch.setenv("DRONE_VERIFIER", "sim")
    monkeypatch.setenv("DRONE_RUNS_DIR", str(tmp_path / "runs"))
    from groundtruthvision_mcp import server
    monkeypatch.setattr(server, "_mission", None)
    r = server.start_mission("find the blue backpack")
    assert r["ok"] is True and "warning" in r          # sim verifier can't judge real photos
    assert type(server.mission().drone).__name__ == "CameraDrone"

    monkeypatch.setenv("DRONE_CAMERA", str(tmp_path / "missing"))
    r = server.start_mission("again")
    assert r["ok"] is False and "DRONE_CAMERA" in r["error"]
