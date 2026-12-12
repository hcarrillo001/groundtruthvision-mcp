"""Test GroundTruthVision on this computer's camera before flying: runs the same
mission Claude would (take off, scan, verify each candidate, approach, land,
report), but nothing flies and every picture is real.

    pip install opencv-python                       # webcam or video
    python camera_test.py "blue backpack"           # built-in webcam
    python camera_test.py "blue backpack" --source clip.mp4
    python camera_test.py "blue backpack" --source my_photos/

With the webcam, hold the target (and a look-alike) in view while it scans.
Set the evaluator as for the MCP server (RETRIEVAL_SERVER + RETRIEVAL_JUDGE, or
DRONE_VERIFIER=ollama / openai); the simulator's stand-in can't judge real photos.
Frames and the flight log are saved under runs/.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from groundtruthvision_mcp import use_system_certificates
    use_system_certificates()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", help='what to look for, e.g. "blue backpack"')
    ap.add_argument("--source", default=os.environ.get("DRONE_CAMERA", "0"),
                    help="webcam index (default 0), a video file, or a folder of photos")
    ap.add_argument("--detector", choices=["yolo", "frame"],
                    help="yolo needs ultralytics; frame sends whole frames to the evaluator")
    ap.add_argument("--step", type=int, default=45, help="degrees per scan step")
    a = ap.parse_args()

    os.environ["DRONE_DRIVER"] = "camera"
    os.environ["DRONE_CAMERA"] = a.source
    if a.detector:
        os.environ["DRONE_DETECTOR"] = a.detector

    from groundtruthvision_mcp import server
    start = server.start_mission(f"find the {a.target}")
    show("start", start)
    if not start.get("ok"):
        return 1
    m = server.mission()
    print(f"camera: {m.drone.kind} {a.source} | detector: {type(m.detector).__name__} "
          f"| evaluator: {start['evaluator']}")
    if start.get("warning"):
        print("WARNING: " + start["warning"])

    show("takeoff", m.takeoff())
    scan = m.scan_for(a.target, a.step)
    for r in scan.get("rejected", []):
        v = r["verify"]
        print(f"  rejected  score {v.get('confidence')}  {v.get('why', '')}")
    if scan.get("found"):
        v = scan["verify"]
        print(f"  CONFIRMED score {v['confidence']}  {v['why']}\n  frame: {scan['frame']}")
        show("approach", m.approach(a.target))
    else:
        print(f"  not found: {scan.get('error') or scan.get('refused') or 'no candidate confirmed'}")
    show("land", m.land())

    summary = (f"Found the {a.target}." if scan.get("found")
               else f"Did not find the {a.target}.")
    rep = m.report(summary)
    print(f"\nreport: {summary!r} accepted={rep.get('accepted')}  log: {rep['log']}")
    if rep.get("next"):
        print("  " + rep["next"])
    if hasattr(m.drone, "close"):
        m.drone.close()
    return 0


def show(step, r):
    keep = {k: v for k, v in r.items() if k not in ("status", "retrieval_case", "how", "warning")}
    print(f"{step}: {json.dumps(keep)}")


if __name__ == "__main__":
    sys.exit(main())
