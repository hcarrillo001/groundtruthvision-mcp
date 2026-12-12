"""Test bench: a local web page that shows your computer's camera and runs the
drone's checks on what it sees, live, before anything flies.

    python testbench.py                 # then open http://localhost:8765

For each frame it runs the same two tiers as a mission: the detector finds
candidates (YOLO-World, or the whole frame), then the evaluator checks each
target against them. List a target and its look-alike ("blue backpack",
"black backpack") to see whether the evaluator tells them apart, and switch
evaluators (retriEVAL, a local Ollama model, a cloud model) to compare score
and speed. Every check is appended to runs/testbench/checks.jsonl.

The camera is read by the browser, so it works with any webcam the browser can
use and needs no OpenCV. Only stdlib: no web framework.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .drone import DroneState
from .perception import (OllamaVerifier, OpenAIVisionVerifier, SimVerifier,
                         WholeFrameDetector)

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).resolve().parent / "testbench.html"


class _Still:
    """Just enough of a drone for a detector: hovering, with one frame."""

    def __init__(self, frame: str):
        self.frame = frame
        self.state = DroneState(flying=True, z=80.0)

    def capture(self, tag: str = "") -> str:
        return self.frame

    def visible(self):
        return []


class Bench:
    def __init__(self, out_dir: str | Path | None = None):
        self.out = Path(out_dir or Path(os.environ.get("DRONE_RUNS_DIR", ROOT / "runs")) / "testbench")
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self._verifiers: dict = {}
        self._detectors: dict = {}
        self._lock = threading.Lock()      # one check at a time: judges are rate limited

    # -- what's available --------------------------------------------------------
    def config(self) -> dict:
        from .server import default_evaluator
        evaluators = ["retrieval", "ollama", "openai", "sim"]
        default = os.environ.get("DRONE_VERIFIER", "").lower() or default_evaluator()
        return {"evaluators": evaluators, "default_evaluator": default,
                "ollama_model": os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b"),
                "detectors": ["frame"] + (["yolo"] if importlib.util.find_spec("ultralytics") else []),
                "log": str(self.out / "checks.jsonl")}

    def verifier(self, name: str, model: str = ""):
        key = (name, model)
        if key not in self._verifiers:
            if name == "retrieval":
                from .server import retrieval_verifier
                v = retrieval_verifier()
            elif name == "ollama":
                v = OllamaVerifier(model=model or None)
            elif name == "openai":
                v = OpenAIVisionVerifier(model=model or None)
            elif name == "sim":
                v = SimVerifier(seconds=0.0)
            else:
                raise ValueError(f"unknown evaluator {name!r}")
            self._verifiers[key] = v
        return self._verifiers[key]

    def detector(self, name: str):
        if name not in self._detectors:
            if name == "yolo":
                from .yolo import YoloWorldDetector
                self._detectors[name] = YoloWorldDetector()
            else:
                self._detectors[name] = WholeFrameDetector()
        return self._detectors[name]

    # -- one check -----------------------------------------------------------------
    def save_frame(self, image: bytes) -> str:
        ext = ".png" if image.startswith(b"\x89PNG") else ".jpg"
        path = self.out / "frames" / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}{ext}"
        path.write_bytes(image)
        return str(path)

    def check(self, image: bytes, targets: list[str], evaluator: str,
              model: str = "", detector: str = "frame") -> dict:
        targets = [t.strip() for t in targets if t.strip()][:6]
        if not targets:
            raise ValueError("Add at least one target, e.g. blue backpack.")
        frame = self.save_frame(image)
        drone = _Still(frame)
        with self._lock:
            det, ver = self.detector(detector), self.verifier(evaluator, model)
            results = []
            for target in targets:
                t0 = time.perf_counter()
                cands = det.detect(drone, target)
                det_s = time.perf_counter() - t0
                row = {"target": target, "candidates": len(cands), "detect_s": round(det_s, 2)}
                if not cands:
                    row.update(confirmed=False, match=False, score=0.0,
                               why="the detector found no candidate", seconds=0.0)
                else:
                    best = None
                    for c in cands[:3]:         # a mission checks each candidate in turn
                        try:
                            v = ver.verify(c.frame, target)
                        except Exception as e:  # evaluator down, no key, model missing
                            row.update(confirmed=False, match=False, score=0.0,
                                       why="", error=str(e), seconds=0.0)
                            break
                        if best is None or v.confidence > best[1].confidence:
                            best = (c, v)
                    if best:
                        c, v = best
                        from .mission import CONFIRM_AT
                        row.update(confirmed=bool(v.match and v.confidence >= CONFIRM_AT),
                                   match=v.match, score=round(v.confidence, 2), why=v.why,
                                   seconds=round(v.seconds, 2), model=v.model,
                                   detection={"confidence": c.confidence, "angle": c.angle,
                                              "distance_cm": c.distance_cm})
                results.append(row)
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "frame": frame, "evaluator": evaluator,
               "model": model, "detector": detector, "results": results}
        with open(self.out / "checks.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def _handler(bench: Bench):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data):
            self._send(code, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/config":
                self._json(200, bench.config())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/check":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 15_000_000:
                    return self._json(413, {"error": "image too large"})
                req = json.loads(self.rfile.read(n))
                data = req.get("image", "")
                image = base64.b64decode(data.split(",", 1)[-1])
                out = bench.check(image, req.get("targets", []), req.get("evaluator", "sim"),
                                  req.get("model", ""), req.get("detector", "frame"))
                self._json(200, out)
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:      # keep the page alive; show the reason
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
    return H


def serve(host: str = "127.0.0.1", port: int = 8765, out_dir=None):
    bench = Bench(out_dir)
    httpd = ThreadingHTTPServer((host, port), _handler(bench))
    print(f"GroundTruthVision test bench: http://localhost:{port}  (Ctrl+C to stop)")
    print(f"checks are logged to {bench.out / 'checks.jsonl'}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
