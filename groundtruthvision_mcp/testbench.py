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
import queue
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
        self._listeners: list[queue.Queue] = []
        self._n = 0

    # -- live events (Server-Sent Events to the page) -----------------------------
    def listen(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        self._listeners.append(q)
        return q

    def unlisten(self, q: queue.Queue):
        if q in self._listeners:
            self._listeners.remove(q)

    def emit(self, kind: str, **data):
        ev = {"kind": kind, "ts": time.time(), **data}
        for q in list(self._listeners):
            try:
                q.put_nowait(ev)
            except queue.Full:            # a stalled page must not block checks
                pass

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
        from .mission import CONFIRM_AT
        targets = [t.strip() for t in targets if t.strip()][:6]
        if not targets:
            raise ValueError("Add at least one target, e.g. blue backpack.")
        frame = self.save_frame(image)
        drone = _Still(frame)
        with self._lock:
            self._n += 1
            cid = self._n
            t_all = time.perf_counter()
            self.emit("frame", id=cid, frame="/frames/" + Path(frame).name,
                      targets=targets, evaluator=evaluator, detector=detector)
            det, ver = self.detector(detector), self.verifier(evaluator, model)
            name = getattr(ver, "model", evaluator)
            results = []
            for target in targets:
                t0 = time.perf_counter()
                cands = det.detect(drone, target)
                det_s = time.perf_counter() - t0
                self.emit("detect", id=cid, target=target, candidates=len(cands),
                          seconds=round(det_s, 3), detector=detector)
                row = {"target": target, "candidates": len(cands), "detect_s": round(det_s, 2)}
                if not cands:
                    row.update(confirmed=False, match=False, score=0.0,
                               why="the detector found no candidate", seconds=0.0)
                else:
                    best = None
                    for c in cands[:3]:         # a mission checks each candidate in turn
                        self.emit("ask", id=cid, target=target, model=name)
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
                        row.update(confirmed=bool(v.match and v.confidence >= CONFIRM_AT),
                                   match=v.match, score=round(v.confidence, 2), why=v.why,
                                   seconds=round(v.seconds, 2), model=v.model,
                                   detection={"confidence": c.confidence, "angle": c.angle,
                                              "distance_cm": c.distance_cm})
                self.emit("verdict", id=cid, **row)
                results.append(row)
            self.emit("done", id=cid, seconds=round(time.perf_counter() - t_all, 2))
        rec = {"id": cid, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "frame": frame,
               "evaluator": evaluator, "model": model, "detector": detector, "results": results}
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
            elif self.path == "/api/events":
                self._events()
            elif self.path == "/api/log":
                log = bench.out / "checks.jsonl"
                self._send(200, log.read_bytes() if log.exists() else b"", "application/x-ndjson")
            elif self.path.startswith("/frames/"):
                name = Path(self.path[len("/frames/"):]).name     # no paths, just a file name
                f = bench.out / "frames" / name
                if not f.is_file():
                    return self._json(404, {"error": "not found"})
                self._send(200, f.read_bytes(),
                           "image/png" if f.suffix == ".png" else "image/jpeg")
            else:
                self._json(404, {"error": "not found"})

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q = bench.listen()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        ev = q.get(timeout=15)
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                bench.unlisten(q)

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
