"""Oversight: a local web page that shows your computer's camera and runs the
drone's checks on what it sees, live, before anything flies.

    python oversight.py                 # then open http://localhost:8765

For each frame it runs the same two tiers as a mission: the detector finds
candidates (YOLO-World, or the whole frame), then the evaluator checks each
target against them. List a target and its look-alike ("blue backpack",
"black backpack") to see whether the evaluator tells them apart, and switch
evaluators (retriEVAL, a local Ollama model, a cloud model) to compare score
and speed. Every check is appended to runs/oversight/checks.jsonl.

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
from .perception import (OllamaVerifier, installed_ollama_models, pick_ollama_model, OpenAIVisionVerifier, SimVerifier,
                         WholeFrameDetector)

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).resolve().parent / "oversight.html"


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
        self.out = Path(out_dir or Path(os.environ.get("DRONE_RUNS_DIR", ROOT / "runs")) / "oversight")
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self._verifiers: dict = {}
        self._detectors: dict = {}
        self._lock = threading.Lock()      # one check at a time: judges are rate limited
        self._det_lock = threading.Lock()  # the detector model is shared by checks and live boxes
        self._listeners: list[queue.Queue] = []
        self._n = 0
        self._judge = ""                   # model being run, when several judge side by side
        self._gen = 0                      # bumped by cancel(): a running check stops at its next step

    def cancel(self):
        """Stop the check that is running (the targets changed, or live checks
        stopped). It stops before its next evaluator call."""
        self._gen += 1
        self.emit("cancel")

    def _alive(self, gen: int):
        if gen != self._gen:
            raise _Cancelled()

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
        if self._judge and "target" in ev:
            ev["judge"] = self._judge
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
                "ollama_model": pick_ollama_model(),
                "ollama_models": installed_ollama_models(),   # what you really have
                "detectors": (["smart", "yolo"] if importlib.util.find_spec("ultralytics") else [])
                             + ["eval", "frame"],
                "log": str(self.out / "checks.jsonl")}

    def verifier(self, name: str, model: str = "", short: bool = False):
        key = (name, model) if not short else (name, model, "short")
        if key not in self._verifiers:
            if name == "retrieval":
                from .server import retrieval_verifier
                v = retrieval_verifier()
            elif name == "ollama":
                v = OllamaVerifier(model=model or None, short=short)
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

    def _searcher(self, kind: str, ver, cid: int, target: str, gen: int = 0,
                  CONFIRM_AT: float = 0.7):
        """An eval-search or Smart detector for one target, reporting every step
        to the page: each tile the evaluator looks at, each YOLO box it judges."""
        from .evalsearch import EvalSearchDetector, SmartDetector

        def step(region, v, level):
            self._alive(gen)
            self.emit("search", id=cid, target=target, box=list(region), level=level,
                      score=round(presence(v), 2), match=v.match, why=v.why,
                      seconds=round(v.seconds, 2))

        if kind == "eval":
            return EvalSearchDetector(ver, on_step=step)

        def judged(d, v):
            self._alive(gen)
            self.emit("box_verdict", id=cid, target=target, box=d.box,
                      detector_confidence=d.confidence, score=round(presence(v), 2),
                      confirmed=bool(v.match and v.confidence >= CONFIRM_AT), why=v.why,
                      seconds=round(v.seconds, 2))

        from .relations import parse_relation
        rel = parse_relation(target)

        def pair(s_box, o_box, g):
            self._alive(gen)
            self.emit("pair", id=cid, target=target, box=list(s_box), reference_box=list(o_box),
                      geometry=g, subject=rel.subject if rel else "",
                      reference=rel.reference if rel else "", relation=rel.words if rel else "")

        yolo = _Locked(self.detector("yolo"), self._det_lock) \
            if importlib.util.find_spec("ultralytics") else None
        return SmartDetector(ver, yolo, on_step=step, on_candidate=judged, on_pair=pair,
                             confirm_at=CONFIRM_AT)

    # -- live boxes ------------------------------------------------------------------
    def live_boxes(self, image: bytes, targets: list[str], detector: str = "yolo") -> dict:
        """Detector only, as fast as it runs, for the boxes drawn over the video.
        No evaluator and nothing saved: the checks colour the boxes in."""
        if detector not in ("yolo", "smart"):
            return {"boxes": [], "note": "Live boxes need the YOLO or Smart detector."}
        import io
        from PIL import Image
        nouns = split_targets(targets)
        t0 = time.perf_counter()
        det = self.detector("yolo")
        with self._det_lock:
            boxes = det.boxes(Image.open(io.BytesIO(image)).convert("RGB"), nouns)
        # which targets each box could be ("kid in grey shirt" and "man with glasses"
        # are both person boxes): the live judge checks each one on that box
        from .yolo import target_class
        for b in boxes:
            b["targets"] = [t for t in nouns if target_class(t) == b["label"]]
        return {"boxes": boxes, "seconds": round(time.perf_counter() - t0, 3)}

    # -- live judge: one tracked box at a time, while the video keeps running -------
    def judge_box(self, image: bytes, box, target: str, evaluator: str, model: str = "",
                  short: bool = False, track: int = 0, confirm_at=None) -> dict:
        """Judge one box from the live video. The page tracks boxes with YOLO on
        every frame and sends the box that most needs a verdict; the verdict then
        stays on that box as it moves. Relationships ("backpack on a chair") get
        the box's surroundings, so the judge can see the other thing."""
        from .mission import as_threshold, decide
        from .relations import parse_relation, widen
        CONFIRM_AT = as_threshold(confirm_at)
        target = target.strip()
        if not target or not box or len(box) != 4:
            raise ValueError("Need a box and a target.")
        model = (model.split(",")[0]).strip()       # a race uses the first model live
        frame = self.save_frame(image)
        region = widen(box, 1.0) if parse_relation(target) else box
        piece = crop(frame, region)
        ver = self.verifier(evaluator, model, short)
        with self._lock:                            # one judge call at a time
            v = ver.verify(piece, target)
        row = {"target": target, "track": track, "box": list(box), "match": v.match,
               "score": round(presence(v), 2), "confirmed": bool(v.match and v.confidence >= CONFIRM_AT),
               "decision": decide(v, CONFIRM_AT), "confirm_at": CONFIRM_AT,
               "why": v.why, "seconds": round(v.seconds, 2), "model": v.model}
        self.emit("live_verdict", **row)
        return row

    # -- one check -----------------------------------------------------------------
    KEEP_FRAMES = int(os.environ.get("OVERSIGHT_KEEP_FRAMES", "300"))

    def save_frame(self, image: bytes) -> str:
        ext = ".png" if image.startswith(b"\x89PNG") else ".jpg"
        path = self.out / "frames" / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}{ext}"
        try:
            path.write_bytes(image)
        except OSError as e:
            if e.errno == 28:
                raise RuntimeError("The disk is full, so the frame could not be saved. Free some "
                                   "space, then check again.") from None
            raise
        self._prune()
        return str(path)

    def _prune(self):
        """Keep only the newest frames (and their crops), so a long live session
        doesn't fill the disk. OVERSIGHT_KEEP_FRAMES sets how many (default 300)."""
        frames = sorted((f for f in (self.out / "frames").iterdir() if "-crop-" not in f.name),
                        key=lambda f: f.name)
        for old in frames[:-self.KEEP_FRAMES] if self.KEEP_FRAMES > 0 else []:
            for f in old.parent.glob(old.stem + "*"):
                f.unlink(missing_ok=True)

    def check(self, image: bytes, targets: list[str], evaluator: str,
              model: str = "", detector: str = "frame", short: bool = False,
              confirm_at=None) -> dict:
        from .mission import as_threshold, decide
        CONFIRM_AT = as_threshold(confirm_at)
        targets = split_targets(targets)[:6]
        if not targets:
            raise ValueError("Add at least one target, e.g. blue backpack.")
        frame = self.save_frame(image)
        drone = _Still(frame)
        with self._lock:
            self._n += 1
            cid = self._n
            gen = self._gen
            t_all = time.perf_counter()
            # "gemma3:4b, moondream": every model judges every target on the same frame
            models = [m.strip() for m in model.split(",") if m.strip()][:4] or [""]
            judges = [getattr(self.verifier(evaluator, m, short), "model", evaluator) for m in models] \
                if len(models) > 1 else []
            self.emit("frame", id=cid, frame="/frames/" + Path(frame).name, targets=targets,
                      evaluator=evaluator, detector=detector, judges=judges)
            results = []
            cancelled = False
            for m, target in [(m, t) for m in models for t in targets]:
                ver = self.verifier(evaluator, m, short)
                name = getattr(ver, "model", evaluator)
                self._judge = name if judges else ""
                if gen != self._gen:
                    cancelled = True
                    break
                searching = detector in ("eval", "smart")
                det = self._searcher(detector, ver, cid, target, gen, CONFIRM_AT) if searching else self.detector(detector)
                t0 = time.perf_counter()
                try:
                    if searching:
                        cands = det.detect(drone, target)
                    else:
                        with self._det_lock:
                            cands = det.detect(drone, target)
                except _Cancelled:
                    cancelled = True
                    break
                except Exception as e:      # evaluator down, model missing, YOLO not installed
                    row = {"target": target, "candidates": 0, "confirmed": False, "match": False,
                           "score": 0.0, "why": "", "error": str(e), "seconds": 0.0}
                    if judges:
                        row["judge"] = name
                    self.emit("verdict", id=cid, **row)
                    results.append(row)
                    continue
                det_s = time.perf_counter() - t0
                self.emit("detect", id=cid, target=target, candidates=len(cands),
                          seconds=round(det_s, 3), detector=detector,
                          boxes=[c.box for c in cands if c.box])
                row = {"target": target, "candidates": len(cands), "detect_s": round(det_s, 2)}
                if searching:
                    row["route"] = getattr(det, "route", "eval")
                    row["search_calls"] = getattr(getattr(det, "search", det), "calls", 0)
                if not cands:
                    row.update(confirmed=False, match=False, score=0.0,
                               why="the detector found no candidate", seconds=0.0)
                else:
                    best, boxes = None, []
                    for c in cands[:3]:         # a mission checks each candidate in turn
                        judged = c.ref.get("verdict") if isinstance(c.ref, dict) else None
                        if judged:              # the search already judged it
                            v, frame_for_judge = judged, c.frame
                        else:
                            self.emit("ask", id=cid, target=target, model=name, box=c.box)
                            # a boxed candidate is judged on its own crop, so two look-alikes
                            # in one frame get one verdict each
                            frame_for_judge = crop(frame, c.box) if c.box else c.frame
                            try:
                                v = ver.verify(frame_for_judge, target)
                            except Exception as e:  # evaluator down, no key, model missing
                                row.update(confirmed=False, match=False, score=0.0,
                                           why="", error=str(e), seconds=0.0)
                                break
                        ok = bool(v.match and v.confidence >= CONFIRM_AT)
                        if c.box:
                            b = {"box": c.box, "detector_confidence": c.confidence,
                                 "confirmed": ok, "score": round(presence(v), 2), "why": v.why,
                                 "seconds": round(v.seconds, 2), "crop": frame_for_judge}
                            boxes.append(b)
                            if not judged or c.ref.get("route") not in ("yolo", "relation"):
                                self.emit("box_verdict", id=cid, target=target, final=True, **b)
                        if best is None or presence(v) > presence(best[1]):
                            best = (c, v)
                    if best:
                        c, v = best
                        row.update(confirmed=bool(v.match and v.confidence >= CONFIRM_AT),
                                   match=v.match, score=round(presence(v), 2), why=v.why,
                                   decision=decide(v, CONFIRM_AT), confirm_at=CONFIRM_AT,
                                   seconds=round(det_s if searching else
                                                 (sum(b["seconds"] for b in boxes) or v.seconds), 2),
                                   model=v.model,
                                   detection={"confidence": c.confidence, "angle": c.angle,
                                              "distance_cm": c.distance_cm, "box": c.box})
                        if boxes:
                            row["boxes"] = boxes
                if judges:
                    row["judge"] = name
                self.emit("verdict", id=cid, **row)
                results.append(row)
            self._judge = ""
            self.emit("done", id=cid, seconds=round(time.perf_counter() - t_all, 2),
                      cancelled=cancelled)
        rec = {"id": cid, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "frame": frame,
               "evaluator": evaluator, "model": model, "detector": detector, "results": results,
               "cancelled": cancelled}
        with open(self.out / "checks.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


from .perception import crop_frame as crop  # noqa: E402  (kept for callers)
from .perception import presence, split_targets  # noqa: E402


class _Cancelled(Exception):
    """The check was cancelled (new targets, or live checks stopped)."""


class _Locked:
    """A detector used under a lock: YOLO is shared by checks and live boxes."""

    def __init__(self, det, lock):
        self.det, self.lock = det, lock

    def detect(self, drone, query):
        with self.lock:
            return self.det.detect(drone, query)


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
            if self.path == "/api/cancel":
                bench.cancel()
                return self._json(200, {"ok": True})
            if self.path not in ("/api/check", "/api/boxes", "/api/judge"):
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 15_000_000:
                    return self._json(413, {"error": "image too large"})
                req = json.loads(self.rfile.read(n))
                data = req.get("image", "")
                image = base64.b64decode(data.split(",", 1)[-1])
                if self.path == "/api/judge":
                    out = bench.judge_box(image, req.get("box"), req.get("target", ""),
                                          req.get("evaluator", "sim"), req.get("model", ""),
                                          bool(req.get("short")), int(req.get("track") or 0),
                                          req.get("confirm_at"))
                elif self.path == "/api/boxes":
                    out = bench.live_boxes(image, req.get("targets", []),
                                           req.get("detector", "yolo"))
                else:
                    out = bench.check(image, req.get("targets", []), req.get("evaluator", "sim"),
                                      req.get("model", ""), req.get("detector", "frame"),
                                      bool(req.get("short")), req.get("confirm_at"))
                self._json(200, out)
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:      # keep the page alive; show the reason
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
    return H


def serve(host: str = "127.0.0.1", port: int = 8765, out_dir=None):
    bench = Bench(out_dir)
    try:
        httpd = ThreadingHTTPServer((host, port), _handler(bench))
    except OSError as e:
        if e.errno in (48, 98):          # address in use: macOS, Linux
            raise SystemExit(
                f"Port {port} is already in use: Oversight is probably still running in another "
                f"terminal. Stop it there with Ctrl+C, or run:  kill $(lsof -ti tcp:{port})\n"
                f"Or start this one on another port:  python oversight.py --port {port + 1}")
        raise
    print(f"Oversight (GroundTruthVision): http://localhost:{port}  (Ctrl+C to stop)")
    print(f"checks are logged to {bench.out / 'checks.jsonl'}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
