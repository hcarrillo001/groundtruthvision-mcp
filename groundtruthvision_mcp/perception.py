"""Seeing things, in two tiers.

Tier 1, Detector: runs on every frame and is fast but easily fooled. It finds
  CANDIDATES: "there's a backpack about 30 degrees to the right". It knows
  object types, not details, so a black backpack and a blue one look the same.

Tier 2, Verifier: runs only on a candidate, while the drone hovers. A vision
  model looks at the frame and answers the actual question ("is this a BLUE
  backpack?") with a confidence. It is slower (about 1-3 s locally), which is
  fine because the drone is holding still.

Both are interfaces. The simulator uses SimDetector and SimVerifier, which read
the simulated world. On real flights use a real detector, and OllamaVerifier
(a vision model running on your own computer: free, private, no rate limits).
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Protocol


@dataclass
class Detection:
    label: str
    confidence: float
    angle: float          # degrees from straight ahead; negative = left
    distance_cm: float    # estimated
    frame: str            # path to the frame it was seen in
    ref: object = field(default=None, repr=False)   # sim only: the world object
    box: Optional[tuple] = None   # (x0, y0, x1, y1) as fractions of the frame; real detectors


@dataclass
class Verdict:
    match: bool
    confidence: float
    why: str
    seconds: float        # how long the check took (this is the hover time)
    model: str


class Detector(Protocol):
    def detect(self, drone, query: str) -> List[Detection]: ...


class Verifier(Protocol):
    def verify(self, frame: str, query: str, ref=None) -> Verdict: ...


_LINKS = {"with", "without", "wearing", "in", "on", "holding", "near", "next", "under",
          "behind", "beside", "by", "at", "that", "who", "which", "of", "and", "or", "having"}


def object_noun(query: str) -> str:
    """The object type a detector should box: the last word before any
    "with / wearing / on ..." part. "blue backpack" -> "backpack",
    "person wearing glasses" -> "person", "backpack on the couch" -> "backpack"."""
    words = re.findall(r"[A-Za-z][A-Za-z-]*", query.lower())
    for i, w in enumerate(words):
        if w in _LINKS and i > 0:
            return words[i - 1]
    return words[-1] if words else "object"


def _words(text: str):
    return set(re.findall(r"[a-z]+", text.lower()))


# ---------------------------------------------------------------------------
# Simulator implementations
# ---------------------------------------------------------------------------

class SimDetector:
    """Plays the part of an object detector. It reports every visible object
    whose TYPE appears in the query, with confidence falling off with distance
    and a little noise, and it cannot tell a blue backpack from a black one.
    That is deliberate: it is what the verifier is for."""

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)

    def detect(self, drone, query: str) -> List[Detection]:
        q = _words(query)
        out = []
        for obj, angle, dist in drone.visible():
            if obj.label.lower() not in q:
                continue
            conf = max(0.05, min(0.99, 0.95 - dist / 900 + self.rng.uniform(-0.05, 0.05)))
            out.append(Detection(obj.label, round(conf, 2), round(angle, 1), round(dist),
                                 drone.frame_for(obj), obj))
        return sorted(out, key=lambda d: -d.confidence)


class SimVerifier:
    """Plays the part of a vision model: matches when every word of the query
    appears in the object's true description."""

    def __init__(self, seconds: float = 1.5):
        self.seconds = seconds

    def verify(self, frame: str, query: str, ref=None) -> Verdict:
        desc = getattr(ref, "description", "") if ref is not None else ""
        ok = bool(desc) and _words(query) <= _words(desc)
        return Verdict(ok, 0.92 if ok else 0.08,
                       f"the object is a {desc}" if desc else "nothing recognisable in view",
                       self.seconds, "sim")


def crop_frame(frame: str, box, pad: float = 0.15, min_side: int = 448) -> str:
    """Cut a detector's box out of a frame, with some margin, for the judge.
    Small crops (a kid across the room, a cat on the floor) are enlarged so the
    short side is at least `min_side` pixels: vision models see details such as
    colours and faces better at that size. Saved as <frame>-crop-<n>.jpg."""
    import uuid
    from pathlib import Path
    from PIL import Image
    im = Image.open(frame).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    l, t = max(0, int((x0 - px) * w)), max(0, int((y0 - py) * h))
    r, b = min(w, int((x1 + px) * w)), min(h, int((y1 + py) * h))
    if r - l < 8 or b - t < 8:
        return frame
    out = Path(frame).with_name(f"{Path(frame).stem}-crop-{uuid.uuid4().hex[:4]}.jpg")
    piece = im.crop((l, t, r, b))
    short = min(piece.size)
    if short < min_side:
        k = min(4.0, min_side / short)
        piece = piece.resize((round(piece.width * k), round(piece.height * k)), Image.LANCZOS)
    piece.save(out, quality=90)
    return str(out)


# ---------------------------------------------------------------------------
# Whole-frame detector: no object detector at all
# ---------------------------------------------------------------------------

class WholeFrameDetector:
    """Treats the whole current frame as one candidate, so every look goes
    straight to the verifier. For testing retriEVAL on real pictures without
    installing YOLO. It knows no angle or distance: the candidate is straight
    ahead at the approach stop distance, so approach() arrives at once."""

    def __init__(self, distance_cm: float = 100):
        self.distance_cm = distance_cm

    def detect(self, drone, query: str) -> List[Detection]:
        if not drone.state.flying:
            return []
        noun = object_noun(query)
        return [Detection(noun, 0.5, 0.0, self.distance_cm, drone.capture("candidate"))]


# ---------------------------------------------------------------------------
# Real verifier: a local vision model through Ollama
# ---------------------------------------------------------------------------

_PROMPT = """You are checking an image from a drone's camera for: {query}

1. First describe the main subject in a few words. For a person: rough age
   (baby, kid, teen, adult), clothing and colours, what they are doing. For an
   animal: species, breed if clear, size, fur or feather colour.
2. Then check each part of "{query}" on its own against what you saw: the kind
   of thing, each colour, each item of clothing, age, species or breed, and
   any relationship or position ("on top of a chair", "next to the door",
   "holding a ball"): both things must be visible and placed that way.
3. It matches only if every part is clearly true. If a part can't be seen (too
   dark, blurry, cut off), it does not match.
Colours: judge the colour the thing really is. Indoor light can make grey look
a little blue or beige and white look grey; don't reject for lighting alone,
but do reject a clearly different colour.

Reply with JSON only:
{{"seen": "what you see, a few words", "match": true or false, "confidence": 0.0-1.0, "why": "which part matched or failed"}}"""


# Short answers: no description, no reason. Writing is the slow part of a
# vision model's answer, so this is several times faster; the price is no
# "why" in the log.
_SHORT_PROMPT = """Is this in the image: {query}
Every part must be clearly true: kind of thing, colours, clothing, age, and any
position ("on a chair"). Lighting can shift colours a little.
Reply with JSON only: {{"match": true or false, "confidence": 0.0-1.0}}"""


# Vision models we know work as judges, best first. Used to pick one that is
# actually installed when OLLAMA_VISION_MODEL isn't set.
_OLLAMA_PREFERRED = ["qwen3-vl:4b", "qwen3-vl:2b", "gemma3:4b", "qwen2.5vl:3b", "moondream",
                     "granite3.2-vision", "qwen3-vl:8b", "qwen2.5vl:7b", "gemma3:12b",
                     "llava-phi3", "minicpm-v", "llama3.2-vision", "llava"]
_OLLAMA_URL = "http://localhost:11434/api/chat"


def installed_ollama_models(url: str | None = None) -> list[str]:
    """Names of the models in the local Ollama ([] if Ollama isn't running)."""
    import urllib.request
    base = (url or os.environ.get("OLLAMA_URL", _OLLAMA_URL)).split("/api/")[0]
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=1.5) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return []


def _has(installed: list[str], name: str) -> bool:
    """'moondream' is installed as 'moondream:latest'."""
    return any(m == name or m == name + ":latest" for m in installed)


def pick_ollama_model(url: str | None = None) -> str:
    """OLLAMA_VISION_MODEL if set, else the best known vision model you have
    installed, else qwen3-vl:4b (which then needs `ollama pull qwen3-vl:4b`)."""
    if os.environ.get("OLLAMA_VISION_MODEL"):
        return os.environ["OLLAMA_VISION_MODEL"]
    installed = installed_ollama_models(url)
    for name in _OLLAMA_PREFERRED:
        if _has(installed, name):
            return name
    return "qwen3-vl:4b"


class OllamaVerifier:
    """Asks a vision model running locally in Ollama. Install Ollama, then e.g.
    `ollama pull qwen3-vl:4b` (the default: small, about 3.3 GB) and, to
    choose another, set OLLAMA_VISION_MODEL: qwen3-vl:2b or moondream are
    smaller and faster, gemma3:4b runs well on small GPUs, qwen3-vl:8b or
    qwen2.5vl:7b are more accurate."""

    def __init__(self, model: str | None = None, url: str | None = None, timeout: float = 120,
                 short: bool | None = None):
        self.url = url or os.environ.get("OLLAMA_URL", _OLLAMA_URL)
        self.model = model or pick_ollama_model(self.url)
        self.timeout = timeout
        # OLLAMA_SHORT=1: short answers (faster, no reason given)
        self.short = os.environ.get("OLLAMA_SHORT", "") == "1" if short is None else short

    def verify(self, frame: str, query: str, ref=None) -> Verdict:
        import urllib.error
        import urllib.request
        with open(frame, "rb") as f:
            image = base64.b64encode(f.read()).decode("ascii")
        prompt = (_SHORT_PROMPT if self.short else _PROMPT).format(query=query)
        options = {"temperature": 0}
        if self.short:
            options["num_predict"] = 80          # the JSON fits; stop rambling models early
        payload = {"model": self.model, "stream": False, "format": "json",
                   "keep_alive": "30m",          # stay loaded between checks: no slow first look
                   "messages": [{"role": "user", "content": prompt, "images": [image]}],
                   "options": options}
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                content = json.loads(r.read())["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code == 404:          # Ollama's answer for a model that isn't installed
                have = [m for m in installed_ollama_models(self.url)]
                raise RuntimeError(
                    f"Ollama doesn't have the model '{self.model}'. "
                    + (f"Installed: {', '.join(have)}. Type one in the Model box, or run: "
                       if have else "Run: ")
                    + f"ollama pull {self.model}") from None
            raise
        except (TimeoutError, urllib.error.URLError) as e:
            if isinstance(e, TimeoutError) or "timed out" in str(e):
                raise RuntimeError(
                    f"Ollama timed out: '{self.model}' took longer than {self.timeout:.0f} s to "
                    "answer. It may still be loading, or the computer is short on memory "
                    "(close other apps, or use a smaller model).") from None
            raise RuntimeError("Can't reach Ollama. Is it running? Open the Ollama app, "
                               "or run: ollama serve") from None
        return _parse_verdict(content, time.perf_counter() - t0, self.model)


def _parse_verdict(content: str, seconds: float, model: str) -> Verdict:
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    start, end = content.find("{"), content.rfind("}")
    try:
        d = json.loads(content[start:end + 1] if start != -1 else content)
    except json.JSONDecodeError:
        # tiny models (moondream) sometimes just say "Yes." or "No, it's a ..."
        word = re.match(r"\W*(yes|no)\b", content, flags=re.I)
        if word:
            yes = word.group(1).lower() == "yes"
            return Verdict(yes, 0.75 if yes else 0.25, f"answered: {content[:80]}", seconds, model)
        # cut-off or slightly broken JSON: still read the two things we need
        m = re.search(r'"match"\s*:\s*"?(true|false|yes|no)', content, flags=re.I)
        if m:
            yes = m.group(1).lower() in ("true", "yes")
            c = re.search(r'"confidence"\s*:\s*"?([0-9.]+)', content)
            conf = float(c.group(1)) if c else (0.75 if yes else 0.25)
            return Verdict(yes, max(0.0, min(1.0, conf)), "", seconds, model)
        return Verdict(False, 0.0, f"model did not return JSON: {content[:80]}", seconds, model)
    if not isinstance(d, dict):
        return Verdict(False, 0.0, f"model did not return a JSON object: {content[:80]}",
                       seconds, model)
    try:
        conf = float(d.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    why, seen = str(d.get("why", "") or ""), str(d.get("seen", "") or "")
    if seen:
        why = f"{why} (saw: {seen})" if why else f"saw: {seen}"
    return Verdict(_as_bool(d.get("match")), max(0.0, min(1.0, conf)), why, seconds, model)


def split_targets(targets) -> list:
    """One target per thing. "man with glasses and kid with blue pants" is two
    targets, each judged on its own box; "shirt with blue and red letters" stays
    one, because what follows "and" isn't a thing a detector can box."""
    from .yolo import COCO, target_class
    out = []
    for raw in targets:
        t = " ".join(str(raw).strip().rstrip(".,;").split())
        if not t:
            continue
        parts = [p.strip() for p in re.split(r"\s+and\s+|\s*[,;]\s*", t) if p.strip()]
        if len(parts) > 1 and all(target_class(p) in COCO for p in parts):
            out.extend(parts)
        else:
            out.append(t)
    return out


def presence(v) -> float:
    """How likely the target is there, 0-1, from a verdict.

    Small models use "confidence" two ways: "how sure I am of my answer"
    (match false, confidence 0.6 = fairly sure it's NOT there) or "how likely
    it's there". For a "no" both readings agree on the smaller number, so a
    confident "no" never looks like a "yes" to a search."""
    c = float(v.confidence)
    return c if v.match else min(c, 1.0 - c)


def _as_bool(v) -> bool:
    """Small models sometimes answer "true"/"yes" as strings."""
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1")
    return bool(v)


# ---------------------------------------------------------------------------
# Cloud verifier: any OpenAI-compatible vision model, NVIDIA Nemotron by default
# ---------------------------------------------------------------------------

class OpenAIVisionVerifier:
    """A cloud vision model through an OpenAI-compatible API. Defaults to NVIDIA
    Nemotron 3.5 Super VL on OpenRouter's free endpoint.

    Good for developing with test photos. For real flights over your home prefer
    OllamaVerifier: a cloud call adds network delay, free endpoints are rate
    limited (about 20 a minute) and may log what you send.

    Env: DRONE_VISION_BASE_URL (default https://openrouter.ai/api/v1),
         DRONE_VISION_API_KEY (falls back to OPENROUTER_API_KEY),
         DRONE_VISION_MODEL (default nvidia/nemotron-3.5-super-vl:free)."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key: str | None = None, timeout: float = 60):
        self.model = model or os.environ.get("DRONE_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free")
        self.base_url = (base_url or os.environ.get("DRONE_VISION_BASE_URL",
                                                     "https://openrouter.ai/api/v1")).rstrip("/")
        self.key = key or os.environ.get("DRONE_VISION_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
        self.timeout = timeout

    def verify(self, frame: str, query: str, ref=None) -> Verdict:
        import urllib.request
        with open(frame, "rb") as f:
            raw = f.read()
        mt = "image/png" if raw.startswith(b"\x89PNG") else "image/jpeg"
        payload = {"model": self.model, "max_tokens": 1024, "temperature": 0,
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": _PROMPT.format(query=query)},
                       {"type": "image_url", "image_url": {
                           "url": f"data:{mt};base64,{base64.b64encode(raw).decode('ascii')}"}}]}]}
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
                     "User-Agent": "GroundTruthVisionMCP/0.1"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            content = json.loads(r.read())["choices"][0]["message"].get("content") or ""
        return _parse_verdict(content, time.perf_counter() - t0, self.model)
