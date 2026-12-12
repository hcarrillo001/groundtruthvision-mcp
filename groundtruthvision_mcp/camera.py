"""A pretend drone with a real camera: test detection and retriEVAL on your own
computer before anything flies.

Nothing moves. Flight commands go through the safety gate exactly as they would
for the Tello and the position is dead-reckoned the same way, but every picture
is real, from one of three sources set by DRONE_CAMERA:

  0, 1, ...          a webcam by index (0 is usually the built-in camera)
  path/to/video.mp4  a video file; it plays along the mission clock, so turns
                     and moves skip ahead by the time they would take
  path/to/folder/    a folder of photos (jpg/png), in name order; each turn or
                     move goes to the next photo, so a folder can stand in for
                     "what the drone sees at each step of a scan"

Webcam and video need `pip install opencv-python`. A photo folder needs nothing.
"""
from __future__ import annotations

import time
from pathlib import Path

from .drone import DroneState, offset

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class CameraDrone:
    SPEED = 50.0        # cm per second, as SimDrone: sets how far a video skips
    TURN = 90.0         # degrees per second

    def __init__(self, source: str, frames_dir: str = "frames"):
        self.source = str(source).strip()
        self.frames = Path(frames_dir)
        self.frames.mkdir(parents=True, exist_ok=True)
        self.state = DroneState()
        self._cap = None
        self._photos: list[Path] = []
        self._photo_i = 0

        p = Path(self.source).expanduser()
        if self.source.isdigit():
            self.kind = "webcam"
            self._cap = _open_cv(int(self.source), "webcam " + self.source)
        elif p.is_dir():
            self.kind = "folder"
            self._photos = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
            if not self._photos:
                raise ValueError(f"No photos (jpg/png) in {p}")
        elif p.is_file():
            self.kind = "video"
            self._cap = _open_cv(str(p), str(p))
            import cv2
            self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._nframes = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        else:
            raise ValueError(f"DRONE_CAMERA must be a webcam index, a video file or a folder; "
                             f"got {self.source!r}")

    # -- flight (pretend) -------------------------------------------------------
    def takeoff(self):
        self.state.flying, self.state.z = True, 80.0
        self._spend(2.0, 1.0)

    def land(self):
        self.state.flying, self.state.z = False, 0.0
        self._spend(2.0, 0.5)

    def move(self, direction: str, cm: int):
        dx, dy, dz = offset(self.state.heading, direction, cm)
        self.state.x += dx
        self.state.y += dy
        self.state.z += dz
        self._spend(cm / self.SPEED, 1.0)
        self._next_photo()

    def rotate(self, degrees: int):
        self.state.heading = (self.state.heading + degrees) % 360
        self._spend(abs(degrees) / self.TURN, 0.5)
        self._next_photo()

    def hover(self, seconds: float):
        self._spend(seconds, seconds * 0.1)

    def emergency(self):
        self.state.flying, self.state.z = False, 0.0

    def _spend(self, seconds: float, battery: float):
        self.state.clock += seconds
        self.state.battery = max(0.0, self.state.battery - battery)

    def _next_photo(self):
        if self.kind == "folder":
            self._photo_i = min(self._photo_i + 1, len(self._photos) - 1)

    # -- camera -----------------------------------------------------------------
    def capture(self, tag: str = "") -> str:
        if self.kind == "folder":
            return str(self._photos[self._photo_i].resolve())
        import cv2
        if self.kind == "webcam":
            for _ in range(4):           # drop buffered frames so the picture is current
                self._cap.grab()
        else:
            i = int(self.state.clock * self._fps)
            if self._nframes:
                i = min(i, self._nframes - 1)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read a frame from {self.kind} {self.source}")
        h, w = frame.shape[:2]
        if w > 1024:                     # smaller frames are faster to check
            frame = cv2.resize(frame, (1024, int(h * 1024 / w)))
        path = self.frames / (f"{time.strftime('%H%M%S')}-"
                              f"{int(time.monotonic() * 1000) % 1000:03d}-{tag or 'frame'}.jpg")
        cv2.imwrite(str(path), frame)
        return str(path)

    # no world model: detectors work from captured frames
    def visible(self):
        return []

    def frame_for(self, obj):
        return self.capture("candidate")

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _open_cv(src, name):
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("Webcam and video need OpenCV: pip install opencv-python") from e
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {name}. On a Mac, allow camera access for your "
                           f"terminal in System Settings > Privacy & Security > Camera.")
    return cap
