"""Timestamped RGB streams. Capture timestamps use a relative monotonic clock."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    pts_ms: float
    rgb: np.ndarray

    def __post_init__(self):
        if self.index < 0 or not np.isfinite(self.pts_ms) or self.pts_ms < 0:
            raise ValueError("expected a nonnegative frame index and finite timestamp")
        x = self.rgb
        if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8 or x.size == 0:
            raise ValueError("expected a nonempty HWC uint8 RGB image")


def synthetic(count=60, fps=30.0, size=224, scenario="gui", seed=7) -> Iterator[Frame]:
    """Deterministic sparse UI motion or continuous tabletop motion, with scene cuts."""
    if count <= 0 or size < 32 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("invalid length, image size or fps")
    if scenario not in ("gui", "robot"):
        raise ValueError("unknown scenario")
    rng = np.random.default_rng(seed)
    bg = rng.integers(12, 40, size=(size, size, 3), dtype=np.uint8)
    side = size // 8
    for i in range(count):
        if i and i % 45 == 0:
            bg = np.roll(bg, side, axis=1)
        rgb = bg.copy()
        tick = i // 4 if scenario == "gui" else i
        x = (tick * 5 + side) % (size - side)
        y = size // 2 if scenario == "gui" else (tick * 3) % (size - side)
        rgb[y : y + side, x : x + side] = [250, 32, 28]
        if scenario == "gui" and i % 18 == 11:
            rgb[:side, -side:] = [24, 216, 245]
        yield Frame(i, i * 1000.0 / fps, rgb)


def video(path, limit, fps=None) -> Iterator[Frame]:
    """Decode a local file and replay at a constant rate (override for VFR sources)."""
    import cv2

    if not Path(path).is_file():
        raise ValueError(f"no video file at {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS) if fps is None else fps
        if not cap.isOpened() or rate <= 0 or not np.isfinite(rate):
            raise ValueError("cannot open video or determine frame rate")
        for i in range(limit):
            ok, bgr = cap.read()
            if not ok:
                if not i:
                    raise ValueError("video contains no decodable frames")
                break
            yield Frame(i, i * 1000.0 / rate, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def camera(index, limit):
    """Open a local camera only when explicitly selected and stop after limit frames."""
    import time

    import cv2

    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open camera {index}")
        start = time.perf_counter()
        for i in range(limit):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"camera read failed at frame {i}")
            yield Frame(
                i, (time.perf_counter() - start) * 1000, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            )
    finally:
        cap.release()
