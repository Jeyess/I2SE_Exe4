"""The latest overlay frame for the web launcher's Live View (``src/launcher.py``).

The launcher starts ``main.py`` with ``AMAZING_RACE_STREAM_DIR`` set to a folder of its own.  Then
each run writes, at most ``max_fps`` times a second, a downscaled JPEG of the overlay
(``frame.jpg``) and a few numbers about the run (``stream.json``) into it; the launcher sends them
on to the page.  Without that variable (a run from the terminal) nothing is written.

The control loop only resizes and copies the frame: the JPEG is encoded and written by a
background thread, and a frame that comes while the last one is still being written is skipped.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ENV = "AMAZING_RACE_STREAM_DIR"
FRAME, INFO = "frame.jpg", "stream.json"


def _write(path: Path, data: bytes) -> None:
    """Whole files only: the reader never sees half a frame (write aside, then rename over)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                  # Windows: the launcher is reading it right now
            time.sleep(0.005)


class FrameStream:
    """Hands the newest overlay frame to the launcher's Live View, never holding up the caller."""

    def __init__(self, folder, mode: str, max_fps: float = 15.0, width: int = 640, quality: int = 75):
        self.dir, self.mode = Path(folder), mode
        self.dir.mkdir(parents=True, exist_ok=True)
        self.period, self.width, self.quality = 1.0 / max_fps, width, quality
        self.seq = 0
        self._last_sent = 0.0
        self._times = deque(maxlen=50)           # frame times, for the loop's frame rate
        self._valid = deque(maxlen=50)           # lane found in the last frames
        self._job = None
        self._wake = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="frame-stream", daemon=True)
        self._thread.start()

    @classmethod
    def from_env(cls, mode: str) -> Optional["FrameStream"]:
        folder = os.environ.get(ENV)
        return cls(folder, mode) if folder else None

    def offer(self, overlay: Optional[np.ndarray], valid: bool) -> None:
        """Called once per processed frame; streams it if the last one went out long enough ago."""
        now = time.monotonic()
        self._times.append(now)
        self._valid.append(bool(valid))
        if overlay is None or now - self._last_sent < self.period:
            return
        with self._wake:
            if self._job is not None:            # the writer is still busy: skip this one
                return
            h, w = overlay.shape[:2]
            small = overlay if w <= self.width else cv2.resize(overlay, (self.width, round(h * self.width / w)),
                                                               interpolation=cv2.INTER_AREA)
            self._last_sent = now
            self.seq += 1
            span = self._times[-1] - self._times[0]
            info = {"seq": self.seq, "mode": self.mode, "time": time.time(),
                    "fps": round((len(self._times) - 1) / span, 1) if span > 0 else None,
                    "detection": round(100.0 * sum(self._valid) / len(self._valid))}
            self._job = (small.copy() if small is overlay else small, info)
            self._wake.notify()

    def _run(self) -> None:
        while True:
            with self._wake:
                while self._job is None and not self._closed:
                    self._wake.wait()
                if self._job is None:
                    return
                frame, info = self._job
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            try:
                if ok:
                    _write(self.dir / FRAME, jpg.tobytes())
                    _write(self.dir / INFO, json.dumps(info).encode("utf-8"))
            except OSError:
                pass                             # a lost frame, never a crash of the run
            with self._wake:
                self._job = None

    def close(self, timeout: float = 1.0) -> None:
        """Writes the frame still in hand, then stops the thread."""
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._thread.join(timeout)


class Pacer:
    """Real-time pace for a loop that would otherwise run flat out (sim / replay streamed to the page)."""

    def __init__(self, fps: float):
        self.period = 1.0 / max(fps, 1e-6)
        self.next = time.monotonic()

    def wait(self) -> None:
        self.next += self.period
        delay = self.next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next = time.monotonic()         # fell behind: do not try to catch up
