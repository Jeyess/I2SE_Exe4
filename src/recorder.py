"""Synchronised race recorder.

Every run writes into ``recordings/<YYYY-mm-dd_HH-MM>_<tag>/``, e.g. ``2026-12-23_12-39_live_pink-v2_0x96``
(see ``run_tag``):

    original.mp4   raw, unmodified FPV frames
    overlay.mp4    the same frames with lane line + Wheel/Speed HUD
    commands.csv   time,frame,wheel,speed  (one row per video frame)

Both videos use the source frame rate and receive exactly one frame per
``write`` call, so frame counts and CSV rows always match.  Video encoding
runs on two background threads so recording does not slow the control loop.
``close`` is idempotent and is also registered with ``atexit``, so files are
flushed even when the run is aborted with the kill switch or Ctrl+C.
"""

from __future__ import annotations

import atexit
import csv
import os
import queue
import re
import threading
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from src.config import RecorderConfig

CSV_HEADER = ["time", "frame", "wheel", "speed"]
STAMP_FORMAT = "%Y-%m-%d_%H-%M"         # readable, and folders still sort by time


def safe_label(text: Optional[str]) -> str:
    """``text`` as a folder-name part: letters, digits, ``-`` and ``.`` only, at most 40 characters."""
    return re.sub(r"[^A-Za-z0-9.-]+", "-", text or "").strip("-.")[:40].strip("-.")


def run_tag(mode: str, label: Optional[str] = None, throttle: Optional[int] = None) -> str:
    """Folder name after the time stamp: mode, optional label (``--tag``), live throttle cap as a byte."""
    parts = [mode, safe_label(label), f"0x{throttle:02X}" if throttle is not None else ""]
    return "_".join(p for p in parts if p)


class _VideoWorker(threading.Thread):
    def __init__(self, path: str, fourcc: str, fps: float, size, queue_size: int):
        super().__init__(daemon=True)
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if not self.writer.isOpened():
            raise IOError(f"Could not open video writer for {path}")
        self.size = size
        self.q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=queue_size)
        self.count = 0
        self.start()

    def run(self) -> None:
        while True:
            frame = self.q.get()
            if frame is None:
                break
            if (frame.shape[1], frame.shape[0]) != self.size:
                frame = cv2.resize(frame, self.size)
            self.writer.write(frame)
            self.count += 1
        self.writer.release()

    def put(self, frame: np.ndarray) -> None:
        self.q.put(frame)  # blocks when full -> natural back-pressure, never drops frames

    def finish(self) -> None:
        self.q.put(None)
        self.join()


class RaceRecorder:
    def __init__(self, fps: float, frame_size, tag: str = "run",
                 cfg: Optional[RecorderConfig] = None, out_dir: Optional[str] = None):
        """``frame_size`` = (width, height) of the frames that will be written."""
        self.cfg = cfg or RecorderConfig()
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.size = (int(frame_size[0]), int(frame_size[1]))
        if out_dir is None:
            stamp = datetime.now().strftime(STAMP_FORMAT)
            out_dir = os.path.join(self.cfg.root_dir, f"{stamp}_{tag}")
            n = 1
            while os.path.exists(out_dir):
                n += 1
                out_dir = os.path.join(self.cfg.root_dir, f"{stamp}_{tag}_{n}")
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.original_path = os.path.join(out_dir, "original.mp4")
        self.overlay_path = os.path.join(out_dir, "overlay.mp4")
        self.csv_path = os.path.join(out_dir, "commands.csv")
        self._orig = _VideoWorker(self.original_path, self.cfg.fourcc, self.fps, self.size, self.cfg.queue_size)
        self._over = _VideoWorker(self.overlay_path, self.cfg.fourcc, self.fps, self.size, self.cfg.queue_size)
        self._csv_fh = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_fh)
        self._csv.writerow(CSV_HEADER)
        self.frames = 0
        self._closed = False
        self._last_flush = time.monotonic()
        atexit.register(self.close)

    def write(self, original: np.ndarray, overlay: np.ndarray, wheel: float, speed: float) -> None:
        """Record one synchronised frame. ``time`` is frame / fps on the video timeline."""
        if self._closed:
            return
        self._orig.put(original)
        self._over.put(overlay)
        self._csv.writerow([f"{self.frames / self.fps:.3f}", self.frames, f"{wheel:.1f}", f"{speed:.1f}"])
        self.frames += 1
        now = time.monotonic()
        if now - self._last_flush > 1.0:
            self._csv_fh.flush()
            self._last_flush = now

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._csv_fh.flush()
            self._csv_fh.close()
        finally:
            self._orig.finish()
            self._over.finish()
        try:
            atexit.unregister(self.close)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
