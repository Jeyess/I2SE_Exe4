"""Command -> motion delay of a recorded live run, from the pictures alone (offline, reads files only).

Compares the sideways shift of the upper part of the picture from frame to frame (the car turning) with the
wheel commands in the CSV and prints the lag that matches best.  Use it to compare runs, not as
``planner.response_delay_s`` itself: that is the first visible motion (0.44 s), and the same runs give 0.56 s here.

    python scripts/measure_delay.py RECORDING_DIR [RECORDING_DIR ...]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

FRAME_S = 0.04          # the stream delivers 25 FPS
MAX_LAG = 25            # frames


def image_shifts(video: Path) -> np.ndarray:
    """Sideways shift (px at a quarter of the size) between consecutive frames; nan = no clear match."""
    cap, prev, out = cv2.VideoCapture(str(video)), None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[:int(0.4 * frame.shape[0])]
        gray = cv2.resize(gray, None, fx=0.25, fy=0.25).astype(np.float32)
        if prev is not None:
            window = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
            (dx, _), match = cv2.phaseCorrelate(prev, gray, window)
            out.append(dx if match > 0.1 else np.nan)
        prev = gray
    cap.release()
    return np.array(out)


def best_lag(shift: np.ndarray, wheel: np.ndarray, speed: np.ndarray) -> tuple:
    """(lag in frames, correlation): frame-to-frame shifts against the wheel commands, moving frames only."""
    n = min(len(shift), len(wheel) - 1)
    shift, turn, moving = shift[:n], wheel[1:n + 1] - 50.0, speed[1:n + 1] > 0.0
    scores = []
    for lag in range(min(MAX_LAG, n - 2)):
        a, b = turn[:n - lag], shift[lag:]
        use = np.isfinite(b) & (np.abs(b) < 15.0) & moving[lag:] & moving[:n - lag]
        varied = use.sum() > 2 and a[use].std() > 0.0 and b[use].std() > 0.0
        scores.append(-np.corrcoef(a[use], b[use])[0, 1] if varied else -1.0)     # right turn: picture moves left
    if not scores or max(scores) <= -1.0:
        raise ValueError("too few moving frames with steering")
    lag = int(np.argmax(scores))
    return lag, float(scores[lag])


def main() -> int:
    ap = argparse.ArgumentParser(description="Command -> motion delay of recorded live runs")
    ap.add_argument("folders", nargs="+", type=Path, help="folders with original.mp4 and the commands CSV")
    failed = 0
    for folder in ap.parse_args().folders:
        try:
            table = next(iter(sorted(folder.glob("*.csv"))), None)
            if table is None:
                raise ValueError("no commands CSV")
            with open(table, newline="") as fh:
                rows = list(csv.DictReader(fh))
            wheel, speed = (np.array([float(r[k]) for r in rows]) for k in ("wheel", "speed"))
            lag, r = best_lag(image_shifts(folder / "original.mp4"), wheel, speed)
            print(f"{folder.name}: delay {lag * FRAME_S:.2f} s (r {r:.2f}), mean speed command {speed.mean():.1f} %")
        except (ValueError, OSError, KeyError) as exc:
            print(f"{folder}: {exc}")
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
