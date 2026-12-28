"""Live View frames (src/stream.py): main.py hands the overlay to the web launcher without slowing down."""

import json
import time

import cv2
import numpy as np

from src import main as race
from src.stream import ENV, FRAME, INFO, FrameStream, Pacer

VIDEO = "starter/video/20260629103348.mp4"


def test_without_the_launcher_nothing_is_streamed(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert FrameStream.from_env("sim") is None


def test_frames_are_written_whole_small_and_at_most_max_fps(tmp_path):
    s = FrameStream(tmp_path, "live", max_fps=10.0, width=320)
    frame = np.full((720, 1280, 3), 90, np.uint8)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.5:                       # a 100 FPS loop for half a second
        s.offer(frame, valid=True)
        time.sleep(0.01)
    s.close()
    img = cv2.imread(str(tmp_path / FRAME))
    info = json.loads((tmp_path / INFO).read_text())
    assert img.shape == (180, 320, 3)                         # downscaled, aspect kept
    assert 3 <= info["seq"] <= 6                              # ~10 a second, not 50
    assert info["mode"] == "live" and info["detection"] == 100 and 50 < info["fps"] < 120
    assert not list(tmp_path.glob("*.tmp"))


def test_offering_a_frame_costs_the_loop_little(tmp_path):
    s = FrameStream(tmp_path, "live", max_fps=1000.0)
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    took = []
    for _ in range(30):
        t = time.perf_counter()
        s.offer(frame, valid=False)
        took.append(time.perf_counter() - t)
        time.sleep(0.04)
    s.close()
    assert np.median(took) < 0.004                            # resize + copy only; the JPEG is the thread's


def test_the_pacer_holds_a_loop_to_real_time():
    p, t0 = Pacer(50.0), time.monotonic()
    for _ in range(10):
        p.wait()
    assert 0.17 < time.monotonic() - t0 < 0.4


def test_a_replay_started_by_the_launcher_streams_its_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path))
    t0 = time.monotonic()
    assert race.main(["--mode", "video", "--input", VIDEO, "--max-frames", "15"]) == 0
    assert time.monotonic() - t0 > 0.4                        # at the video's own pace, not flat out
    img = cv2.imread(str(tmp_path / FRAME))
    assert img is not None and img.shape[1] == 640
    assert json.loads((tmp_path / INFO).read_text())["mode"] == "video"
