"""Hardware Gate 2: autonomous laps in the FPV simulator, fully headless."""

import csv
import json
import os

import cv2
import pytest

from sim.tracks import make_track
from src.config import Config
from src.controller import AutonomousController, SimCarInterface
from src.main import main
from src.vision import LaneDetector


def race(track, duration=60.0, lateral=0.0, yaw=0.0, s0=0.0, brightness=1.0, distance=None):
    cfg = Config()
    car = SimCarInterface(track, cfg)
    det = LaneDetector(cfg.vision, cfg.camera)
    ctl = AutonomousController(cfg.controller)
    with car:
        car.sim.reset(s0, lateral, yaw)
        car.sim.brightness = brightness
        dt = 1.0 / car.fps
        for _ in range(int(duration * car.fps)):
            if distance and car.sim.stats.progress_m >= distance:
                break
            ok, frame = car.read_frame()
            wheel, speed = ctl.update(det.detect(frame), dt)
            assert 0 <= wheel <= 100 and 0 <= speed <= 100
            car.send(wheel, speed)
    return car.sim.stats


@pytest.mark.parametrize("track", ["primary", "unseen"])
def test_clean_lap_under_60s(track):
    st = race(track)
    assert st.offtrack_events == 0, f"{track}: {st.offtrack_events} off-track events"
    assert st.clean_laps >= 1
    assert st.best_lap is not None and st.best_lap < 60.0
    assert st.mean_abs_lateral < 0.15 * 0.30 * 2   # well inside the lane on average


@pytest.mark.parametrize("track,lateral,yaw", [("primary", 0.075, -15.0), ("unseen", -0.075, 15.0)])
def test_recovers_from_offset_start(track, lateral, yaw):
    """After 5 m the car is where an undisturbed car would be.  (The offset itself depends on the
    place: in bends the car always runs a few centimetres off the centre line.)"""
    st = race(track, duration=20.0, lateral=lateral, yaw=yaw, s0=1.0, distance=5.0)
    ref = race(track, duration=20.0, s0=1.0, distance=5.0)
    assert st.progress_m >= 5.0 and ref.progress_m >= 5.0
    assert st.offtrack_events == 0
    assert abs(st.lateral_m - ref.lateral_m) < 0.03      # two laps differ by ~2 cm in bends anyway


@pytest.mark.parametrize("brightness", [0.7, 1.3])
def test_lighting_variation(brightness):
    st = race("unseen", duration=15.0, brightness=brightness)
    assert st.offtrack_events == 0 and st.progress_m > 5.0


def test_tracks_are_different_and_drivable():
    a, b = make_track("primary", ppm=50), make_track("unseen", ppm=50)
    assert abs(a.length - b.length) > 0.3
    for t in (a, b):
        assert t.min_radius > 0.25            # > half lane width, > car turning radius
        assert t.min_separation() > 0.6       # neighbouring sections never touch


def test_cli_sim_record_end_to_end(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"recorder": {"root_dir": str(tmp_path / "rec")}}))
    rc = main(["--mode", "sim", "--track", "unseen", "--duration", "2", "--record", "--headless",
               "--config", str(cfg_path)])
    assert rc == 0
    (run_dir,) = list((tmp_path / "rec").iterdir())
    counts = []
    for name in ("original.mp4", "overlay.mp4"):
        cap = cv2.VideoCapture(str(run_dir / name))
        n = 0
        while cap.read()[0]:
            n += 1
        counts.append(n)
    with open(run_dir / "commands.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    assert counts[0] == counts[1] == len(rows) - 1 == 60
    assert rows[0] == ["time", "frame", "wheel", "speed"]
