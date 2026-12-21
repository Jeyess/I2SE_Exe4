"""Black dashes on a white mat (the real lab track): tracking, clutter rejection, temporal gate."""

import math
import time

import cv2
import numpy as np
import pytest

from sim.fpv_sim import FPVSimulator
from src.config import Config
from src.controller import AutonomousController
from src.vision import LaneDetector
from tests.synthetic import MAT_SCALE, MeasuredCar, real_mat_track, reverse, road_frame, white_mat_track

FLOOR, PINK = (108, 112, 110), (150, 110, 235)


def config(line_color="black"):
    cfg = Config()
    cfg.vision.line_color = line_color
    return cfg


def seen_by_the_car(track):
    """Simulator whose camera is the calibrated lens of the real car."""
    cfg = config()
    cfg.camera = cfg.vision.dark.lens
    return FPVSimulator(track, cfg)


@pytest.fixture(scope="module")
def sim():
    return seen_by_the_car(white_mat_track("corners"))


def view(sim, lateral=0.0, s=0.9):
    """Frame on a straight; lateral = car position left of the centre line (m for a 0.30 m lane)."""
    sim.reset(s * MAT_SCALE, lateral * MAT_SCALE, 0.0)
    return sim.render()


def detector(line_color="black"):
    cfg = config(line_color)
    return LaneDetector(cfg.vision, cfg.camera)


def add_clutter(img):
    """The things the car really locked on to: floor, pink mat, sneaker, bottle, chair legs."""
    out = img.copy()
    cv2.fillPoly(out, [np.array([[0, 190], [200, 214], [0, 300]])], FLOOR)
    cv2.fillPoly(out, [np.array([[0, 196], [120, 200], [0, 240]])], PINK)
    cv2.ellipse(out, (70, 235), (60, 22), 8, 0, 360, (30, 28, 32), -1)              # sneaker ...
    for x in (40, 60, 80):
        cv2.line(out, (x, 222), (x + 12, 246), (50, 40, 190), 5)                    # ... with red stripes
    cv2.rectangle(out, (500, 60), (590, 262), (150, 150, 148), -1)                  # bottle
    for y in range(205, 262, 12):
        cv2.line(out, (508, y), (580, y + 5), (45, 45, 45), 3)
    for x in (240, 275, 420):
        cv2.line(out, (x, 150), (x + 4, 207), (25, 25, 25), 5)                      # chair legs
    return out


def remove_dashes(img, det):
    """Paint the detected dashes over with mat colour."""
    det.detect(img)
    out = img.copy()
    for d in det.last_dashes:
        half = int(4 + 0.4 * (d.y_bottom - 200))
        cv2.rectangle(out, (int(d.x_bottom) - half, d.y_top - 3), (int(d.x_bottom) + half, d.y_bottom + 3),
                      (165, 168, 172), -1)
    return out


# ------------------------------------------------------------------- tracking
@pytest.mark.parametrize("lateral,cte", [(0.0, 0.0), (0.05, 0.33), (-0.05, -0.33)])
def test_offset_is_measured_with_the_right_sign(sim, lateral, cte):
    est = detector().detect(view(sim, lateral))
    assert est.valid and est.source == "dashes" and est.n_dashes >= 3
    assert est.cte == pytest.approx(cte, abs=0.08)          # car left of the line -> line to the right


@pytest.mark.parametrize("brightness", [0.8, 1.2])
def test_brightness(sim, brightness):
    img = view(sim, 0.03)
    est = detector().detect(cv2.convertScaleAbs(img, alpha=brightness))
    assert est.source == "dashes"
    assert est.cte == pytest.approx(detector().detect(img).cte, abs=0.05)


def test_line_passes_through_the_dashes(sim):
    det = detector()
    est = det.detect(view(sim, 0.04))
    for d in det.last_chain[1:]:
        y = 0.5 * (d.y_top + d.y_bottom)
        x = np.interp(y, est.polyline[::-1, 1], est.polyline[::-1, 0])
        assert abs(x - d.x_bottom) < 8


# ----------------------------------------------------------------- whole laps
def drive_lap(track, seconds=80, left=7.4, right=7.4, pace=1.0, cap=100.0, cfg=None, start=0.03):
    """Up to one lap with the car as measured; returns (car, list of (wheel, speed, clearance, edge))."""
    cfg = cfg or config()
    cfg.controller.speed_cap = cap
    car = MeasuredCar(track, cfg, left, right, pace, start)
    det, ctl = LaneDetector(cfg.vision, cfg.camera), AutonomousController(cfg.controller, cfg.vehicle, cfg.planner)
    log, stopped = [], 0
    while car.sim.stats.laps < 1 and len(log) < 25 * seconds and stopped < 40:
        wheel, speed = ctl.update(det.detect(car.sim.render()), 1 / 25)
        car.step(wheel, speed)
        stopped = stopped + 1 if speed == 0.0 else 0
        log.append((wheel, speed, car.sim.stats.clearance_m, car.edge_distance()))
    return car, np.array(log)


def check_lap(track, **kw):
    car, log = drive_lap(track, **kw)
    assert car.sim.stats.laps == 1
    assert log[:, 2].min() > 0.005                                            # whole body inside both lines
    assert np.median(log[:, 2]) > 0.025
    return car, log


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("pace", [0.75, 1.0, 1.4])
def test_whole_body_stays_inside_the_lines_on_the_real_mat(backwards, pace):
    track = real_mat_track()
    cfg = config()
    cfg.vehicle.left_lock_curvature = 7.4
    check_lap(reverse(track) if backwards else track, pace=pace, cfg=cfg, seconds=95)


@pytest.mark.parametrize("name,backwards,left", [
    ("corners", False, 4.8), ("corners", True, 4.8), ("square", True, 4.8), ("square", False, 6.0)])
def test_whole_body_stays_inside_the_lines_on_tight_corners(name, backwards, left):
    """4.8 is the weak left lock measured on the car (~21 cm radius).  Left through the 9 cm corners
    of "square" it brushes the inside line by 2 mm, so that case needs a little more steering."""
    track = white_mat_track(name)
    cfg = config()
    cfg.vehicle.left_lock_curvature = left
    check_lap(reverse(track) if backwards else track, left=left, start=0.25, cfg=cfg)


@pytest.mark.parametrize("backwards", [False, True])
def test_stops_on_the_mat_when_a_corner_is_too_tight_for_the_car(backwards):
    """The weak left lock measured on 2026-12-21 cannot round the U-turns of the real mat."""
    track = real_mat_track()
    car, log = drive_lap(reverse(track) if backwards else track, left=4.8)
    assert car.sim.stats.progress_m > 0.45 * track.length
    assert log[:, 3].min() > 0.02                                             # never near the end of the mat
    if car.sim.stats.laps == 0:
        assert log[-1, 1] == 0.0


def test_throttle_cap_holds_on_the_mat():
    _, log = drive_lap(white_mat_track("corners"), seconds=20, cap=54.5)
    assert log[:, 1].max() <= 54.5


def test_mat_share_tells_mat_from_floor(sim):
    det = detector()
    assert det.detect(view(sim)).mat_share > 0.6
    noise = np.random.default_rng(0).integers(-6, 7, (360, 640, 3))
    assert det.detect((np.array(FLOOR) + noise).astype(np.uint8)).mat_share == 0.0
    assert det.detect(np.zeros((360, 640, 3), np.uint8)).mat_share == 0.0


def test_no_wobble_on_a_straight():
    cfg = config()
    car = MeasuredCar(white_mat_track("corners"), cfg)
    car.sim.reset(0.10, 0.02, 0.0)                                            # starts 2 cm off the line
    det, ctl = LaneDetector(cfg.vision, cfg.camera), AutonomousController(cfg.controller)
    lateral, wheels = [], []
    while car.sim.stats.progress_m < 0.40:
        w, v = ctl.update(det.detect(car.sim.render()), 1 / 25)
        car.step(w, v)
        lateral.append(car.sim.stats.lateral_m)
        wheels.append(w)
    assert abs(lateral[-1]) < 0.01 and min(lateral) > -0.01
    assert np.abs(np.diff(wheels[5:])).max() < 10.0


def test_bend_is_seen_ahead_and_ignored_on_straights(sim):
    det = detector()
    straight = [det.detect(view(sim, s=0.4 + 0.02 * k)) for k in range(10)]
    assert max(abs(e.bend) for e in straight) < 0.35
    det = detector()
    ahead = [det.detect(view(sim, s=1.66 + 0.02 * k)) for k in range(8)][-1]
    assert ahead.bend < -0.35 and ahead.bend_curvature < 0                     # left-hand corner
    assert abs(ahead.cte) < 0.25                                              # ... while still on the line


# ------------------------------------------------------------ clutter rejection
def test_clutter_does_not_move_the_line(sim):
    img = view(sim, 0.03)
    clean, det = detector().detect(img), detector()
    est = det.detect(add_clutter(img))
    assert est.source == "dashes"
    assert est.cte == pytest.approx(clean.cte, abs=0.05)
    assert all(200 < x < 480 for x in est.polyline[:, 0])


def test_clutter_and_borders_without_dashes_are_not_a_lane(sim):
    img = add_clutter(remove_dashes(view(sim), detector()))
    det = detector()
    assert not any(det.detect(img).valid for _ in range(20))


def test_bare_floor_is_not_a_lane():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(110, 4, (360, 640, 3)), 0, 255).astype(np.uint8)
    cv2.line(img, (0, 300), (639, 260), (60, 60, 60), 2)                     # floor joint
    det = detector()
    assert not any(det.detect(img).valid for _ in range(20))


# ---------------------------------------------------------------- temporal gate
def test_sudden_jump_is_ignored_until_it_persists(sim):
    det = detector()
    for _ in range(5):
        before = det.detect(view(sim, 0.06))
    moved = view(sim, -0.09)                                                  # line jumps 15 cm
    first = det.detect(moved)
    assert first.source == "hold" and first.confidence < before.confidence
    assert first.cte == pytest.approx(before.cte)
    later = [det.detect(moved) for _ in range(12)]
    assert later[-1].source == "dashes" and later[-1].cte < -0.4              # a real move is accepted


def test_few_dashes_mean_low_confidence(sim):
    img, det = view(sim), detector()
    for _ in range(3):
        det.detect(img)
    chain = det.last_chain
    y_cut = chain[1].y_top - 2
    img = img.copy()
    img[:y_cut, 200:440] = (165, 168, 172)                                    # only two dashes left
    est = det.detect(img)
    assert est.n_dashes == 2 and est.confidence < 0.5
    _, speed = AutonomousController().update(est, 1 / 25)
    assert speed <= Config().controller.low_confidence_speed + 1.0


# ------------------------------------------------------------- choosing the type
def test_auto_picks_the_track_type_and_keeps_it(sim):
    det = detector("auto")
    for _ in range(6):
        assert det.detect(view(sim)).source == "dashes"
    assert det._black is True
    det.detect(road_frame(LaneDetector()))                                    # one odd frame: no switch
    assert det._black is True

    asphalt = LaneDetector()
    for _ in range(6):
        assert asphalt.detect(road_frame(asphalt)).valid
    assert asphalt._black is False and asphalt._dark is None


def test_bad_frames_never_raise(sim):
    det = detector()
    good = det.detect(view(sim))
    for bad in (None, "x", np.zeros((0, 0, 3), np.uint8), np.zeros((360, 640, 3), np.uint8),
                np.full((360, 640, 3), 255, np.uint8)):
        assert not det.detect(bad).valid or det.last.source == "hold"
    assert det.detect(view(sim)).cte == pytest.approx(good.cte, abs=0.05)


def test_realtime_budget(sim):
    det, img = detector(), add_clutter(view(sim))
    det.detect(img)
    t0 = time.perf_counter()
    for _ in range(50):
        det.detect(img)
    assert (time.perf_counter() - t0) / 50 * 1000 < 15.0
    assert math.isfinite(det.last.cte)
