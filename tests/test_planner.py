"""The car's real size: rear-axle pivot, body outline, border lines and the end of the mat."""

import numpy as np
import pytest

from src.config import ControllerConfig, PlannerConfig, VehicleConfig
from src.controller import AutonomousController
from src.planner import LocalMap, PathPlanner
from src.vision import LaneEstimate

DT = 1 / 25
CAR = VehicleConfig()


def row(x0, x1, y, step=0.05):
    """Points along the driving direction, from the camera (m, + = right)."""
    x = np.arange(x0, x1, step)
    return np.stack([x, np.full(len(x), y)], 1)


def wall(x, y0=-0.2, y1=0.2):
    y = np.arange(y0, y1, 0.005)
    return np.stack([np.full(len(y), x), y], 1)


def corner(at, side, radius=0.09):
    """Dashes: straight on for ``at`` metres, then a 90 degree bend to ``side`` (-1 left, +1 right)."""
    a = np.arange(0.0, np.pi / 2, 0.05 / radius)
    arc = np.stack([at + radius * np.sin(a), side * radius * (1 - np.cos(a))], 1)
    out = np.stack([np.full(3, at + radius), side * (radius + np.array([0.03, 0.08, 0.13]))], 1)
    return np.vstack([row(at % 0.05 + 0.05, at - 0.01, 0.0), arc, out])


def estimate(dashes, borders=np.zeros((0, 2)), edges=np.zeros((0, 2)), mat_share=0.9):
    return LaneEstimate(valid=len(dashes) > 0, confidence=1.0, source="dashes" if len(dashes) else "none",
                        mat_share=mat_share, dashes_m=dashes, borders_m=borders, edges_m=edges)


def settle(est, n=15):
    """(wheel, speed) and controller after ``n`` equal frames.  No scrub push: the picture stands
    still, which would look like a stuck car."""
    ctl = AutonomousController(ControllerConfig(scrub_speed=0.0))
    for _ in range(n):
        out = ctl.update(est, DT)
    return out, ctl


# ------------------------------------------------------------- rear-axle pivot
def test_the_map_turns_about_the_rear_axle():
    """Turning on the spot about the rear axle swings the camera sideways; the dashes do not move."""
    m = LocalMap(PlannerConfig(), CAR)
    dashes = row(0.05, 0.35, 0.0)
    m.update(dashes, np.zeros((0, 2)), 0.0, DT)
    start = m.pos.copy()
    lens = np.array([CAR.axle_to_camera_m, 0.0])
    for yaw in np.linspace(0.01, 0.2, 20):                                    # car turns right
        c, s = np.cos(yaw), np.sin(yaw)
        p = dashes + lens
        seen = np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c], 1) - lens
        m.update(seen, np.zeros((0, 2)), 0.0, DT)
    assert m.yaw == pytest.approx(0.2, abs=0.02)
    assert np.hypot(*(m.pos - start)) < 0.006


def test_measured_speed_follows_the_dashes():
    m = LocalMap(PlannerConfig(), CAR)
    for k in range(20):                                                       # 10 cm/s
        m.update(row(0.05, 0.36, 0.0) - [0.1 * DT * k, 0.0], np.zeros((0, 2)), 0.0, DT)
    assert m.v == pytest.approx(0.10, abs=0.015) and abs(m.yaw_rate) < 0.05


def test_corner_starts_when_the_rear_axle_gets_there_not_the_camera():
    """Far ahead: straight or slightly outwards.  Close: full lock towards the corner."""
    for side in (-1, 1):
        far = (settle(estimate(corner(0.24, side)))[0][0] - 50.0) * side
        near = (settle(estimate(corner(0.03, side)))[0][0] - 50.0) * side
        assert far < 12.0
        assert near > 20.0


def test_swings_out_before_a_corner_that_is_tighter_than_the_steering():
    """9 cm corner, 21 cm turning radius to the left: a little to the right first."""
    assert settle(estimate(corner(0.18, -1)))[0][0] > 55.0


def test_left_lock_is_weaker_than_right():
    assert CAR.curvature(-1.0) == pytest.approx(-CAR.left_lock_curvature)
    assert CAR.curvature(1.0) == pytest.approx(CAR.right_lock_curvature)
    p = PathPlanner(PlannerConfig(), CAR)
    x, y, yaw = p._paths((0.0, 0.0, 0.0))
    left, right = yaw[:, -1].min(), yaw[:, -1].max()
    assert -left < right


# -------------------------------------------------------------- body and borders
def test_outline_has_the_real_size():
    fwd, right = CAR.outline().T
    assert np.ptp(fwd) == pytest.approx(0.068) and np.ptp(right) == pytest.approx(0.042)
    assert fwd.min() == pytest.approx(-0.015)                                 # rear bumper behind the axle


def test_clearance_is_measured_from_the_side_of_the_car():
    """Centred between lines 6.5 cm away, a 4.2 cm wide body has 4.4 cm on either side."""
    est = estimate(row(0.05, 0.4, 0.0), np.vstack([row(0.05, 0.4, -0.065, 0.005), row(0.05, 0.4, 0.065, 0.005)]))
    _, ctl = settle(est)
    assert ctl.planner.plan().clearance_m == pytest.approx(0.044, abs=0.007)


@pytest.mark.parametrize("side", [-1, 1])
def test_steers_away_from_a_close_border(side):
    """The line itself says straight on, but a border comes within 3 cm of the body."""
    dashes = row(0.05, 0.4, 0.0)
    (free, _), _ = settle(estimate(dashes))
    (wheel, _), _ = settle(estimate(dashes, row(0.0, 0.4, side * 0.035, 0.005)))
    assert free == pytest.approx(50.0, abs=3.0)
    assert (wheel - free) * side < -4.0


# ----------------------------------------------------- braking and the mat's edge
def test_brakes_when_the_body_is_about_to_touch_a_border():
    dashes = row(0.05, 0.4, 0.0)
    (_, free), _ = settle(estimate(dashes))
    (_, speed), ctl = settle(estimate(dashes, wall(0.12)))                    # line across the lane
    assert free == ctl.cfg.max_speed
    assert 0.0 < speed <= ctl.cfg.corner_speed


def test_slows_down_for_a_corner_in_view():
    (_, straight), ctl = settle(estimate(row(0.05, 0.4, 0.0)))
    (_, bend), _ = settle(estimate(corner(0.15, 1)))
    assert straight == ctl.cfg.max_speed and bend <= ctl.cfg.corner_speed + 1.0


def test_stops_before_the_end_of_the_mat():
    dashes = row(0.05, 0.4, 0.0)
    assert settle(estimate(dashes, edges=wall(0.25)))[0][1] > 0.0             # still room to turn
    assert settle(estimate(dashes, edges=wall(0.03)))[0][1] == 0.0            # nose at the edge


def test_edge_beside_the_lane_does_not_stop_the_car():
    est = estimate(row(0.05, 0.4, 0.0), edges=row(0.0, 0.5, 0.10, 0.005))
    assert settle(est)[0][1] > 60.0


def test_one_wrong_frame_does_not_make_an_edge():
    _, ctl = settle(estimate(row(0.05, 0.4, 0.0)))
    ctl.update(estimate(row(0.05, 0.4, 0.0), edges=wall(0.05, -0.03, 0.03)[::2]), DT)
    assert all(ctl.update(estimate(row(0.05, 0.4, 0.0)), DT)[1] > 0.0 for _ in range(10))


def test_blind_drive_follows_the_remembered_line_and_ends():
    _, ctl = settle(estimate(corner(0.07, 1)))
    speeds = [ctl.update(estimate(np.zeros((0, 2))), DT) for _ in range(120)]
    assert speeds[10][0] > 60.0 and 0.0 < speeds[10][1] <= ctl.cfg.corner_speed
    assert speeds[-1][1] == 0.0                                               # not for ever
    _, ctl = settle(estimate(corner(0.10, 1)))
    assert ctl.update(estimate(np.zeros((0, 2)), mat_share=0.4), DT)[1] == 0.0    # less mat ahead: at once


def test_push_against_scrub_ends_when_the_car_moves():
    ctl = AutonomousController()
    for _ in range(60):                                                       # stuck in a corner
        _, stuck = ctl.update(estimate(corner(0.08, 1)), DT)
    assert stuck > ctl.cfg.corner_speed + 5.0
    ctl.planner.map.v = 0.12
    ctl.planner.map._poses.clear()                                            # keeps the speed set above
    assert ctl.update(estimate(corner(0.08, 1)), DT)[1] <= ctl.cfg.corner_speed + 0.5


# ------------------------------------------------------------------ robustness
def test_another_line_is_ignored():
    """Dashes of a neighbouring lane must not replace the line being followed."""
    _, ctl = settle(estimate(row(0.05, 0.2, 0.0)))
    path = ctl.planner.map.path.copy()
    ctl.update(estimate(wall(0.30)[::10]), DT)
    assert not ctl.planner.map.seen and len(ctl.planner.map.path) == len(path)


def test_reset_forgets_the_map():
    _, ctl = settle(estimate(corner(0.10, 1)))
    ctl.reset()
    assert len(ctl.planner.map.path) == 0 and ctl.speed == 0.0
