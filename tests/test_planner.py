"""The car's real size: rear-axle pivot, body outline, border lines and the end of the mat."""

import math
from dataclasses import replace

import numpy as np
import pytest

from src.config import ControllerConfig, PlannerConfig, VehicleConfig
from src.controller import AutonomousController
from src.planner import LocalMap, PathPlanner, Plan
from src.vision import LaneEstimate

DT = 1 / 25
CAR = VehicleConfig()
CAR_LENS = np.array([CAR.axle_to_camera_m, 0.0])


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


def settle(est, n=15, **cfg):
    """(wheel, speed) and controller after ``n`` equal frames.  No scrub push: the picture stands
    still, which would look like a stuck car."""
    ctl = AutonomousController(ControllerConfig(**dict(dict(scrub_speed=0.0), **cfg)))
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
    assert 0.0 < speed <= ctl.cfg.mat_corner_speed


def test_slows_down_for_a_corner_in_view():
    (_, straight), ctl = settle(estimate(row(0.05, 0.4, 0.0)))
    (_, bend), _ = settle(estimate(corner(0.15, 1)))
    assert straight == ctl.cfg.max_speed and bend <= ctl.cfg.mat_corner_speed + 1.0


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
    _, ctl = settle(estimate(corner(0.07, 1)), reverse_recovery=False)        # (a three-point turn would follow)
    speeds = [ctl.update(estimate(np.zeros((0, 2))), DT) for _ in range(250)]
    assert speeds[10][0] > 60.0 and 0.0 < speeds[10][1] <= ctl.cfg.mat_corner_speed
    assert speeds[-1][1] == 0.0                                               # not for ever
    _, ctl = settle(estimate(corner(0.10, 1)), reverse_recovery=False)
    low = [ctl.update(estimate(np.zeros((0, 2)), mat_share=0.4), DT)[1] for _ in range(6)]
    assert low[0] > 0.0 and low[-1] == 0.0                     # less mat ahead: after share_hold_s, not one frame


def test_blind_limit_counts_distance_for_a_crawling_car():
    """Run 2026-12-22 12:24: 3.5 s without dashes at 2 cm/s (7 cm) ended in a needless stop."""
    c = ControllerConfig()
    for v, still_going in ((0.02, True), (0.08, False)):
        _, ctl = settle(estimate(corner(0.07, 1)), reverse_recovery=False)
        for _ in range(int(4.0 / DT)):
            ctl.planner.map.v = v
            ctl.planner.map._drive, ctl.planner.map._gain = 0.0, None        # keep v as set
            _, speed = ctl.update(estimate(np.zeros((0, 2))), DT)
        assert (speed > 0.0) == still_going, v
        assert c.blind_max_s < 10.0


def at_speed(ctl, v, est, n=1):
    """Speeds of ``n`` frames with the measured speed held at ``v`` (m/s)."""
    out = []
    for _ in range(n):
        ctl.planner.map.v = v
        ctl.planner.map._poses.clear()                                        # keeps the speed set above
        out.append(ctl.update(est, DT)[1])
    return np.array(out)


def planned(ctl, n=1, v=0.04, **plan):
    """Speeds of ``n`` frames in which the planner answers ``plan`` (default: in a U-turn at full lock,
    clear of the borders) and the car really rolls at ``v`` m/s."""
    base = dict(steer=-1.0, clearance_m=0.03, edge_m=1.0, demand=1.0, far_demand=1.0, ahead_m=0.3, angle=-0.3)
    ctl.planner.plan = lambda: Plan(**dict(base, **plan))
    return at_speed(ctl, v, estimate(row(0.05, 0.2, 0.0)), n)


def test_throttle_is_steady_in_a_slow_turn():
    """4-6 cm/s at full lock is as fast as the scrubbing tyres allow: no pulsing at such speeds."""
    ctl = AutonomousController()
    planned(ctl, 40)
    speeds = np.concatenate([planned(ctl, v=v, steer=s, demand=d) for v, s, d in
                             zip(np.tile([0.035, 0.06, 0.045, 0.07], 8), np.tile([-1.0, -0.8, -0.9], 11),
                                 np.tile([1.0, 0.8, 0.9, 0.95], 8))])
    assert speeds == pytest.approx(ctl.cfg.scrub_speed)


def test_no_push_out_of_full_lock():
    """Out of a turn the car is still slow, but a push there launched it into the next corner."""
    ctl = AutonomousController()
    planned(ctl, 40)
    exit_ = planned(ctl, 25, steer=-0.3, demand=0.3, far_demand=0.3, ahead_m=0.4, angle=0.0)
    assert exit_[-1] == pytest.approx(ctl.cfg.max_speed)                      # gone, back to the plain speed
    assert (exit_ <= ctl.cfg.scrub_speed).all() and exit_[8] < exit_[0]


def test_border_warning_holds_a_rolling_car_and_lets_a_crawling_one_push():
    """A border warning holds a car that rolls to caution_speed.  At full lock beside a painted border
    the floor rises with the distance to the real end of the mat (run 2026-12-22 17:51 spent 56 % of
    its lap at <= 64 %, 2-4 cm/s), and a car that only crawls there may push, up to lock_push_speed
    with the mat edge far away.  Close to the mat edge the strict cap and a slow push to
    mat_corner_speed stay (a surge there would leave the mat)."""
    ctl = AutonomousController()
    c = ctl.cfg
    assert planned(ctl, 40)[-1] == pytest.approx(c.scrub_speed)
    near = planned(ctl, 25, v=0.06, clearance_m=-0.01)
    assert near[-1] == pytest.approx(c.lock_caution_speed)                   # painted border, mat edge far away
    edge = planned(AutonomousController(), 25, v=0.06, clearance_m=-0.01, edge_m=c.caution_edge_min_m)
    assert edge[-1] == pytest.approx(c.caution_speed)                        # the end of the mat close by: strict
    mid = planned(AutonomousController(), 25, v=0.06, clearance_m=-0.01,
                  edge_m=0.5 * (c.caution_edge_min_m + c.caution_edge_m))
    assert mid[-1] == pytest.approx(0.5 * (c.caution_speed + c.lock_caution_speed))
    wide = planned(AutonomousController(), 25, v=0.06, clearance_m=-0.01, steer=-0.3, demand=0.3)
    assert wide[-1] <= c.caution_speed + 1e-6                                # not at full lock: strict
    crawl = planned(ctl, 60, v=0.03, clearance_m=-0.01)                       # crawling: push builds again
    assert crawl[-1] == pytest.approx(c.lock_push_speed)
    assert (np.diff(crawl) <= c.max_speed_rise * DT + 1e-6).all()
    slow = planned(AutonomousController(), 60, v=0.03, clearance_m=-0.01, edge_m=c.push_edge_min_m)
    assert slow[-1] <= c.mat_corner_speed + 1e-6 and slow[10] < crawl[10] - 5.0   # mat edge close: slow, capped
    after = planned(ctl, 40)                                                  # warning over: full push, gently
    assert (np.diff(after) <= c.max_speed_rise * DT + 1e-6).all() and after[-1] == pytest.approx(c.scrub_speed)
    assert planned(ctl, 3, edge_m=0.0)[-1] == 0.0                             # and the edge stops


def test_a_two_dash_chain_on_the_mat_keeps_its_speed():
    """On the mat the map, not the chain of this frame, tells where the line is: a chain of only 2
    dashes (confidence 0.44) held 54 % on a straight for 2 s (run 2026-12-22 17:51)."""
    ctl = AutonomousController()
    est = replace(estimate(row(0.05, 0.4, 0.0)), confidence=0.44)
    assert at_speed(ctl, 0.15, est, 25)[-1] == pytest.approx(ctl.cfg.max_speed)
    ctl = AutonomousController(ControllerConfig(mat_min_confidence=0.5))     # the old cap, still available
    assert at_speed(ctl, 0.15, est, 25)[-1] == pytest.approx(ctl.cfg.low_confidence_speed)


def test_no_push_while_blind():
    """Without dashes the real speed is not measured: the push fades and the car turns no faster than
    a blind turn (the corner entry speed, or the slower transition_speed of a corner)."""
    ctl = AutonomousController()
    c = ctl.cfg
    assert planned(ctl, 40)[-1] == pytest.approx(c.scrub_speed)
    ctl.planner.map.seen = False
    out = at_speed(ctl, 0.02, estimate(np.zeros((0, 2))), 40)
    assert (np.diff(out) <= 1e-6).all() and out[-1] == pytest.approx(min(c.mat_entry_speed, c.transition_speed))


def test_push_shrinks_near_the_end_of_the_mat():
    """Run 2026-12-22 11:54: a full push 6.5 cm from the mat edge broke the tyres loose."""
    out = []
    for edge in (0.20, 0.065, 0.02):
        ctl = AutonomousController()
        out.append(planned(ctl, 40, edge_m=edge)[-1])
    c = ControllerConfig()
    assert out[0] == pytest.approx(c.scrub_speed) and c.mat_corner_speed < out[1] < c.scrub_speed - 1.0
    assert out[2] == pytest.approx(c.mat_corner_speed)


def test_a_car_rolling_loose_towards_the_end_of_the_mat_stops():
    """White mat, run 2026-12-22 20:58 at 40.4-40.9 s: out of a 75 % push at right lock the tyres let go;
    at 50-58 % and full left lock it still rolled at 15-22 cm/s with the end of the mat 2-4 cm from the
    planned body, and its front wheels went over the edge.  Now, near full lock: a stop until it slows down."""
    c = ControllerConfig()
    assert planned(AutonomousController(), 3, v=0.18, edge_m=0.03)[-1] == 0.0
    assert planned(AutonomousController(), 3, v=0.18, edge_m=0.20)[-1] > 0.0      # far from the edge
    assert planned(AutonomousController(), 3, v=0.04, edge_m=0.03)[-1] >= c.caution_speed - 1e-6  # crawling
    assert planned(AutonomousController(), 3, v=0.18, edge_m=0.03, steer=-0.75)[-1] == 0.0
    assert planned(AutonomousController(), 3, v=0.18, edge_m=0.03, steer=0.0)[-1] > 0.0     # straight on


def test_short_chute_keeps_the_transition_speed():
    ctl = AutonomousController()
    c = ctl.cfg
    clear = dict(steer=0.0, demand=0.0, far_demand=0.0, ahead_m=0.45, angle=0.0)
    assert planned(ctl, 25, v=0.1, **clear)[-1] == pytest.approx(c.max_speed)
    for other in (dict(far_demand=0.8), dict(ahead_m=0.2), dict(angle=0.35)):   # bend, short view, not lined up
        assert planned(ctl, 3, v=0.1, **dict(clear, **other))[-1] == pytest.approx(c.transition_speed)


def test_a_car_that_runs_away_is_slowed_down():
    ctl = AutonomousController()
    line = estimate(row(0.05, 0.4, 0.0))
    assert at_speed(ctl, 0.15, line, 25)[-1] == pytest.approx(ctl.cfg.max_speed)
    assert at_speed(ctl, 0.40, line, 2)[-1] == pytest.approx(ctl.cfg.mat_entry_speed)


def test_push_against_scrub_ends_when_the_car_moves():
    ctl = AutonomousController()
    stuck = planned(ctl, 60, v=0.02)[-1]                                      # stuck in a corner
    assert stuck > ctl.cfg.mat_corner_speed + 5.0
    assert planned(ctl, 1, v=0.12)[-1] <= ctl.cfg.mat_corner_speed + 0.5


def test_line_keeps_its_bend_beyond_the_last_dash():
    """Dashes that leave the picture on the way into a corner: the line goes on curving."""
    m = LocalMap(PlannerConfig(), CAR)
    m.update(corner(0.05, 1, radius=0.15)[:4], np.zeros((0, 2)), 0.0, DT)      # cut in the bend
    known, line = m.to_car(m.path), m.line()
    end = line[-1]
    assert end[1] > known[-1, 1] + 0.15                                       # well to the right ...
    straight = known[-1] + 0.25 * (known[-1] - known[-3]) / np.hypot(*(known[-1] - known[-3]))
    assert end[1] > straight[1] + 0.05                                        # ... more than straight on


def test_without_dashes_a_border_line_shows_the_lane():
    """Half a lane from the visible border line counts as the centre while no dash is seen."""
    p = PathPlanner(PlannerConfig(), CAR)
    line = row(0.0, 0.4, 0.0)
    border = row(0.0, 0.4, 0.065 + 0.04, 0.005)                               # border 4 cm further right than expected
    off, _, _ = p._grids(line, border, blind=False)
    off_blind, _, _ = p._grids(line, border, blind=True)
    at = np.array([0.2]), np.array([0.04])                                    # 4 cm right of the old line
    assert p._look_up(off_blind, *at)[0] < 0.005 < p._look_up(off, *at)[0]


# ------------------------------------------------------------------ robustness
def test_another_line_is_ignored():
    """Dashes of a neighbouring lane must not replace the line being followed."""
    _, ctl = settle(estimate(row(0.05, 0.2, 0.0)))
    path = ctl.planner.map.path.copy()
    ctl.update(estimate(wall(0.30)[::10]), DT)
    assert not ctl.planner.map.seen and len(ctl.planner.map.path) == len(path)


def test_the_known_line_shifted_as_a_whole_is_still_the_known_line():
    """Spinning at full lock, the pose fell 2-5 cm behind within two frames after the dashes came back
    (run 2026-12-22 20:28 at 27.9 s).  They were taken for another line for 2 s and the car went on
    round the remembered bend, past the end of the corner.  A chain shifted as a whole is matched again;
    dashes scattered round the line, or single ones, are not."""
    def shifted(offsets, chained=True):
        m = LocalMap(PlannerConfig(), CAR)
        line = row(0.06, 0.30, 0.0)
        m.update(line, np.zeros((0, 2)), 0.0, DT)
        m.update(line + offsets, np.zeros((0, 2)), 0.0, DT, chained=chained)
        return m
    m = shifted(np.array([0.0, 0.04]))                                        # 4 cm to the side, all together
    assert m.seen and np.hypot(*(m.pos - np.zeros(2))) > 0.03                 # the pose is corrected
    assert not shifted(np.array([0.0, 0.04]), chained=False).seen             # single finds: no
    scattered = np.stack([np.zeros(5), [0.045, -0.045, 0.045, -0.045, 0.045]], 1)
    assert not shifted(scattered).seen                                        # scattered: no
    assert not shifted(np.array([0.0, 0.09])).seen                            # the next lane over: no


def test_reset_forgets_the_map():
    _, ctl = settle(estimate(corner(0.10, 1)))
    ctl.reset()
    assert len(ctl.planner.map.path) == 0 and ctl.speed == 0.0


# ---------------------------------------------------------- three-point turn
def blind_until_stop(ctl, n=250, **kw):
    """(wheel, speed) of up to ``n`` frames without dashes, the car crawling at 4 cm/s."""
    out = []
    for _ in range(n):
        ctl.planner.map.v = 0.04
        ctl.planner.map._drive, ctl.planner.map._gain = 0.0, None
        out.append(ctl.update(estimate(np.zeros((0, 2)), **kw), DT))
    return np.array(out)


def phases(log):
    """Runs of equal sign of the speed: [(sign, frames), ...]."""
    sign = np.sign(log[:, 1]).astype(int)
    cut = np.flatnonzero(np.diff(sign)) + 1
    return [(int(p[0]), len(p)) for p in np.split(sign, cut)]


def test_three_point_turn_when_a_blind_turn_at_full_lock_ends():
    """Run 2026-12-22 13:42: in the pink mat's hairpin the dashes stayed out of view at full left lock
    and the car stopped.  Now: stand, back up at the other lock, stand, forward at the turning lock."""
    _, ctl = settle(estimate(corner(0.07, -1)))
    log = blind_until_stop(ctl, 900)
    c = ctl.cfg
    first = np.flatnonzero(log[:, 1] < 0.0)[0]
    assert np.all(log[first - 5:first, 1] == 0.0)                             # a pause first ...
    assert np.all(log[first - 5:first, 0] == 100.0)                           # (wheels at once at the other lock)
    assert log[first, 0] == 100.0 and log[first, 1] == -c.reverse_speed      # ... then back at full right
    assert all(0.5 < n * DT <= c.reverse_max_s + DT for sgn, n in phases(log) if sgn < 0)
    back = np.flatnonzero(log[:, 1] < 0.0)
    after = log[back[0]:][np.flatnonzero(log[back[0]:, 1] >= 0.0)[0]:]
    assert after[0, 1] == 0.0 and after[:, 1].max() > 0.0                    # pause, then forward ...
    assert after[after[:, 1] > 0.0][0, 0] == 0.0                              # ... at full left lock
    # bounded: three tries, then it stands for good
    assert sum(1 for sgn, _ in phases(log) if sgn < 0) == c.recover_tries
    assert np.all(log[-20:, 1] == 0.0)


def test_no_three_point_turn_on_a_straight_stop_or_when_switched_off():
    _, ctl = settle(estimate(row(0.05, 0.4, 0.0)))                           # dashes lost going straight on
    assert blind_until_stop(ctl)[:, 1].min() == 0.0
    _, ctl = settle(estimate(corner(0.07, -1)), reverse_recovery=False)
    assert blind_until_stop(ctl, 400)[:, 1].min() == 0.0


def test_backing_up_stops_short_of_a_mat_edge_behind():
    """Edges remembered behind the car shorten the way back; right behind it, no turn at all."""
    p = PathPlanner(PlannerConfig(), CAR)
    assert p.room(7.4, 0.07, backwards=True, gap=0.03) == 0.07                # nothing known: full way
    p.map.edges = wall(-0.12)
    room = p.room(7.4, 0.07, backwards=True, gap=0.03)
    assert 0.0 < room < 0.07
    p.map.edges = wall(-0.05)
    assert p.room(7.4, 0.07, backwards=True, gap=0.03) == 0.0
    _, ctl = settle(estimate(corner(0.07, -1)))
    log = blind_until_stop(ctl, 400)
    stop = np.flatnonzero(np.diff(np.sign(log[:, 1])) < 0)[0] + 1             # first pause
    _, ctl = settle(estimate(corner(0.07, -1)))
    blind_until_stop(ctl, stop)                                               # the same, up to the pause
    m = ctl.planner.map
    m.edges = m._to_map(wall(-0.05) - CAR_LENS)                               # mat edge 3.5 cm behind the bumper
    m._ages["edges"] = np.tile([m._time, m._driven], (len(m.edges), 1))
    assert blind_until_stop(ctl, 40)[:, 1].min() == 0.0                       # stands, never backs into it


def nose_edge(side=-1):
    """Mat edge 1 cm beside the front of the car (car frame), on ``side``."""
    o = CAR.outline()
    x = np.arange(o[:, 0].max() - 0.03, o[:, 0].max() + 0.06, 0.005)
    y = o[:, 1].min() - 0.01 if side < 0 else o[:, 1].max() + 0.01
    return np.stack([x, np.full(len(x), y)], 1)


def test_backs_up_straight_when_the_nose_would_swing_over_the_edge():
    """Same run, 41.6 s: stopped at full left lock with the front at the left edge of the mat.  Backing up
    at right lock swings the nose further left, so the turn was given up and the car stood for good with
    the wheels at 100 %.  Straight back takes it away from the edge."""
    p = PathPlanner(PlannerConfig(), CAR)
    p.map.edges = nose_edge()
    assert p.room(float(CAR.curvature(1)), 0.055, backwards=True, gap=0.03) < ControllerConfig().reverse_min_m
    assert p.room(0.0, 0.055, backwards=True, gap=0.03) == 0.055
    _, ctl = settle(estimate(corner(0.07, -1)))
    log = blind_until_stop(ctl, 400)
    stop = np.flatnonzero(np.diff(np.sign(log[:, 1])) < 0)[0] + 1             # first pause
    _, ctl = settle(estimate(corner(0.07, -1)))
    blind_until_stop(ctl, stop)                                               # up to the pause
    m = ctl.planner.map
    m.edges = m._to_map(nose_edge() - CAR_LENS)
    m._ages["edges"] = np.tile([m._time, m._driven], (len(m.edges), 1))
    log = blind_until_stop(ctl, 60)
    back = log[log[:, 1] < 0.0]
    assert len(back) and np.all(back[:, 0] == 50.0)                           # backs up, wheels straight


def test_a_braked_car_is_planned_where_it_stands():
    """White mat, run 2026-12-23 10:53: the near-edge brake stopped the car at full right lock; the plan
    still took it 0.44 s on at the last measured 20 cm/s (9 cm), past the end of the mat, so it stood
    for good.  Stops (and backing up) sent within the response delay do not carry the car on."""
    p = PathPlanner(PlannerConfig(), CAR)
    p.map.v = 0.20
    for _ in range(15):
        p.note_command(1.0, DT, 0.0)
    assert p._start() == (0.0, 0.0, 0.0)
    for _ in range(15):
        p.note_command(1.0, DT, 68.0)
    assert math.hypot(*p._start()[:2]) > 0.07                                 # rolling: 0.44 s on


def test_no_room_either_way_keeps_the_wheels_at_the_lock():
    """Same run: neither the other lock nor straight back had room; the pause swung the wheels straight
    and the car stood there at 50 %.  Now it stops at once with the wheels left at the lock."""
    _, ctl = settle(estimate(corner(0.07, -1)))
    log = blind_until_stop(ctl, 400)
    stop = np.flatnonzero(np.diff(np.sign(log[:, 1])) < 0)[0] + 1             # first pause
    _, ctl = settle(estimate(corner(0.07, -1)))
    blind_until_stop(ctl, stop)
    m = ctl.planner.map
    m.edges = m._to_map(np.vstack([wall(-0.05), nose_edge()]) - CAR_LENS)     # behind and beside the nose
    m._ages["edges"] = np.tile([m._time, m._driven], (len(m.edges), 1))
    wheel = ctl.wheel
    log = blind_until_stop(ctl, 40)
    assert np.all(log[:, 1] == 0.0) and np.all(log[:, 0] == wheel) and abs(wheel - 50.0) >= 25.0


def forward_after_backing(white, shares):
    """(wheel, speed) of the forward phase of a three-point turn (blind, left corner) seeing ``shares``."""
    _, ctl = settle(estimate(corner(0.07, -1)))
    ctl.white_mat = white
    log = blind_until_stop(ctl, 900)
    first = int(np.flatnonzero(log[:, 1] < 0.0)[0])
    back = int(np.flatnonzero(log[first:, 1] >= 0.0)[0])
    _, ctl = settle(estimate(corner(0.07, -1)))
    ctl.white_mat = white
    blind_until_stop(ctl, first + back + 8)                                   # into the forward phase
    assert ctl.recover is not None and ctl.recover["phase"] == "forward"
    return back, np.array([ctl.update(estimate(np.zeros((0, 2)), mat_share=s), DT) for s in shares])


def test_a_lurch_after_backing_up_is_no_mat_edge():
    """White mat, run 2026-12-23 11:50 at 37.0 s: driving off after a three-point turn the car lurched and
    the camera looked up for 3-4 frames (mat share 0.88 -> 0.19); that one dip ended the forward phase
    and a second reverse took the car off the mat.  A dip must last share_hold_s; a real edge still stops."""
    _, out = forward_after_backing(True, [0.9, 0.19, 0.26, 0.18, 0.9, 0.9])
    assert np.all(out[:, 1] > 0.0)                                            # drives on
    _, out = forward_after_backing(True, [0.9] + [0.3] * 8)
    assert out[-1, 1] <= 0.0 and out[:5, 1].min() > 0.0                       # mat really ends: not at once


def test_backing_up_on_the_white_mat_is_shorter_in_time():
    """Same run: the white mat lets the car back at 3.4-5.8 cm/s against 2.3 on the pink one; timed for
    the pink mat it backed 9 cm instead of 5.5, its rear to the mat edge."""
    c = ControllerConfig()
    pink, _ = forward_after_backing(False, [0.9])
    white, _ = forward_after_backing(True, [0.9])
    assert pink * DT == pytest.approx(c.reverse_m / c.reverse_mps, abs=2 * DT)
    assert white * DT == pytest.approx(c.reverse_m / c.white_reverse_mps, abs=2 * DT)


def test_blind_in_a_turn_the_car_is_taken_to_crawl():
    """Run 2026-12-22 15:46: the speed per throttle learnt on the way into a bend (dashes beside the lens
    edge, 13-17 cm/s measured, 3-4 cm/s real) made the blind car turn 3x too far on the map, the line
    seemed to bend left and the wheels let go of the right lock.  Blind and turning: as fast as the bench
    measured at full lock for that throttle (56 %: ~3 cm/s)."""
    cfg = PlannerConfig()
    for curvature, capped in ((5.0, True), (0.5, False)):
        m = LocalMap(cfg, VehicleConfig())
        m.v, m._gain, m._drive = 0.15, 0.006, 20.0                            # learnt: 12 cm/s at this throttle
        m.update(np.zeros((0, 2)), np.zeros((0, 2)), curvature, DT, throttle=56.0)
        assert (m.v <= 0.035) == capped


def test_dead_reckoning_backwards():
    m = LocalMap(PlannerConfig(), CAR)
    m.coast(-0.05, 0.0)
    assert m.pos == pytest.approx([-0.05, 0.0])
    m.coast(-0.05, 7.4)                                                       # backwards at right lock:
    assert m.yaw == pytest.approx(-0.37) and m.pos[1] > 0.0                   # nose turns left, rear goes right


def test_three_point_turn_also_from_the_right_sides_planner_steps():
    """Run 2026-12-22 14:47: the right side's planner steps give wheel 79.9 % and 89.9 %; the stop came
    at 79.9 %, 0.1 short of the old 80 % trigger, and stayed a stop."""
    ctl = AutonomousController()
    for wheel, turn in ((79.9, True), (20.1, True), (75.0, True), (74.0, False), (50.0, False)):
        ctl.wheel = wheel
        assert ctl._may_recover() == turn, wheel
    assert ControllerConfig().recover_wheel == 25.0
