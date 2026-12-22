import importlib.util
import itertools
import math
import os

import numpy as np
import pytest

from src.config import CarConfig, ControllerConfig
from src.controller import PID, AutonomousController, CarProtocol, RealCarInterface
from src.vision import LaneEstimate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def est(cte=0.0, heading=0.0, curvature=0.0, valid=True, confidence=1.0, bend=0.0, bend_curvature=0.0):
    return LaneEstimate(valid=valid, confidence=confidence, cte=cte, heading=heading, curvature=curvature,
                        bend=bend, bend_curvature=bend_curvature)


def corner(distance, sign=1):
    """On the centre line, 90 degree corner `distance` metres ahead."""
    return est(bend=sign * math.pi / 2, bend_curvature=sign * 1.0 / distance)


def real_car(**kw):
    return AutonomousController(ControllerConfig(full_lock_curvature=CarConfig().full_lock_curvature, **kw))


def settle(ctl, e, n=60, dt=1 / 30):
    for _ in range(n):
        out = ctl.update(e, dt)
    return out


# ------------------------------------------------------------------ PID / control
def test_output_clamping_extremes():
    ctl = AutonomousController()
    for cte, hd, k in itertools.product([-5, -1, 0, 1, 5], [-3, 0, 3], [-100, 0, 100]):
        for dt in (1e-6, 1 / 30, 1.0):
            w, s = ctl.update(est(cte, hd, k), dt)
            assert 0.0 <= w <= 100.0
            assert 0.0 <= s <= 100.0


@pytest.mark.parametrize("cte,expect_right", [(0.5, True), (-0.5, False)])
def test_steering_polarity(cte, expect_right):
    w, _ = settle(AutonomousController(), est(cte=cte))
    assert (w > 50.0) == expect_right
    assert abs(w - 50.0) > 5.0


def test_straight_is_centered():
    w, s = settle(AutonomousController(), est())
    assert w == pytest.approx(50.0, abs=0.5)
    assert s == pytest.approx(ControllerConfig().max_speed, abs=0.5)


def test_speed_reduced_on_sharp_turns():
    _, s_straight = settle(AutonomousController(), est())
    _, s_gentle = settle(AutonomousController(), est(cte=0.2, bend=0.55, bend_curvature=0.5))
    _, s_sharp = settle(AutonomousController(), est(cte=0.8, bend=1.4, bend_curvature=3.5), n=10)   # entry
    assert s_straight > s_gentle > s_sharp
    assert s_sharp == pytest.approx(ControllerConfig().corner_speed)


@pytest.mark.parametrize("sign,wheel,byte", [(-1, 0.0, 0x30), (1, 100.0, 0xC0)])
def test_full_lock_is_reachable(sign, wheel, byte):
    """Both far off the line and at a corner; the old controller could not leave 20-80 %."""
    for e in (est(cte=sign * 1.0, heading=sign * 0.9), corner(0.25, sign)):
        w, _ = settle(real_car(), e)
        assert w == pytest.approx(wheel, abs=1.0)
        assert CarProtocol(CarConfig()).wheel_to_byte(w) == pytest.approx(byte, abs=1)


def test_turns_in_before_the_corner():
    far, _ = settle(real_car(), corner(0.80))
    near, _ = settle(real_car(), corner(0.27))
    assert far == pytest.approx(50.0, abs=1.0)            # too early: would cut the corner
    assert near > 90.0                                    # still on the centre line, but turning hard


def test_gentle_near_the_line_firm_away_from_it():
    small = settle(AutonomousController(), est(cte=0.1), n=5)[0] - 50.0
    large = settle(AutonomousController(), est(cte=0.8), n=5)[0] - 50.0
    assert 1.0 < small < 5.0
    assert large > 10 * small


@pytest.mark.parametrize("cap", [77.3, 86.4, 100.0])          # --max-throttle 0x95, 0x97, none
def test_brakes_before_the_corner_at_every_cap(cap):
    ctl = real_car(speed_cap=cap, max_speed=85.0)
    cfg = ctl.cfg
    _, straight = settle(ctl, est())
    assert straight == pytest.approx(min(cap, cfg.max_speed))
    w, slow = ctl.update(corner(0.80), 1 / 25)                # corner just came into view
    assert slow == pytest.approx(cfg.corner_speed)            # braking is immediate ...
    assert w == pytest.approx(50.0, abs=1.0)                  # ... and comes before the steering
    _, first = ctl.update(est(), 1 / 25)
    assert slow < first < straight                            # accelerates gently afterwards
    assert settle(ctl, est())[1] == pytest.approx(straight)


def test_default_top_speed_on_straights():
    _, s = settle(real_car(), est())
    assert CarProtocol(CarConfig()).speed_to_byte(s) == 0x95
    assert settle(real_car(speed_cap=45.0), est())[1] == pytest.approx(45.0)     # the cap still lowers it


def test_corner_speed_and_quick_exit():
    ctl = real_car()
    _, slow = settle(ctl, corner(0.30), n=8, dt=DT)
    assert CarProtocol(CarConfig()).speed_to_byte(slow) == 0x92
    out = [ctl.update(est(cte=-0.3, heading=-0.3), DT)[1] for _ in range(25)]    # line straight again
    assert out[0] < out[-1] == pytest.approx(ctl.cfg.max_speed)                  # full speed within 1 s


# -------------------------------------------------------- stall floor, blind corners
DT = 1 / 25


def lost(mat_share=0.7):
    e = est(valid=False)
    e.mat_share = mat_share
    return e


def held(sign):
    """What the detector reports for 7 frames after a loss: still valid, but stale."""
    e = est(cte=sign, heading=sign * 0.9, confidence=0.3)
    e.source, e.mat_share = "hold", 0.7
    return e


def in_turn(sign, **kw):
    ctl = real_car(**kw)
    assert abs(settle(ctl, est(cte=sign, heading=sign * 0.9), dt=DT)[0] - 50.0) > 40.0
    return ctl


def test_never_below_the_stall_floor_while_moving():
    ctl, floor = real_car(), ControllerConfig().min_rolling_speed
    assert CarProtocol(CarConfig()).speed_to_byte(floor) >= 0x8C
    for cte, bend, conf in itertools.product([-1, -0.5, 0, 0.5, 1], [-1.5, -0.5, 0, 0.5, 1.5], [0.2, 0.44, 1.0]):
        for _ in range(5):
            _, s = ctl.update(est(cte, bend / 2, bend=bend, bend_curvature=2 * bend, confidence=conf), DT)
            assert s >= floor
    # a badly tuned config cannot get below it either; only a stop can
    ctl = in_turn(1, corner_speed=20.0, low_confidence_speed=10.0, scrub_speed=0.0)
    assert ctl.speed == pytest.approx(floor)
    ctl.update(lost(mat_share=0.0), DT)
    assert ctl.speed == 0.0 and CarProtocol(CarConfig()).speed_to_byte(ctl.speed) == 0x80


@pytest.mark.parametrize("sign,lock", [(-1, 0.0), (1, 100.0)])
def test_blind_corner_keeps_turning_then_stops(sign, lock):
    ctl = in_turn(sign)
    c = ctl.cfg
    frames = [held(sign)] * 7 + [lost()] * 100
    out = [ctl.update(e, DT) for e in frames]
    n = int(c.blind_turn_s / DT) - 1
    assert c.blind_turn_s <= 4.0
    assert all(w == pytest.approx(lock) and s >= c.corner_speed for w, s in out[5:n])
    assert all(s == 0.0 for _, s in out[n + 3:])
    assert ctl.update(est(), DT)[1] > 0.0                          # dashes back: drives on


def test_throttle_boost_against_tyre_scrub():
    ctl = real_car()
    c, e = ctl.cfg, est(cte=1.0, heading=1.0)
    speeds = [ctl.update(e, DT)[1] for _ in range(50)]
    assert speeds[8] == pytest.approx(c.corner_speed)              # enters the corner slowly ...
    assert speeds[-1] == pytest.approx(c.scrub_speed)              # ... then pushes
    assert CarProtocol(CarConfig()).speed_to_byte(c.scrub_speed) == 0x96
    assert ctl.update(lost(), DT)[1] == pytest.approx(c.scrub_speed)       # also in a blind turn
    assert ctl.update(lost(mat_share=0.0), DT)[1] == 0.0                   # a stop always wins
    capped = real_car(speed_cap=60.0)
    assert settle(capped, e, dt=DT)[1] == pytest.approx(60.0)              # and so does --max-throttle


def test_partly_visible_corner_is_taken_as_a_full_one():
    """Live run 2026-12-21: a 90 degree corner 0.42 m ahead looked like 50 degrees; the car waited."""
    seen = est(cte=-0.3, bend=-0.9, bend_curvature=-math.tan(0.45) / 0.42)
    wheel = {}
    for name, kw in (("new", {}), ("old", dict(min_corner_rad=0.0, turn_in_lead_m=0.0))):
        ctl = real_car(**kw)
        settle(ctl, est(), n=30, dt=DT)
        wheel[name] = settle(ctl, seen, n=4, dt=DT)[0]
    assert wheel["new"] < 20.0 < 35.0 < wheel["old"]


def test_blind_corner_ends_when_the_dashes_return():
    ctl = in_turn(-1)
    for _ in range(25):
        ctl.update(lost(), DT)
    w, s = settle(ctl, est(cte=0.1), n=10, dt=DT)
    assert w > 50.0 and s > 0.0


def test_flickering_detections_do_not_extend_the_blind_turn():
    ctl = in_turn(-1)
    speeds = [ctl.update(est(cte=-1.0, heading=-0.9) if k % 10 == 9 else lost(), DT)[1] for k in range(120)]
    assert 0.0 in speeds


@pytest.mark.parametrize("sign", [-1, 1])
def test_dashes_leaving_sideways_count_as_a_turn(sign):
    ctl = real_car()
    e = est(cte=0.4 * sign)
    e.polyline = np.array([[320 + sign * 300, 355], [320 + sign * 260, 300]])
    ctl.update(e, DT)
    assert abs(ctl.wheel - 50.0) < 30.0
    w, s = settle(ctl, lost(), n=20, dt=DT)
    assert w == pytest.approx(50.0 + 50.0 * sign) and s > 0.0


def test_no_blind_turn_on_a_straight_or_long_after_a_corner():
    for ctl in (real_car(), in_turn(1)):
        settle(ctl, est(), n=25, dt=DT)
        w, s = settle(ctl, lost(), n=8, dt=DT)
        assert w == pytest.approx(50.0, abs=2.0) and s > 0.0
        assert settle(ctl, lost(), n=8, dt=DT)[1] == 0.0


def test_leaving_the_mat_stops_a_blind_turn_at_once():
    ctl = in_turn(-1)
    assert ctl.update(lost(), DT)[1] > 0.0
    assert ctl.update(lost(mat_share=0.05), DT)[1] == 0.0
    assert ctl.update(lost(), DT)[1] == 0.0                        # stays stopped until dashes are seen
    assert ctl.update(est(), DT)[1] > 0.0


def test_cap_below_corner_speed_is_respected():
    cfg = ControllerConfig(speed_cap=20.0)
    assert settle(AutonomousController(cfg), corner(0.4))[1] == pytest.approx(20.0)


def test_lost_lane_slows_then_stops():
    cfg = ControllerConfig()
    ctl = AutonomousController(cfg)
    settle(ctl, est(cte=0.3))
    w_hold, s = ctl.update(est(valid=False), 1 / 30)
    assert s <= cfg.low_confidence_speed
    _, s = settle(ctl, est(valid=False), n=int(cfg.lost_timeout_s * 30) + 2)
    assert s == 0.0


def test_low_confidence_caps_speed():
    _, s = settle(AutonomousController(), est(confidence=0.3))
    assert s <= ControllerConfig().low_confidence_speed


def test_pid_anti_windup():
    pid = PID(kp=1.0, ki=5.0, kd=0.0, out_limit=1.0, integral_limit=0.5)
    for _ in range(500):
        out = pid.update(1.0, 0.05)
    assert out == 1.0
    assert abs(pid.integral) <= 0.5
    # after the error flips the output must leave saturation quickly
    outs = [pid.update(-1.0, 0.05) for _ in range(3)]
    assert outs[-1] < 0


# ------------------------------------------------------------- RealCarInterface
def load_starter():
    path = os.path.join(ROOT, "starter", "beginner_car_control.py")
    spec = importlib.util.spec_from_file_location("starter_car", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_packet_matches_starter_protocol_exactly():
    starter = load_starter()
    proto = CarProtocol(CarConfig())
    for steering, throttle in [(0x80, 0x80), (0x40, 0x8A), (0xC0, 0x76), (0x7C, 0x9A), (0, 255)]:
        assert proto.build_packet(steering, throttle) == starter.build_packet(steering, throttle)
    assert CarConfig().ip == starter.CAR_IP
    assert CarConfig().control_port == starter.CONTROL_PORT
    assert CarConfig().rtsp_url == starter.RTSP_URL


def test_wheel_speed_byte_mapping():
    c = CarConfig(steer_trim=0.0)
    p = CarProtocol(c)
    assert [p.wheel_to_byte(w) for w in (0, 25, 50, 75, 100)] == [0x30, 0x58, 0x80, 0xA0, 0xC0]
    assert p.wheel_to_byte(50) == c.steering_center
    assert p.wheel_to_byte(0) == c.steering_min           # full left
    assert p.wheel_to_byte(100) == c.steering_max         # full right
    assert c.steering_min < p.wheel_to_byte(25) < c.steering_center < p.wheel_to_byte(75) < c.steering_max
    assert p.speed_to_byte(0) == c.throttle_stop
    assert p.speed_to_byte(100) == c.throttle_max
    assert c.throttle_stop < p.speed_to_byte(1) <= p.speed_to_byte(50) < c.throttle_max
    assert p.wheel_to_byte(-20) == c.steering_min and p.wheel_to_byte(150) == c.steering_max
    pkt = p.command_packet(50, 0)
    assert pkt[9] == 0x80 and pkt[10] == 0x80 and pkt[14] == (pkt[9] ^ pkt[10] ^ pkt[11])


def test_reverse_bytes_mirror_forward_and_stay_bounded():
    """Negative speed = backwards (three-point turns only): below 0x80, never below reverse_max."""
    c = CarConfig()
    p = CarProtocol(c)
    assert p.speed_to_byte(-ControllerConfig().reverse_speed) == 0x6E       # floor check: 2.3 cm/s at full lock
    assert p.speed_to_byte(-100) == c.reverse_max == 0x68
    assert p.speed_to_byte(-1000) == 0x68 and p.speed_to_byte(-0.5) == c.reverse_min_moving == 0x7A
    steps = [p.speed_to_byte(-s) for s in range(1, 101)]
    assert steps == sorted(steps, reverse=True) and min(steps) == 0x68 and max(steps) == 0x7A
    assert tuple(p.command_packet(100, -50)[9:11]) == (0xC0, 0x71)           # full right, backwards
    capped = CarProtocol(CarConfig(throttle_cap=0x8E))                       # --max-throttle 0x8E: both ways
    assert capped.speed_to_byte(-100) == 0x72 and capped.speed_to_byte(100) == 0x8E
    assert CarProtocol(CarConfig(throttle_invert=True)).speed_to_byte(-50) == 0x8F
    ctl = AutonomousController(ControllerConfig(speed_cap=30.0))
    ctl._limit_speed(-50.0, 0.04)
    assert ctl.speed == -30.0


def test_steering_trim_shifts_neutral_but_keeps_full_lock():
    p = CarProtocol(CarConfig())
    assert CarConfig().steer_trim == -5.0
    assert [p.wheel_to_byte(w) for w in (0, 50, 100)] == [0x30, 0x78, 0xC0]
    steps = [p.wheel_to_byte(w) for w in range(101)]
    assert steps == sorted(steps)
    assert tuple(p.command_packet(50, 60)[9:11]) == (0x78, p.speed_to_byte(60))
    assert tuple(p.command_packet(50, 0)[9:11]) == (0x80, 0x80)       # stop packet exactly as in the starter
    assert CarProtocol(CarConfig(steer_trim=6.0)).wheel_to_byte(50) == 0x88
    inverted = CarProtocol(CarConfig(steering_invert=True))
    assert [inverted.wheel_to_byte(w) for w in (0, 50, 100)] == [0xC0, 0x86, 0x30]


class FakeSocket:
    def __init__(self):
        self.sent = []

    def sendto(self, data, addr):
        self.sent.append((bytes(data), addr))

    def close(self):
        pass


class FakeCapture:
    def __init__(self, source):
        self.source = source
        self.released = False

    def set(self, *a):
        return True

    def isOpened(self):
        return True

    def get(self, prop):
        return 25.0

    def read(self):
        import time
        time.sleep(0.01)
        return True, np.zeros((360, 640, 3), np.uint8)

    def release(self):
        self.released = True


def test_real_car_interface_with_mocks():
    sock = FakeSocket()
    cfg = CarConfig()
    car = RealCarInterface(cfg, sock=sock, capture_factory=FakeCapture)
    car.connect()
    try:
        assert car.fps == 25.0
        ok, frame = car.read_frame(timeout=1.0)
        assert ok and frame.shape == (360, 640, 3)
        car.send(100.0, 100.0)
        data, addr = sock.sent[-1]
        assert addr == (cfg.ip, cfg.control_port)
        assert data[cfg.steering_byte_offset] == cfg.steering_max
        assert data[cfg.throttle_byte_offset] == cfg.throttle_max
        car.send(100.0, -50.0)                                               # three-point turn: backwards
        assert sock.sent[-1][0][cfg.throttle_byte_offset] == 0x71
        n_before = len(sock.sent)
        import time
        time.sleep(0.2)                                    # heartbeat keeps re-sending
        assert len(sock.sent) > n_before
        car.stop()
        stop_pkts = sock.sent[-cfg.stop_repeats:]
        for data, _ in stop_pkts:
            assert data[cfg.steering_byte_offset] == cfg.steering_center
            assert data[cfg.throttle_byte_offset] == cfg.throttle_stop
    finally:
        cap = car.cap
        car.disconnect()
    assert cap.released and car.cap is None


def test_real_car_interface_connection_error():
    class Closed(FakeCapture):
        def isOpened(self):
            return False

    car = RealCarInterface(CarConfig(), sock=FakeSocket(), capture_factory=Closed)
    with pytest.raises(ConnectionError):
        car.connect()
