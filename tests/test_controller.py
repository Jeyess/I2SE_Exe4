import importlib.util
import itertools
import os

import numpy as np
import pytest

from src.config import CarConfig, ControllerConfig
from src.controller import PID, AutonomousController, CarProtocol, RealCarInterface
from src.vision import LaneEstimate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def est(cte=0.0, heading=0.0, curvature=0.0, valid=True, confidence=1.0):
    return LaneEstimate(valid=valid, confidence=confidence, cte=cte, heading=heading, curvature=curvature)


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
    _, s_gentle = settle(AutonomousController(), est(cte=0.2, curvature=0.5))
    _, s_sharp = settle(AutonomousController(), est(cte=0.8, curvature=3.5))
    assert s_straight > s_gentle > s_sharp
    assert s_sharp >= ControllerConfig().min_speed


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
    c = CarConfig()
    p = CarProtocol(c)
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
