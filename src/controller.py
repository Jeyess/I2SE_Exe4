"""Autonomous control: PID steering + dynamic speed, and car interfaces.

``AutonomousController.update(estimate, dt)`` turns a ``LaneEstimate`` into
``(wheel, speed)`` using the project-wide convention:

    wheel: 0..100 (50 straight, <50 left, >50 right)
    speed: 0..100 (forward only)

The same controller drives the simulator (``SimCarInterface``) and the real
"Tech FPV Car" (``RealCarInterface``), which uses the exact RTSP + UDP
protocol of ``starter/beginner_car_control.py``.
"""

from __future__ import annotations

import socket
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from src.config import CarConfig, Config, ControllerConfig
from src.vision import LaneEstimate

STOP_WHEEL, STOP_SPEED = 50.0, 0.0


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# =============================================================================
# PID steering + dynamic speed
# =============================================================================
class PID:
    """Textbook PID with output clamping and conditional-integration anti-windup."""

    def __init__(self, kp: float, ki: float, kd: float, out_limit: float = 1.0,
                 integral_limit: float = 1.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit = out_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error: Optional[float] = None

    def update(self, error: float, dt: float, feedforward: float = 0.0) -> float:
        dt = max(dt, 1e-3)
        deriv = 0.0 if self.prev_error is None else (error - self.prev_error) / dt
        self.prev_error = error
        unsat = self.kp * error + self.ki * self.integral + self.kd * deriv + feedforward
        out = clamp(unsat, -self.out_limit, self.out_limit)
        # anti-windup: only integrate when not pushing further into saturation
        if out == unsat or (unsat > 0) != (error > 0):
            self.integral = clamp(self.integral + error * dt, -self.integral_limit, self.integral_limit)
        return out


class AutonomousController:
    def __init__(self, cfg: Optional[ControllerConfig] = None):
        self.cfg = cfg or ControllerConfig()
        c = self.cfg
        self.pid = PID(c.kp, c.ki, c.kd, out_limit=1.0, integral_limit=c.integral_limit)
        self.wheel, self.speed = STOP_WHEEL, STOP_SPEED
        self.lost_time = 0.0

    def reset(self) -> None:
        self.pid.reset()
        self.wheel, self.speed = STOP_WHEEL, STOP_SPEED
        self.lost_time = 0.0

    def steering(self, est: LaneEstimate, dt: float) -> float:
        """Normalised steering command in [-1, 1] (+ = right)."""
        c = self.cfg
        error = est.cte + c.heading_gain * est.heading
        return self.pid.update(error, dt, feedforward=c.curvature_ff * est.curvature)

    def target_speed(self, steer: float, curvature: float) -> float:
        c = self.cfg
        f_steer = 1.0 - c.steer_slowdown * min(1.0, abs(steer))
        f_curv = 1.0 - c.curvature_slowdown * min(1.0, abs(curvature) / max(c.curvature_ref, 1e-6))
        return clamp(c.min_speed + (c.max_speed - c.min_speed) * f_steer * f_curv, 0.0, 100.0)

    def update(self, est: LaneEstimate, dt: float) -> Tuple[float, float]:
        c = self.cfg
        if est.valid:
            self.lost_time = 0.0
            u = self.steering(est, dt)
            target_wheel = 50.0 + 50.0 * u
            speed = self.target_speed(u, est.curvature)
            if est.confidence < 0.5:
                speed = min(speed, c.low_confidence_speed)
        else:
            # hold the last steering briefly at low speed, then stop safely
            self.lost_time += dt
            target_wheel = self.wheel
            speed = c.low_confidence_speed if self.lost_time < c.lost_timeout_s else 0.0
        max_dw = c.max_wheel_rate * max(dt, 1e-3)
        self.wheel = clamp(clamp(target_wheel, self.wheel - max_dw, self.wheel + max_dw), 0.0, 100.0)
        self.speed = clamp(speed, 0.0, 100.0)
        return self.wheel, self.speed


# =============================================================================
# Car interfaces
# =============================================================================
class BaseCarInterface(ABC):
    """Common interface for anything that yields FPV frames and accepts commands."""

    fps: float = 30.0

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]: ...

    @abstractmethod
    def send(self, wheel: float, speed: float) -> None: ...

    def stop(self) -> None:
        """Immediate safe stop: speed 0, wheels centred."""
        self.send(STOP_WHEEL, STOP_SPEED)

    @abstractmethod
    def disconnect(self) -> None: ...

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        try:
            self.stop()
        finally:
            self.disconnect()
        return False


class SimCarInterface(BaseCarInterface):
    """Drives ``sim.fpv_sim.FPVSimulator`` with a fixed time step (deterministic)."""

    def __init__(self, track: str = "primary", cfg: Optional[Config] = None, seed: int = 0,
                 track_image: Optional[str] = None):
        from sim.fpv_sim import FPVSimulator  # local import keeps src/ importable without sim/
        from sim.tracks import make_track

        self.cfg = cfg or Config()
        self.fps = float(self.cfg.sim.fps)
        tr = make_track(track, self.cfg.vision.lane_width_m, self.cfg.sim.mat_px_per_m,
                        image_path=track_image)
        self.sim = FPVSimulator(tr, self.cfg, seed=seed)
        self._started = False

    def connect(self) -> None:
        self.sim.reset()
        self._started = False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._started:
            self.sim.step(1.0 / self.fps)
        self._started = True
        return True, self.sim.render()

    def send(self, wheel: float, speed: float) -> None:
        self.sim.set_command(wheel, speed)

    def disconnect(self) -> None:
        self.sim.set_command(STOP_WHEEL, STOP_SPEED)


class CarProtocol:
    """Exact UDP packet format of the starter "Tech FPV Car" (see starter/beginner_car_control.py)."""

    def __init__(self, cfg: CarConfig):
        self.cfg = cfg
        self.base = bytearray.fromhex(cfg.base_packet_hex)

    def build_packet(self, steering: int, throttle: int) -> bytearray:
        c = self.cfg
        packet = self.base[:]
        packet[c.steering_byte_offset] = int(clamp(steering, 0, 255))
        packet[c.throttle_byte_offset] = int(clamp(throttle, 0, 255))
        checksum = 0
        for off in c.checksum_input_offsets:
            checksum ^= packet[off]
        packet[c.checksum_byte_offset] = checksum
        return packet

    def wheel_to_byte(self, wheel: float) -> int:
        c = self.cfg
        u = (clamp(wheel, 0.0, 100.0) - 50.0) / 50.0          # -1 left .. +1 right
        if c.steering_invert:
            u = -u
        span = (c.steering_max - c.steering_center) if u >= 0 else (c.steering_center - c.steering_min)
        return int(round(c.steering_center + u * span))

    def speed_to_byte(self, speed: float) -> int:
        c = self.cfg
        s = clamp(speed, 0.0, 100.0) / 100.0
        if s <= 0.0:
            return c.throttle_stop
        delta_min = c.throttle_min_moving - c.throttle_stop
        delta_max = c.throttle_max - c.throttle_stop
        delta = delta_min + s * (delta_max - delta_min)
        if c.throttle_invert:
            delta = -delta
        return int(round(c.throttle_stop + delta))

    def command_packet(self, wheel: float, speed: float) -> bytearray:
        return self.build_packet(self.wheel_to_byte(wheel), self.speed_to_byte(speed))


class RealCarInterface(BaseCarInterface):
    """Physical WiFi FPV car: RTSP video in, UDP drive packets out.

    A background heartbeat thread re-sends the latest command at
    ``heartbeat_hz`` (20 Hz, as in the starter) so the car never times out
    while the vision loop is busy.  A second thread keeps only the newest
    camera frame, so we never act on stale video.
    """

    def __init__(self, cfg: Optional[CarConfig] = None,
                 video_source: Optional[Union[str, int]] = None,
                 sock: Optional[socket.socket] = None,
                 capture_factory=cv2.VideoCapture):
        self.cfg = cfg or CarConfig()
        self.protocol = CarProtocol(self.cfg)
        self.video_source = self.cfg.rtsp_url if video_source is None else video_source
        self._sock = sock
        self._own_sock = sock is None
        self._capture_factory = capture_factory
        self.cap = None
        self._lock = threading.Lock()
        self._wheel, self._speed = STOP_WHEEL, STOP_SPEED
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._read_id = 0
        self._running = False
        self._threads: list = []
        self.fps = self.cfg.fallback_fps
        self.last_frame_time = 0.0

    # -- network ----------------------------------------------------------
    def _send_raw(self, wheel: float, speed: float) -> None:
        if self._sock is None:
            return
        try:
            self._sock.sendto(self.protocol.command_packet(wheel, speed),
                              (self.cfg.ip, self.cfg.control_port))
        except OSError:
            pass  # UDP is fire-and-forget; the heartbeat will retry

    def connect(self) -> None:
        if self._sock is None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cap = self._capture_factory(self.video_source)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not self.cap.isOpened():
            self.disconnect()
            raise ConnectionError(
                f"Could not open the video stream {self.video_source!r}. Is this computer on the "
                f"car's WiFi? Try the URL in VLC (Media > Open Network Stream).")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 1.0 < fps < 121.0 else self.cfg.fallback_fps
        self._running = True
        self._threads = [threading.Thread(target=self._heartbeat_loop, daemon=True),
                         threading.Thread(target=self._capture_loop, daemon=True)]
        for t in self._threads:
            t.start()

    def _heartbeat_loop(self) -> None:
        period = 1.0 / max(self.cfg.heartbeat_hz, 1.0)
        while self._running:
            with self._lock:
                w, s = self._wheel, self._speed
            self._send_raw(w, s)
            time.sleep(period)

    def _capture_loop(self) -> None:
        while self._running and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self.last_frame_time = time.monotonic()

    def read_frame(self, timeout: float = 0.5) -> Tuple[bool, Optional[np.ndarray]]:
        """Newest frame not returned before; (False, None) if none arrives within ``timeout``."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame_id != self._read_id and self._frame is not None:
                    self._read_id = self._frame_id
                    return True, self._frame
            time.sleep(0.002)
        return False, None

    def send(self, wheel: float, speed: float) -> None:
        with self._lock:
            self._wheel = clamp(wheel, 0.0, 100.0)
            self._speed = clamp(speed, 0.0, 100.0)
        self._send_raw(self._wheel, self._speed)

    def stop(self) -> None:
        """Send stop + centre repeatedly (UDP may drop packets), like the starter."""
        with self._lock:
            self._wheel, self._speed = STOP_WHEEL, STOP_SPEED
        for _ in range(self.cfg.stop_repeats):
            self._send_raw(STOP_WHEEL, STOP_SPEED)
            time.sleep(0.05)

    def disconnect(self) -> None:
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads = []
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self._sock is not None and self._own_sock:
            self._sock.close()
        self._sock = None if self._own_sock else self._sock
