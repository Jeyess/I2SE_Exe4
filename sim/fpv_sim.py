"""Lightweight pure-Python FPV simulator for a mini RC car on a tabletop mat.

* Rendering: every camera pixel's ground-plane intersection is precomputed
  once (``CameraModel.pixel_ground_maps``); each frame only rotates/translates
  those points by the car pose and samples the track texture with
  ``cv2.remap`` (~2-3 ms for 640x360 on a laptop CPU, no GPU needed).
* Physics: kinematic bicycle model (state = middle of the rear axle, camera ahead of it) with steering transport delay, a
  first-order steering servo and first-order throttle response.
* Race logic: lap counter (progress along the centre line), clean-lap
  bookkeeping, off-track violation detector and a 60 s countdown.

Run standalone for a quick manual drive:
    python sim/fpv_sim.py --track primary            # WASD / arrow keys
"""

from __future__ import annotations

import math
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.tracks import COLORS, Track, make_track  # noqa: E402
from src.camera import CameraModel  # noqa: E402
from src.config import Config  # noqa: E402


@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0          # rad, counter-clockwise from +X
    v: float = 0.0            # m/s
    steer: float = 0.0        # rad, + = left


@dataclass
class RaceStats:
    elapsed: float = 0.0
    laps: int = 0
    clean_laps: int = 0
    lap_times: List[float] = field(default_factory=list)
    lap_clean: List[bool] = field(default_factory=list)
    offtrack_events: int = 0
    offtrack: bool = False
    lateral_m: float = 0.0
    clearance_m: float = 1e9        # car body to the nearest border line, < 0 = a part is over it
    min_clearance_m: float = 1e9
    progress_m: float = 0.0
    abs_lateral_sum: float = 0.0
    samples: int = 0

    @property
    def mean_abs_lateral(self) -> float:
        return self.abs_lateral_sum / max(1, self.samples)

    @property
    def best_lap(self) -> Optional[float]:
        clean = [t for t, c in zip(self.lap_times, self.lap_clean) if c]
        return min(clean) if clean else None


class FPVSimulator:
    def __init__(self, track: Track, cfg: Optional[Config] = None, seed: int = 0):
        self.cfg = cfg or Config()
        self.sc = self.cfg.sim
        self.track = track
        self.cam = CameraModel(self.cfg.camera)
        fwd, left, valid = self.cam.pixel_ground_maps(self.sc.render_max_dist_m)
        self._fwd, self._left = fwd, left
        self._invalid = ~valid
        self._background = self._make_background()
        # distance haze, precomputed once
        haze = np.clip((fwd - 2.0) / (self.sc.render_max_dist_m - 2.0), 0.0, 1.0)
        haze[self._invalid] = 1.0
        self._haze = haze[..., None].astype(np.float32)
        self._needs_haze = bool((haze > 0).any())
        rng = np.random.default_rng(seed)
        if self.sc.noise_std > 0:
            self._noise = [rng.normal(0, self.sc.noise_std, (self.cam.h, self.cam.w, 3)).astype(np.int16)
                           for _ in range(6)]
        else:
            self._noise = []
        self._minimap_base = self._make_minimap_base()
        self._clearance = track.clearance_map()
        self._outline = self.cfg.vehicle.outline()
        self.brightness = 1.0
        self.reset()

    # ----------------------------------------------------------------- set-up
    def _make_background(self) -> np.ndarray:
        h, w = self.cam.h, self.cam.w
        hv = int(np.clip(self.cam.horizon_v, 0, h))
        bg = np.zeros((h, w, 3), np.uint8)
        top, bottom = np.array([215, 210, 205], np.float32), np.array([150, 150, 145], np.float32)
        for r in range(h):
            t = min(1.0, r / max(1, hv))
            bg[r] = (top * (1 - t) + bottom * t).astype(np.uint8)
        # a few simple "furniture" blocks on the far wall for visual parallax cues
        rng = np.random.default_rng(1)
        for _ in range(8):
            x0 = int(rng.integers(0, w - 60))
            ww = int(rng.integers(30, 120))
            hh = int(rng.integers(20, max(21, hv // 2)))
            col = tuple(int(c) for c in rng.integers(60, 160, 3))
            cv2.rectangle(bg, (x0, max(0, hv - hh)), (x0 + ww, hv), col, -1)
        return bg

    def _make_minimap_base(self, width: int = 220) -> np.ndarray:
        tex = self.track.texture
        scale = width / tex.shape[1]
        self._mm_scale = scale
        return cv2.resize(tex, (width, int(tex.shape[0] * scale)), interpolation=cv2.INTER_AREA)

    def reset(self, s0: float = 0.0, lateral: float = 0.0, yaw_offset_deg: float = 0.0) -> None:
        x, y, yaw = self.track.pose_at(s0, lateral)
        self.state = CarState(x=x, y=y, yaw=yaw + math.radians(yaw_offset_deg))
        self.stats = RaceStats()
        self.time = 0.0
        self.wheel, self.speed = 50.0, 0.0
        self._cmd_queue: deque = deque()
        self._applied_wheel = 50.0
        self._idx = int(round(s0 / self.track.ds)) % len(self.track.center)
        self._lap_start = 0.0
        self._lap_offtrack = 0
        self._frame_no = 0
        self._update_track_relation(first=True)

    # ---------------------------------------------------------------- control
    def set_command(self, wheel: float, speed: float) -> None:
        self.wheel = float(np.clip(wheel, 0.0, 100.0))
        self.speed = float(np.clip(speed, -100.0, 100.0))           # negative: backwards
        self._cmd_queue.append((self.time, self.wheel))

    def step(self, dt: float) -> None:
        sc = self.sc
        # steering transport delay
        while self._cmd_queue and self._cmd_queue[0][0] <= self.time - sc.steer_latency_s:
            self._applied_wheel = self._cmd_queue.popleft()[1]
        max_steer = math.radians(sc.max_steer_deg)
        target_steer = -(self._applied_wheel + sc.steer_trim - 50.0) / 50.0 * max_steer   # wheel > 50 -> right
        if target_steer > 0.0:
            target_steer *= sc.left_lock_share
        target_v = self.speed / 100.0 * sc.max_speed_mps
        st = self.state
        n_sub = 2
        h = dt / n_sub
        for _ in range(n_sub):
            st.steer += (target_steer - st.steer) * min(1.0, h / max(sc.steer_time_const_s, 1e-6))
            st.v += (target_v - st.v) * min(1.0, h / max(sc.accel_time_const_s, 1e-6))
            st.x += st.v * math.cos(st.yaw) * h
            st.y += st.v * math.sin(st.yaw) * h
            st.yaw += st.v / sc.wheelbase_m * math.tan(st.steer) * h
        self.time += dt
        self.stats.elapsed = self.time
        self._update_track_relation()

    def _update_track_relation(self, first: bool = False) -> None:
        tr = self.track
        n = len(tr.center)
        p = np.array([self.state.x, self.state.y])
        if first:
            cand = np.arange(n)
        else:
            cand = (self._idx + np.arange(-120, 121)) % n
        d = np.linalg.norm(tr.center[cand] - p, axis=1)
        new_idx = int(cand[int(np.argmin(d))])
        lateral = float(np.dot(p - tr.center[new_idx], tr.normal[new_idx]))
        st = self.stats
        st.clearance_m = self._body_clearance()
        st.min_clearance_m = min(st.min_clearance_m, st.clearance_m)
        if not first:
            di = (new_idx - self._idx + n // 2) % n - n // 2
            st.progress_m += di * tr.ds
        self._idx = new_idx
        st.lateral_m = lateral
        st.abs_lateral_sum += abs(lateral)
        st.samples += 1
        off = abs(lateral) > tr.lane_width / 2.0 + self.sc.offtrack_margin_m
        if off and not st.offtrack:
            st.offtrack_events += 1
            self._lap_offtrack += 1
        st.offtrack = off
        completed = int(st.progress_m // tr.length) if st.progress_m > 0 else 0
        while completed > st.laps:
            st.laps += 1
            st.lap_times.append(self.time - self._lap_start)
            clean = self._lap_offtrack == 0
            st.lap_clean.append(clean)
            st.clean_laps += int(clean)
            self._lap_start = self.time
            self._lap_offtrack = 1 if st.offtrack else 0

    def _body_clearance(self) -> float:
        st, tr = self.state, self.track
        c, s = math.cos(st.yaw), math.sin(st.yaw)
        fwd, right = self._outline.T
        px = tr.world_to_px(np.stack([st.x + fwd * c + right * s, st.y + fwd * s - right * c], 1)).astype(int)
        h, w = self._clearance.shape
        return float(self._clearance[np.clip(px[:, 1], 0, h - 1), np.clip(px[:, 0], 0, w - 1)].min())

    # -------------------------------------------------------------- rendering
    def render(self) -> np.ndarray:
        st, tr = self.state, self.track
        c, s = math.cos(st.yaw), math.sin(st.yaw)
        fwd = self._fwd + self.cfg.vehicle.axle_to_camera_m
        X = st.x + fwd * c - self._left * s
        Y = st.y + fwd * s + self._left * c
        mapx = X * tr.ppm
        mapy = (tr.size[1] - Y) * tr.ppm
        img = cv2.remap(tr.texture, mapx, mapy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=COLORS["floor"])
        if self._needs_haze:
            img = (img * (1.0 - self._haze) + self._background * self._haze).astype(np.uint8)
        if self.brightness != 1.0:
            img = cv2.convertScaleAbs(img, alpha=self.brightness, beta=0)
        if self.cfg.sim.lens_shading:                         # the real lens darkens the sides
            if getattr(self, "_shade", None) is None or self._shade.shape[1] != img.shape[1]:
                x, gain = zip(*self.cfg.vision.dark.lens_shade)
                w = img.shape[1]
                self._shade = np.interp((np.arange(w) + 0.5) / w, x, gain).astype(np.float32)[None, :, None]
            img = (img * self._shade).astype(np.uint8)
        if self._noise:
            n = self._noise[self._frame_no % len(self._noise)]
            img = np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
        self._frame_no += 1
        return img

    def minimap(self) -> np.ndarray:
        mm = self._minimap_base.copy()
        tr, st = self.track, self.state
        k = self._mm_scale * tr.ppm
        px = (int(st.x * k), int((tr.size[1] - st.y) * k))
        tip = (int(px[0] + 12 * math.cos(st.yaw)), int(px[1] - 12 * math.sin(st.yaw)))
        color = (0, 0, 255) if self.stats.offtrack else (0, 255, 255)
        cv2.line(mm, px, tip, color, 2, cv2.LINE_AA)
        cv2.circle(mm, px, 5, color, -1, cv2.LINE_AA)
        cv2.rectangle(mm, (0, 0), (mm.shape[1] - 1, mm.shape[0] - 1), (255, 255, 255), 1)
        return mm


def run_manual(track_name: str = "primary") -> None:
    """Minimal manual-driving sanity check (pygame window)."""
    import pygame

    cfg = Config()
    sim = FPVSimulator(make_track(track_name, cfg.vision.lane_width_m, cfg.sim.mat_px_per_m), cfg)
    pygame.init()
    screen = pygame.display.set_mode((cfg.camera.width, cfg.camera.height))
    pygame.display.set_caption(f"FPV sim (manual) - {track_name}")
    clock = pygame.time.Clock()
    wheel, speed = 50.0, 0.0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        wheel = 50.0 + 50.0 * (int(right) - int(left))
        speed = 50.0 if (keys[pygame.K_w] or keys[pygame.K_UP]) else 0.0
        sim.set_command(wheel, speed)
        sim.step(1.0 / cfg.sim.fps)
        frame = sim.render()
        mm = sim.minimap()
        frame[8:8 + mm.shape[0], -8 - mm.shape[1]:-8] = mm
        surf = pygame.image.frombuffer(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes(),
                                       (frame.shape[1], frame.shape[0]), "RGB")
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(cfg.sim.fps)
    pygame.quit()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Manual FPV simulator sanity check")
    ap.add_argument("--track", default="primary")
    run_manual(ap.parse_args().track)
