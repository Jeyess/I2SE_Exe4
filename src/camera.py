"""Pinhole ground-plane camera model shared by the simulator and the vision module.

Car frame: ``forward`` (metres ahead of the camera) and ``left`` (metres to the
left).  The camera sits ``height_m`` above a flat ground plane and is tilted
nose-down by ``pitch_deg``.  Image: u to the right, v downwards.
"""

from __future__ import annotations

import math

import numpy as np

from src.config import CameraConfig


class CameraModel:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.w, self.h = int(cfg.width), int(cfg.height)
        self.fx = (self.w / 2.0) / math.tan(math.radians(cfg.hfov_deg) / 2.0)
        self.fy = self.fx
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        self.pitch = math.radians(cfg.pitch_deg)
        self.cam_h = float(cfg.height_m)
        self.k = float(cfg.fisheye)

    @property
    def horizon_v(self) -> float:
        """Image row of the horizon."""
        return self.cy - self.fy * math.tan(self.pitch)

    def project_ground(self, forward, left):
        """Ground point(s) in the car frame -> image pixel(s) (u, v)."""
        f = np.asarray(forward, dtype=np.float64)
        l = np.asarray(left, dtype=np.float64)
        s, c = math.sin(self.pitch), math.cos(self.pitch)
        x = -l
        y = -f * s + self.cam_h * c
        z = f * c + self.cam_h * s
        z = np.maximum(z, 1e-6)
        a, b = x / z, y / z
        if self.k:
            r = np.maximum(np.hypot(a, b), 1e-9)
            shrink = np.arctan(self.k * r) / (self.k * r)
            a, b = a * shrink, b * shrink
        return self.cx + self.fx * a, self.cy + self.fy * b

    def pixel_to_ground(self, u, v):
        """Image pixel(s) -> (forward, left, valid) where the viewing ray hits the ground."""
        a = (u - self.cx) / self.fx
        b = (v - self.cy) / self.fy
        if self.k:
            r = np.maximum(np.hypot(a, b), 1e-9)
            grow = np.tan(np.minimum(self.k * r, 1.5)) / (self.k * r)
            a, b = a * grow, b * grow
        s, c = math.sin(self.pitch), math.cos(self.pitch)
        down = b * c + s                      # downward component of the ray
        valid = down > 1e-4
        t = np.where(valid, self.cam_h / np.where(valid, down, 1.0), 0.0)
        return t * (c - b * s), -t * a, valid

    def pixel_ground_maps(self, max_dist: float):
        """``pixel_to_ground`` for every pixel, limited to ``max_dist``."""
        u, v = np.meshgrid(np.arange(self.w, dtype=np.float32) + 0.5,
                           np.arange(self.h, dtype=np.float32) + 0.5)
        forward, left, valid = self.pixel_to_ground(u, v)
        return forward.astype(np.float32), left.astype(np.float32), valid & (forward < max_dist)
