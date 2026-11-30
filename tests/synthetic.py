"""Synthetic FPV frames of a road seen by the configured camera (no simulator needed)."""

from __future__ import annotations

import cv2
import numpy as np

from src.vision import LaneDetector

GRASS, ASPHALT, WHITE, RED = (52, 112, 48), (60, 60, 64), (235, 235, 235), (45, 45, 200)


def road_frame(det: LaneDetector, offset_m: float = 0.0, curve: float = 0.0,
               brightness: float = 1.0, noise: float = 3.0, seed: int = 0) -> np.ndarray:
    """Camera image of a road whose centre is at lateral = offset + curve * f^2 (+ = right)."""
    res = det.res
    bev = np.empty((det.bev_h, det.bev_w, 3), np.uint8)
    bev[:] = GRASS
    half_px = det.lane_px / 2.0
    curb_px = 0.03 / res
    for row in range(det.bev_h):
        f = det.row_forward[row]
        lat = offset_m + curve * f * f
        c = (lat + det.cfg.bev_lateral_max_m) / res - 0.5
        l, r = int(round(c - half_px)), int(round(c + half_px))
        stripe = (int(f / 0.05) % 2) == 0
        bev[row, max(0, int(l - curb_px)):max(0, l)] = RED if stripe else WHITE
        bev[row, max(0, r):max(0, int(r + curb_px))] = RED if stripe else WHITE
        bev[row, max(0, l):max(0, r)] = ASPHALT
        if int(f / 0.06) % 2 == 0:  # dashed centre line
            bev[row, max(0, int(c - 1)):max(0, int(c + 2))] = WHITE
    img = cv2.warpPerspective(bev, det.H, (det.cam.w, det.cam.h),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(180, 180, 180))
    hv = int(max(0, det.cam.horizon_v))
    img[:hv] = (200, 200, 200)
    img = cv2.convertScaleAbs(img, alpha=brightness, beta=0)
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img.astype(np.int16) + rng.normal(0, noise, img.shape).astype(np.int16), 0, 255)
    return img.astype(np.uint8)
