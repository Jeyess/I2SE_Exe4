"""Visual overlay: yellow lane-centre line + green Wheel/Speed HUD.

``render_overlay`` never touches the input frame -- it draws on a copy so the
untouched original can be recorded alongside the overlay video.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from src.config import OverlayConfig
from src.vision import LaneEstimate


def _put_text(img, text, org, scale, color, thickness):
    # dark outline first so the green text stays legible on bright backgrounds
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_overlay(frame: np.ndarray, estimate: Optional[LaneEstimate], wheel: float, speed: float,
                   cfg: Optional[OverlayConfig] = None, extra_lines: Sequence[str] = (),
                   minimap: Optional[np.ndarray] = None, banner: str = "") -> np.ndarray:
    cfg = cfg or OverlayConfig()
    out = frame.copy()
    h, w = out.shape[:2]
    s = h / 360.0  # scale drawing with resolution (360p is the reference)

    if estimate is not None and len(estimate.polyline) >= 2:
        sx = w / float(estimate.image_size[0])
        sy = h / float(estimate.image_size[1])
        pts = (estimate.polyline.astype(np.float64) * [sx, sy]).round().astype(np.int32)
        live = estimate.valid and getattr(estimate, "source", "") != "hold"
        color = cfg.line_color_bgr if live else (0, 160, 160)   # dim yellow = held / stale
        cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, color,
                      max(1, int(cfg.line_thickness * s)), cv2.LINE_AA)

    fs = cfg.font_scale * s
    th = max(1, int(round(2 * s)))
    lh = int(32 * s)
    x0, y0 = int(14 * s), int(34 * s)
    _put_text(out, f"Wheel: {wheel:.0f}%", (x0, y0), fs, cfg.text_color_bgr, th)
    _put_text(out, f"Speed: {speed:.0f}%", (x0, y0 + lh), fs, cfg.text_color_bgr, th)
    for i, line in enumerate(extra_lines):
        _put_text(out, line, (x0, y0 + (i + 2) * lh), fs * 0.7, cfg.text_color_bgr, max(1, th - 1))

    if banner:                       # large, red, top right
        tw = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, th + 1)[0][0]
        _put_text(out, banner, (w - tw - x0, y0), fs * 1.2, (0, 0, 255), th + 1)

    # small steering gauge at the bottom centre: 0 % left ... 100 % right
    gw, gy = int(200 * s), h - int(18 * s)
    gx = w // 2 - gw // 2
    cv2.line(out, (gx, gy), (gx + gw, gy), (255, 255, 255), max(1, th - 1), cv2.LINE_AA)
    cv2.line(out, (w // 2, gy - int(6 * s)), (w // 2, gy + int(6 * s)), (255, 255, 255), 1, cv2.LINE_AA)
    px = gx + int(np.clip(wheel, 0, 100) / 100.0 * gw)
    cv2.circle(out, (px, gy), max(3, int(7 * s)), cfg.text_color_bgr, -1, cv2.LINE_AA)

    if minimap is not None:
        mh, mw = minimap.shape[:2]
        if mh + 8 < h and mw + 8 < w:
            out[8:8 + mh, w - 8 - mw:w - 8] = minimap
    return out
