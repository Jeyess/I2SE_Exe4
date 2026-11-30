"""Real-time lane-centre detector.

Pipeline (all steps are cheap OpenCV/numpy operations, ~2-4 ms per frame):

1. Resize the BGR frame to the processing resolution.
2. Warp the lower road area into a metric bird's-eye view (BEV) using the
   calibrated ground-plane camera model (this *is* the region of interest).
3. Segment the drivable road as "dark and unsaturated" pixels.  The darkness
   threshold is computed per frame with Otsu's method on the HSV V-channel,
   which makes it robust to global brightness changes.  Red/white curbs,
   white lines and coloured surroundings are therefore "not road".  A
   horizontal morphological close bridges the dashed white centre line.
4. Scan BEV rows from near to far, following the road run that contains the
   previous row's centre.  Each row yields a centre point from both road
   edges, or from one edge plus half the (known) lane width when the other
   edge is outside the camera view.
5. Fit lateral = a*f^2 + b*f + c (f = forward distance) to the centre points
   and derive the normalised cross-track error (CTE), heading error and
   curvature at a configurable look-ahead distance.

Blank, dropped or unreadable frames never raise: the last good estimate is
returned with ``valid=False`` and a decaying confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import cv2
import numpy as np

from src.camera import CameraModel
from src.config import CameraConfig, VisionConfig


@dataclass
class LaneEstimate:
    valid: bool = False                 # True when *this* frame produced a detection
    confidence: float = 0.0             # 0..1
    cte: float = 0.0                    # -1 (lane centre far left) .. +1 (far right)
    heading: float = 0.0                # rad, lane direction near the car (+ = pointing right)
    curvature: float = 0.0              # 1/m at look-ahead, + = curving right
    lateral_m: float = 0.0              # lateral offset of lane centre at look-ahead (m, + right)
    polyline: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    image_size: tuple = (640, 360)      # (w, h) the polyline coordinates refer to
    frames_since_valid: int = 0
    n_points: int = 0
    near_lateral_m: float = 0.0         # lane centre at the nearest analysed row
    fit_residual_m: float = 0.0         # RMS distance of centre points to the fitted curve


class LaneDetector:
    def __init__(self, vision_cfg: Optional[VisionConfig] = None,
                 camera_cfg: Optional[CameraConfig] = None):
        self.cfg = vision_cfg or VisionConfig()
        self.cam = CameraModel(camera_cfg or CameraConfig())
        c = self.cfg
        self.res = c.bev_resolution_m
        self.bev_w = int(round(2 * c.bev_lateral_max_m / self.res))
        self.bev_h = int(round((c.bev_forward_max_m - c.bev_forward_min_m) / self.res))
        self.lane_px = c.lane_width_m / self.res

        fwd = np.array([c.bev_forward_max_m, c.bev_forward_max_m, c.bev_forward_min_m, c.bev_forward_min_m])
        left = np.array([c.bev_lateral_max_m, -c.bev_lateral_max_m, -c.bev_lateral_max_m, c.bev_lateral_max_m])
        u, v = self.cam.project_ground(fwd, left)
        src = np.float32(np.stack([u, v], axis=1))
        dst = np.float32([[0, 0], [self.bev_w, 0], [self.bev_w, self.bev_h], [0, self.bev_h]])
        self.H = cv2.getPerspectiveTransform(src, dst)

        ones = np.full((self.cam.h, self.cam.w), 255, np.uint8)
        valid = cv2.warpPerspective(ones, self.H, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)
        self.valid_mask = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
        k = max(3, int(round(c.close_kernel_m / self.res)) | 1)
        self.close_kernel = np.ones((3, k), np.uint8)
        self.open_kernel = np.ones((3, 3), np.uint8)

        self.row_forward = c.bev_forward_max_m - (np.arange(self.bev_h) + 0.5) * self.res
        self.last = LaneEstimate(image_size=(self.cam.w, self.cam.h))
        self.last_mask: Optional[np.ndarray] = None   # BEV road mask (debug)

    # ------------------------------------------------------------------ helpers
    def _col_to_right(self, col: float) -> float:
        """BEV column -> lateral offset in metres (+ = right of the car)."""
        return (col + 0.5) * self.res - self.cfg.bev_lateral_max_m

    def _fallback(self) -> LaneEstimate:
        est = replace(self.last, valid=False,
                      confidence=self.last.confidence * 0.8,
                      frames_since_valid=self.last.frames_since_valid + 1)
        self.last = est
        return est

    def road_mask(self, bev_bgr: np.ndarray) -> Optional[np.ndarray]:
        bev_bgr = cv2.GaussianBlur(bev_bgr, (5, 5), 0)           # suppress sensor noise
        v = bev_bgr.max(axis=2)
        chroma = v.astype(np.int16) - bev_bgr.min(axis=2)
        # saturation with a dark floor: noise on dark asphalt must not look "colourful"
        s = (chroma.astype(np.float32) * 255.0 / np.maximum(v, 80).astype(np.float32))
        vv = v[self.valid_mask]
        if vv.size < 100 or float(vv.std()) < 2.0:   # blank / uniform frame
            return None
        t, _ = cv2.threshold(vv.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark, bright = vv[vv <= t], vv[vv > t]
        if dark.size and bright.size and float(bright.mean() - dark.mean()) >= self.cfg.min_otsu_contrast:
            thresh = t + self.cfg.otsu_offset
        else:
            thresh = 256.0                            # not bimodal: rely on saturation only
        road = ((v < thresh) & (s < self.cfg.max_saturation) & self.valid_mask).astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, self.open_kernel)
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, self.close_kernel)
        return (road > 0) & self.valid_mask

    # --------------------------------------------------------------------- main
    def detect(self, frame: Optional[np.ndarray]) -> LaneEstimate:
        try:
            return self._detect(frame)
        except Exception:  # never let one corrupt frame crash a live race
            return self._fallback()

    def _detect(self, frame: Optional[np.ndarray]) -> LaneEstimate:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            return self._fallback()
        if frame.shape[1] != self.cam.w or frame.shape[0] != self.cam.h:
            frame = cv2.resize(frame, (self.cam.w, self.cam.h), interpolation=cv2.INTER_AREA)

        bev = cv2.warpPerspective(frame, self.H, (self.bev_w, self.bev_h), flags=cv2.INTER_LINEAR)
        road = self.road_mask(bev)
        self.last_mask = road
        if road is None:
            return self._fallback()

        c = self.cfg
        lane_px = self.lane_px
        fwd_pts, lat_pts, wts = [], [], []
        expected = self.bev_w / 2.0
        if self.last.frames_since_valid < 5 and self.last.n_points:
            # start near the previous near-field centre for continuity
            expected = (self.last.near_lateral_m + c.bev_lateral_max_m) / self.res - 0.5

        for row in range(self.bev_h - 1, -1, -c.row_step):
            r = road[row]
            col = int(np.clip(expected, 0, self.bev_w - 1))
            if not r[col]:
                idx = np.flatnonzero(r)
                if idx.size == 0:
                    continue
                cand = idx[np.argmin(np.abs(idx - col))]
                if abs(cand - col) > lane_px * 0.6:
                    continue
                col = int(cand)
            vrow = self.valid_mask[row]
            nl = np.flatnonzero(~r[:col])
            le = int(nl[-1]) + 1 if nl.size else 0
            nr = np.flatnonzero(~r[col:])
            re = col + int(nr[0]) - 1 if nr.size else self.bev_w - 1
            l_clip = le == 0 or not vrow[le - 1]
            r_clip = re == self.bev_w - 1 or not vrow[re + 1]
            width = re - le + 1
            if width > c.max_width_ratio * lane_px:
                continue
            if not l_clip and not r_clip:
                if width < c.min_width_ratio * lane_px:
                    continue
                center, w = (le + re) / 2.0, 1.0
            elif l_clip and not r_clip:
                center, w = re + 0.5 - lane_px / 2.0, 0.5
            elif r_clip and not l_clip:
                center, w = le - 0.5 + lane_px / 2.0, 0.5
            else:
                continue
            if fwd_pts and abs(center - expected) > lane_px * 0.35:
                break  # discontinuity: probably a different part of the track
            fwd_pts.append(self.row_forward[row])
            lat_pts.append(self._col_to_right(center))
            wts.append(w)
            expected = center

        n = len(fwd_pts)
        if (n < c.min_valid_rows or fwd_pts[0] > c.max_start_forward_m
                or fwd_pts[-1] - fwd_pts[0] < c.min_forward_span_m):
            return self._fallback()   # nothing lane-like right in front of the car

        f = np.asarray(fwd_pts)
        lat = np.asarray(lat_pts)
        w = np.asarray(wts)
        deg = 2 if (f.max() - f.min()) > 0.15 and n >= 10 else 1
        coef = np.polyfit(f, lat, deg, w=w)
        if deg == 1:
            coef = np.array([0.0, coef[0], coef[1]])
        a, b, _ = coef
        resid = float(np.sqrt(np.average((np.polyval(coef, f) - lat) ** 2, weights=w)))
        if abs(lat[0]) > c.max_near_offset_m or resid > c.max_fit_residual_m:
            return self._fallback()   # irregular blob (e.g. plain floor), not a lane

        look = min(c.lookahead_m, float(f.max()) + 0.1)
        lat_l = float(np.polyval(coef, look))
        slope = 2 * a * look + b
        curvature = float(2 * a / (1 + slope ** 2) ** 1.5)
        f_head = max(float(f.min()), c.heading_at_m)
        heading = float(math.atan(2 * a * f_head + b))   # lane direction near the car
        cte = float(np.clip(lat_l / (c.lane_width_m / 2.0), -1.0, 1.0))

        expected_rows = self.bev_h / c.row_step
        confidence = float(min(1.0, n / (0.6 * expected_rows)) * (0.5 + 0.5 * w.mean()))

        if self.last.frames_since_valid == 0 and self.last.n_points:
            k = c.smoothing
            cte = k * cte + (1 - k) * self.last.cte
            heading = k * heading + (1 - k) * self.last.heading
            curvature = k * curvature + (1 - k) * self.last.curvature

        fs = np.linspace(max(f.min(), c.bev_forward_min_m), f.max(), 24)
        u, v = self.cam.project_ground(fs, -np.polyval(coef, fs))
        poly = np.stack([u, v], axis=1)
        poly = poly[np.isfinite(poly).all(axis=1)]
        est = LaneEstimate(valid=True, confidence=confidence, cte=cte, heading=heading,
                           curvature=curvature, lateral_m=lat_l,
                           polyline=np.round(poly).astype(np.int32),
                           image_size=(self.cam.w, self.cam.h), frames_since_valid=0, n_points=n,
                           near_lateral_m=float(lat[0]), fit_residual_m=resid)
        self.last = est
        return est
