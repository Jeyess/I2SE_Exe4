"""Real-time lane-centre detector (dashed centre-line tracker).

Pipeline (cheap OpenCV/numpy steps, ~1-3 ms per 640x360 frame):

1. Resize to the processing resolution.  Only the lower part of the image
   (``roi_top_frac``) is used: the horizon, walls and distant lanes are never
   looked at.
2. Warp that ROI into a metric bird's-eye view (BEV) with the ground-plane
   camera model, so dash sizes and gaps are in centimetres.
3. Road mask: dark + unsaturated pixels (adaptive Otsu threshold on V).  It is
   closed horizontally (fills the dashes) and slightly dilated -> "road zone".
4. White mask: bright, unsaturated pixels *inside the road zone* only, so
   white walls / floor / light verges outside the asphalt are ignored.
5. Dash filter (connected components): blobs are first merged horizontally so
   checkered start/finish squares fuse into one wide blob, then rejected if
   too wide (checkered line / crosswalk), too long (continuous edge / curb
   line), too small (noise) or too large.
6. Dash-chain tracker: start at the dash closest to the car near last frame's
   anchor, then step forward dash by dash inside a narrow lateral window
   predicted from the chain so far.  Parallel lanes and side borders can
   therefore never hijack the far end of the line.
7. Ridge-regularised fit lateral = a*f^2 + b*f + c (f = forward metres): the
   quadratic term is damped (more so with few dashes) and clamped, so 2-3
   dashes give an almost straight line instead of a C/U-shaped hook.
8. Temporal smoothing: the fit is blended with the previous one (EMA) and the
   look-ahead offset may move at most ``max_jump_m`` per frame.

If no dash chain is found, the previous road-edge method (centre between the
two asphalt borders) is used as a fallback.  Blank, dropped or unreadable
frames never raise: the last good estimate is returned with ``valid=False``
and a decaying confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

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
    near_lateral_m: float = 0.0         # lane centre at the nearest detected point
    fit_residual_m: float = 0.0         # RMS distance of centre points to the fitted curve
    source: str = "none"                # "dashes" | "edges" | "none"
    n_dashes: int = 0


@dataclass
class _Dash:
    f: np.ndarray        # forward distance of each row of the dash (m), far -> near
    lat: np.ndarray      # lateral centre of the dash in that row (m, + right)

    @property
    def near(self) -> float:
        return float(self.f.min())

    @property
    def far(self) -> float:
        return float(self.f.max())

    def lat_at_near(self) -> float:
        return float(self.lat[np.argmin(self.f)])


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

        # valid = inside the camera image AND inside the image ROI (lower part of the frame)
        roi = np.zeros((self.cam.h, self.cam.w), np.uint8)
        roi[int(round(c.roi_top_frac * self.cam.h)):] = 255
        valid = cv2.warpPerspective(roi, self.H, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)
        self.valid_mask = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0

        k = max(3, int(round(c.close_kernel_m / self.res)) | 1)
        self.close_kernel = np.ones((3, k), np.uint8)
        self.open_kernel = np.ones((3, 3), np.uint8)
        kz = int(round(c.road_zone_dilate_m / self.res)) * 2 + 1
        self.zone_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kz, kz)) if kz > 1 else None
        km = max(1, int(round(c.dash_merge_m / self.res))) | 1
        self.merge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (km, km))

        self.row_forward = c.bev_forward_max_m - (np.arange(self.bev_h) + 0.5) * self.res
        self.last = LaneEstimate(image_size=(self.cam.w, self.cam.h))
        self._prev_coef: Optional[np.ndarray] = None
        # debug views (BEV): road mask, white mask, accepted dashes, chosen chain
        self.last_mask: Optional[np.ndarray] = None
        self.last_white: Optional[np.ndarray] = None
        self.last_dashes: List[_Dash] = []
        self.last_chain: List[_Dash] = []

    # ------------------------------------------------------------------ helpers
    def _col_to_right(self, col):
        """BEV column(s) -> lateral offset in metres (+ = right of the car)."""
        return (np.asarray(col, dtype=np.float64) + 0.5) * self.res - self.cfg.bev_lateral_max_m

    def _fallback(self) -> LaneEstimate:
        est = replace(self.last, valid=False,
                      confidence=self.last.confidence * 0.8,
                      frames_since_valid=self.last.frames_since_valid + 1)
        self.last = est
        return est

    def _segment(self, bev_bgr: np.ndarray):
        """Return (road mask, white-dash pixel mask) or None for blank frames."""
        c = self.cfg
        bev_bgr = cv2.GaussianBlur(bev_bgr, (3, 3), 0)           # suppress sensor noise
        v = bev_bgr.max(axis=2)
        chroma = v.astype(np.int16) - bev_bgr.min(axis=2)
        # saturation with a dark floor: noise on dark asphalt must not look "colourful"
        s = chroma.astype(np.float32) * 255.0 / np.maximum(v, 80).astype(np.float32)
        vv = v[self.valid_mask]
        if vv.size < 100 or float(vv.std()) < 2.0:              # blank / uniform frame
            return None
        t, _ = cv2.threshold(vv.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark, bright = vv[vv <= t], vv[vv > t]
        if dark.size and bright.size and float(bright.mean() - dark.mean()) >= c.min_otsu_contrast:
            thresh = t + c.otsu_offset
        else:
            thresh = 256.0                                       # not bimodal: saturation only
        road = ((v < thresh) & (s < c.max_saturation) & self.valid_mask).astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, self.open_kernel)
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, self.close_kernel)
        zone = (cv2.dilate(road, self.zone_kernel) if self.zone_kernel is not None else road) > 0
        road = (road > 0) & self.valid_mask

        asphalt = v[road & (v < thresh)]
        if asphalt.size < 50:
            return road, np.zeros_like(road)
        med = float(np.median(asphalt[::3]))
        white_thr = med + max(c.white_min_delta, c.white_rel_delta * (255.0 - med))
        white = (v >= white_thr) & (s <= c.white_max_saturation) & zone & self.valid_mask
        return road, white

    def _find_dashes(self, white: np.ndarray) -> List[_Dash]:
        c = self.cfg
        if not white.any():
            return []
        merged = cv2.dilate(white.astype(np.uint8), self.merge_kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        if n <= 1:
            return []
        ys, xs = np.nonzero(white)
        labs = labels[ys, xs]
        counts = np.bincount(labs, minlength=n)
        r2 = self.res * self.res
        km = self.merge_kernel.shape[1]
        good = np.zeros(n, bool)
        for i in range(1, n):
            w_m = max(1, stats[i, cv2.CC_STAT_WIDTH] - km + 1) * self.res
            h_m = max(1, stats[i, cv2.CC_STAT_HEIGHT] - km + 1) * self.res
            area = counts[i] * r2
            good[i] = (c.dash_min_area_m2 <= area <= c.dash_max_area_m2
                       and w_m <= c.dash_max_width_m and h_m <= c.dash_max_length_m)
        if not good.any():
            return []
        keep = good[labs]
        ys, xs, labs = ys[keep], xs[keep], labs[keep]
        order = np.argsort(labs, kind="stable")
        ys, xs, labs = ys[order], xs[order], labs[order]
        splits = np.flatnonzero(np.diff(labs)) + 1
        dashes = []
        for yy, xx in zip(np.split(ys, splits), np.split(xs, splits)):
            rows, inv = np.unique(yy, return_inverse=True)
            mean_x = np.bincount(inv, weights=xx) / np.bincount(inv)
            dashes.append(_Dash(f=self.row_forward[rows], lat=self._col_to_right(mean_x)))
        return dashes

    def _chain(self, dashes: List[_Dash], anchor: float) -> List[_Dash]:
        """Bottom-up: start near the car / last anchor, keep the longest dash chain."""
        c = self.cfg
        starts = [d for d in dashes if d.near <= c.chain_start_max_forward_m
                  and abs(d.lat_at_near() - anchor) <= c.chain_start_window_m]
        starts.sort(key=lambda d: abs(d.lat_at_near() - anchor) + 0.5 * d.near)
        best: List[_Dash] = []
        for first in starts[:4]:
            chain = self._follow(first, dashes)
            if len(chain) > len(best):
                best = chain
        return best

    def _follow(self, first: _Dash, dashes: List[_Dash]) -> List[_Dash]:
        """Step forward dash by dash inside a window predicted from the chain so far."""
        c = self.cfg
        chain = [first]
        remaining = [d for d in dashes if d is not first and d.near > first.near - 0.02]
        while remaining:
            f_end = chain[-1].far
            pts_f = np.concatenate([d.f for d in chain[-2:]])
            pts_l = np.concatenate([d.lat for d in chain[-2:]])
            if pts_f.max() - pts_f.min() >= 0.03:
                slope, icpt = np.polyfit(pts_f, pts_l, 1)
                slope = float(np.clip(slope, -2.0, 2.0))         # never predict > ~63 deg
            else:
                slope, icpt = 0.0, float(pts_l.mean())
            best, best_err = None, None
            for d in remaining:
                gap = d.near - f_end
                if gap < -0.02 or gap > c.chain_max_gap_m:
                    continue
                pred = slope * d.near + icpt if pts_f.max() - pts_f.min() >= 0.03 else icpt
                err = abs(d.lat_at_near() - pred)
                if err <= c.chain_window_m + c.chain_window_per_m * max(gap, 0.0):
                    if best is None or err < best_err:
                        best, best_err = d, err
            if best is None:
                break
            chain.append(best)
            remaining = [d for d in remaining if d is not best and d.near > best.near]
        return chain

    def _edge_points(self, road: np.ndarray, expected: float):
        """Fallback: centre between the two asphalt borders, row by row (near -> far)."""
        c = self.cfg
        lane_px = self.lane_px
        fwd_pts, lat_pts, wts = [], [], []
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
            lat_pts.append(float(self._col_to_right(center)))
            wts.append(w)
            expected = center
        return np.asarray(fwd_pts), np.asarray(lat_pts), np.asarray(wts)

    def _ridge_fit(self, f: np.ndarray, lat: np.ndarray, w: np.ndarray, n_groups: int) -> np.ndarray:
        """Weighted quadratic fit with damped (and clamped) curvature."""
        c = self.cfg
        w = w / w.sum()
        X = np.stack([f * f, f, np.ones_like(f)], axis=1)
        A = X.T @ (X * w[:, None])
        A[0, 0] += c.ridge_curvature / max(1, n_groups) ** 2   # strong with 2-3 dashes, mild with many
        A[1, 1] += c.ridge_slope
        coef = np.linalg.solve(A, X.T @ (w * lat))
        a_max = c.max_curvature / 2.0
        if abs(coef[0]) > a_max:                        # clamp and refit the linear part
            coef[0] = math.copysign(a_max, coef[0])
            r = lat - coef[0] * f * f
            X2 = X[:, 1:]
            A2 = X2.T @ (X2 * w[:, None])
            A2[0, 0] += c.ridge_slope
            coef[1:] = np.linalg.solve(A2, X2.T @ (w * r))
        return coef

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
        seg = self._segment(bev)
        if seg is None:
            self.last_mask = self.last_white = None
            return self._fallback()
        road, white = seg
        self.last_mask, self.last_white = road, white
        c = self.cfg

        recent = self.last.n_points > 0 and self.last.frames_since_valid < 5
        anchor = self.last.near_lateral_m if recent else 0.0

        # -- 1) dash chain ---------------------------------------------------
        dashes = self._find_dashes(white)
        chain = self._chain(dashes, anchor)
        self.last_dashes, self.last_chain = dashes, chain
        source = "none"
        if len(chain) >= c.chain_min_dashes:
            f = np.concatenate([d.f for d in chain])
            lat = np.concatenate([d.lat for d in chain])
            w = np.concatenate([np.full(len(d.f), 1.0 / len(d.f)) for d in chain])
            n_groups, source = len(chain), "dashes"
        elif c.edge_fallback:
            # -- 2) fallback: centre between the asphalt borders -----------------
            f, lat, w = self._edge_points(road, (anchor + c.bev_lateral_max_m) / self.res - 0.5)
            if len(f) < c.min_valid_rows:
                return self._fallback()
            n_groups, source = max(2, len(f) // 8), "edges"
        else:
            return self._fallback()

        if (f.min() > c.max_start_forward_m and source == "edges") or f.max() - f.min() < c.min_forward_span_m:
            return self._fallback()   # nothing lane-like right in front of the car

        coef = self._ridge_fit(f, lat, w, n_groups)
        resid = float(np.sqrt(np.average((np.polyval(coef, f) - lat) ** 2, weights=w)))
        near_lat = float(np.polyval(coef, f.min()))
        if abs(near_lat) > c.max_near_offset_m or resid > c.max_fit_residual_m:
            return self._fallback()   # irregular blob (e.g. plain floor), not our lane

        look = min(c.lookahead_m, float(f.max()) + 0.1)

        # -- temporal smoothing: clamp the jump, then EMA on the curve itself --
        prev = self._prev_coef if (self._prev_coef is not None and recent) else None
        if prev is not None:
            jump = float(np.polyval(coef, look) - np.polyval(prev, look))
            if abs(jump) > c.max_jump_m:
                coef = prev + (coef - prev) * (c.max_jump_m / abs(jump))
            coef = c.smoothing * coef + (1.0 - c.smoothing) * prev
        self._prev_coef = coef
        a, b, _ = coef

        lat_l = float(np.polyval(coef, look))
        slope = 2 * a * look + b
        curvature = float(2 * a / (1 + slope ** 2) ** 1.5)
        f_head = max(float(f.min()), c.heading_at_m)
        heading = float(math.atan(2 * a * f_head + b))   # lane direction near the car
        cte = float(np.clip(lat_l / (c.lane_width_m / 2.0), -1.0, 1.0))

        if source == "dashes":
            confidence = min(1.0, len(chain) / 3.0)
        else:
            expected_rows = self.bev_h / c.row_step
            confidence = float(min(1.0, len(f) / (0.6 * expected_rows)) * (0.5 + 0.5 * w.mean()) * 0.8)

        # draw only where the lane was actually seen (no extrapolation upwards)
        fs = np.linspace(max(float(f.min()), c.bev_forward_min_m), float(f.max()), 24)
        u, v = self.cam.project_ground(fs, -np.polyval(coef, fs))
        poly = np.stack([u, v], axis=1)
        poly = poly[np.isfinite(poly).all(axis=1)]
        est = LaneEstimate(valid=True, confidence=confidence, cte=cte, heading=heading,
                           curvature=curvature, lateral_m=lat_l,
                           polyline=np.round(poly).astype(np.int32),
                           image_size=(self.cam.w, self.cam.h), frames_since_valid=0, n_points=len(f),
                           near_lateral_m=float(np.polyval(coef, f.min())), fit_residual_m=resid,
                           source=source, n_dashes=len(chain) if source == "dashes" else 0)
        self.last = est
        return est
