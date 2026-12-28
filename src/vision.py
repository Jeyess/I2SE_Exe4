"""Real-time lane-centre detector: tracks the dashed centre line.

This module handles white dashes on dark asphalt.  For black dashes on a white mat
(``VisionConfig.line_color`` "black", or "auto" on a bright surface) ``detect`` hands the
frame to ``src.vision_dark.DarkDashDetector``, which reuses the fit/hold/clip code below.

Pipeline (cheap OpenCV/numpy steps, ~2-4 ms per 640x360 frame):

1. ROI: only the lower part of the image (``roi_top_frac``) is analysed, so
   the horizon, walls, desks and distant lanes are never looked at.  Work is
   done on the image itself (no resampling), so near dashes stay sharp.
2. Road mask: dark + unsaturated pixels (adaptive Otsu threshold on V).
3. White mask: bright *and strictly unsaturated* pixels (yellow pit marks and
   red curbs are rejected by the saturation limit).
4. Dash candidates over the whole ROI width, filtered by oriented geometry:
   every blob is projected onto the ground with the camera model and measured
   with ``cv2.minAreaRect`` (length, thickness, aspect) plus its image fill
   ratio, so diagonal dashes in sharp turns pass while checkered bars,
   zig-zags and long solid lines do not.  A dash must also be surrounded by
   asphalt (ring test), which rejects edge lines and curbs.
5. Global chain linking: a chain is grown from *every* dash near the car,
   linking dash to dash along a smoothly turning path (bounded lateral error
   and direction change).  The best chain has the most dashes / longest
   reach; closeness to the previous frame's anchor is only a tie-breaker.
6. Ridge-regularised fit lateral = a*f^2 + b*f + c (f = forward metres) with
   damped curvature (strong for 2-3 dashes), then light temporal smoothing
   (EMA + generous jump clamp) so the line stays on the dashes in turns.
7. Losses: for up to ``hold_frames`` frames the last dash curve is held with
   decaying confidence.  Only after that the asphalt-border midpoint is used,
   and only if its curve lies inside the dark asphalt.  Every drawn line is
   clipped to the asphalt mask, so it can never climb onto walls or desks.

Blank, dropped or unreadable frames never raise: the last good estimate is
returned with ``valid=False`` and a decaying confidence.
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
    valid: bool = False                 # True when this frame has a usable estimate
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
    source: str = "none"                # "dashes" | "hold" | "edges" | "none"
    n_dashes: int = 0
    # Road ahead, for early turn-in and braking (measured on the whole visible line)
    bend: float = 0.0                   # rad, direction change of the line ahead (+ = right)
    bend_curvature: float = 0.0         # 1/m, arc that starts now and rounds that bend (+ = right)
    # Share of white mat in the bottom fifth of the image (None = not measured, e.g. on asphalt)
    mat_share: Optional[float] = None
    white_mat: Optional[bool] = None    # True: hardly any pink in view (white mat), False: pink mat, None: unknown
    # Ground points (forward, right) in real metres from the camera, for src/planner.py (white mat only)
    dashes_m: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # centres, in driving order
    borders_m: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # first line or mat edge per direction
    edges_m: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))    # end of the mat per direction


@dataclass
class _Dash:
    f: np.ndarray            # ground points (subsampled): forward (m)
    lat: np.ndarray          # ... and lateral (m, + right)
    center: np.ndarray       # (f, lat)
    direction: np.ndarray    # unit vector (df, dlat), df >= 0
    near_pt: np.ndarray      # end closer to the car
    far_pt: np.ndarray
    y_bottom: int = 0        # lowest image row of the blob (full-frame pixels)
    y_top: int = 0           # highest image row of the blob
    x_bottom: float = 0.0    # image column at that row
    area_px: int = 0         # blob size in image pixels (near dashes are large)
    img_tilt_deg: float = 0.0  # image orientation, degrees away from vertical

    @property
    def near(self) -> float:
        return float(self.near_pt[0])

    @property
    def far(self) -> float:
        return float(self.far_pt[0])

    def lat_at_near(self) -> float:
        return float(self.near_pt[1])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


class LaneDetector:
    def __init__(self, vision_cfg: Optional[VisionConfig] = None,
                 camera_cfg: Optional[CameraConfig] = None):
        self.cfg = vision_cfg or VisionConfig()
        self.cam = CameraModel(camera_cfg or CameraConfig())
        c = self.cfg
        w, h = self.cam.w, self.cam.h

        # image ROI + per-pixel ground coordinates
        self.y0 = int(round(c.roi_top_frac * h))
        fwd, left, valid = self.cam.pixel_ground_maps(c.max_forward_m)
        self.g_f = fwd[self.y0:].astype(np.float64)
        self.g_lat = -left[self.y0:].astype(np.float64)
        self.g_valid = valid[self.y0:]
        self.open_kernel = np.ones((3, 3), np.uint8)
        self.zone_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # BEV, used only by the asphalt-border fallback
        self.res = c.bev_resolution_m
        self.bev_w = int(round(2 * c.bev_lateral_max_m / self.res))
        self.bev_h = int(round((c.bev_forward_max_m - c.bev_forward_min_m) / self.res))
        self.lane_px = c.lane_width_m / self.res
        bf = np.array([c.bev_forward_max_m, c.bev_forward_max_m, c.bev_forward_min_m, c.bev_forward_min_m])
        bl = np.array([c.bev_lateral_max_m, -c.bev_lateral_max_m, -c.bev_lateral_max_m, c.bev_lateral_max_m])
        u, v = self.cam.project_ground(bf, bl)
        src = np.float32(np.stack([u, v], axis=1))
        dst = np.float32([[0, 0], [self.bev_w, 0], [self.bev_w, self.bev_h], [0, self.bev_h]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        roi = np.zeros((h, w), np.uint8)
        roi[self.y0:] = 255
        bvalid = cv2.warpPerspective(roi, self.H, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)
        self.valid_mask = cv2.erode(bvalid, np.ones((5, 5), np.uint8)) > 0
        k = max(3, int(round(c.close_kernel_m / self.res)) | 1)
        self.close_kernel = np.ones((3, k), np.uint8)
        self.row_forward = c.bev_forward_max_m - (np.arange(self.bev_h) + 0.5) * self.res

        self.last = LaneEstimate(image_size=(w, h))
        self._last_dash_est: Optional[LaneEstimate] = None
        self._dash_miss = c.hold_frames          # "no dashes seen yet"
        self._last_dash_curve: Optional[np.ndarray] = None
        self._curve: Optional[np.ndarray] = None  # ground curve of the latest estimate
        self._anchor_x: Optional[float] = None    # image column of the last bottom anchor
        self._dark: Optional["LaneDetector"] = None   # black-on-white detector, created when needed
        self._black: Optional[bool] = {"white": False, "black": True, "auto": None}[c.line_color]
        self._votes = 0                           # consecutive clear "auto" decisions (+ black, - white)
        # debug views: image-ROI masks, accepted dashes, chosen chain
        self.last_mask: Optional[np.ndarray] = None
        self.last_white: Optional[np.ndarray] = None
        self.last_dashes: List[_Dash] = []
        self.last_chain: List[_Dash] = []

    # ------------------------------------------------------------------ helpers
    def _fallback(self) -> LaneEstimate:
        est = replace(self.last, valid=False,
                      confidence=self.last.confidence * 0.8,
                      frames_since_valid=self.last.frames_since_valid + 1)
        self.last = est
        return est

    @staticmethod
    def _v_s(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b, g, r = cv2.split(bgr)
        v = cv2.max(cv2.max(b, g), r)                    # (cv2 is ~10x faster than ndarray.max)
        chroma = cv2.subtract(v, cv2.min(cv2.min(b, g), r))
        # saturation with a dark floor: noise on dark asphalt must not look "colourful"
        s = chroma.astype(np.float32) * (255.0 / np.maximum(v, 80).astype(np.float32))
        return v, s

    def _otsu(self, vv: np.ndarray) -> float:
        t, _ = cv2.threshold(vv.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark, bright = vv[vv <= t], vv[vv > t]
        if dark.size and bright.size and float(bright.mean() - dark.mean()) >= self.cfg.min_otsu_contrast:
            return t + self.cfg.otsu_offset
        return 256.0                                            # not bimodal: saturation only

    def _segment(self, roi_bgr: np.ndarray):
        """Image-ROI road mask and strictly-white mask (None for blank frames)."""
        c = self.cfg
        v, s = self._v_s(cv2.GaussianBlur(roi_bgr, (3, 3), 0))
        vv = v[self.g_valid]
        if vv.size < 100 or float(vv.std()) < 2.0:              # blank / uniform frame
            return None
        thresh = self._otsu(vv)
        road = ((v < thresh) & (s < c.max_saturation) & self.g_valid).astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, self.open_kernel) > 0
        asphalt = v[road]
        if asphalt.size < 50:
            return road, np.zeros_like(road)
        med = float(np.median(asphalt[::3]))
        white_thr = med + max(c.white_min_delta, c.white_rel_delta * (255.0 - med))
        white = (v >= white_thr) & (s <= c.white_max_saturation) & self.g_valid
        return road, white

    def _short_enough(self, xs: np.ndarray, ys: np.ndarray) -> bool:
        """Second chance for a blob too long for a dash in the ground model (pixels xs, ys of the
        full frame).  The asphalt detector has none."""
        return False

    def _line_piece(self, xs: np.ndarray, ys: np.ndarray) -> bool:
        """Whether a blob (pixels xs, ys of the ROI) is a piece of a longer line rather than a
        dash.  The asphalt detector has no such test."""
        return False

    def _find_dashes(self, white: np.ndarray, road: np.ndarray) -> List[_Dash]:
        c = self.cfg
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
        dashes: List[_Dash] = []
        H, W = white.shape
        for i in range(1, n):
            x, y, w, h, area = (int(q) for q in stats[i])
            if area < c.dash_min_pixels or area > 6000:
                continue
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            ys, xs = ys + y, xs + x
            # image fill ratio of the oriented rectangle (rejects zig-zags / L-shapes)
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            if area / ((rw + 1.0) * (rh + 1.0)) < c.dash_min_fill:
                continue
            # oriented metric geometry on the ground
            gf, gl = self.g_f[ys, xs], self.g_lat[ys, xs]
            (_, _), (ga, gb), _ = cv2.minAreaRect(np.stack([gf, gl], 1).astype(np.float32))
            length, thick = max(ga, gb), min(ga, gb)
            slack = c.dash_slack_px * float(gf.mean()) ** 2 / (self.cam.fy * self.cam.cam_h)
            pix = float(gf.mean()) / self.cam.fx                # ground size of one pixel
            if length < c.dash_min_length_m or (length > c.dash_max_length_m + slack
                                                and not self._short_enough(xs, ys + self.y0)):
                continue
            if thick > c.dash_max_thickness_m + slack or length / max(thick, pix) < c.dash_min_aspect:
                continue
            if self._line_piece(xs, ys):
                continue
            # ring test: the blob must be surrounded by asphalt (not an edge line / curb)
            pad = max(2, int(round(0.5 * min(rw, rh))) + 2)
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            blob = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
            k = 2 * pad + 1
            ring = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            ring &= ~white[y0:y1, x0:x1] & self.g_valid[y0:y1, x0:x1]
            if ring.sum() < 5 or float(road[y0:y1, x0:x1][ring].mean()) < c.dash_min_road_ring:
                continue
            if c.dash_side_ring > 0.0:
                split = int(round(x + 0.5 * w)) - x0
                patch = road[y0:y1, x0:x1]
                if any(r.any() and float(p[r].mean()) < c.dash_side_ring
                       for r, p in ((ring[:, :split], patch[:, :split]), (ring[:, split:], patch[:, split:]))):
                    continue
            # principal direction (oriented away from the car) and end points
            pts = np.stack([gf, gl], 1)
            ctr = pts.mean(axis=0)
            evals, evecs = np.linalg.eigh(np.cov((pts - ctr).T) + 1e-12 * np.eye(2))
            d = evecs[:, int(np.argmax(evals))]
            if d[0] < 0:
                d = -d
            t = (pts[:, 0] - ctr[0]) * d[0] + (pts[:, 1] - ctr[1]) * d[1]   # (no @: spurious BLAS warnings)
            sel = np.argsort(t)[np.linspace(0, len(t) - 1, min(len(t), 40)).astype(int)]
            yb = int(ys.max())
            ix, iy = xs - xs.mean(), ys - ys.mean()
            tilt = 0.5 * math.degrees(math.atan2(2.0 * float((ix * iy).sum()),
                                                 float((iy * iy).sum() - (ix * ix).sum())))
            dashes.append(_Dash(f=gf[sel], lat=gl[sel], center=ctr, direction=d,
                                near_pt=ctr + d * t.min(), far_pt=ctr + d * t.max(),
                                y_bottom=yb + self.y0, y_top=int(ys.min()) + self.y0, x_bottom=float(xs[ys >= yb - 2].mean()),
                                area_px=area, img_tilt_deg=abs(tilt)))
        return dashes

    def _follow(self, first: _Dash, dashes: List[_Dash]) -> List[_Dash]:
        """Grow a chain dash by dash along a smoothly turning path."""
        c = self.cfg
        chain = [first]
        used = {id(first)}
        end, d = first.far_pt, first.direction
        cos_max = math.cos(math.radians(c.chain_max_turn_deg))
        upper_half = self.y0 + (self.cam.h - self.y0) // 2
        max_gap_px = c.max_link_gap_frac * self.cam.h
        while True:
            best, best_cost, best_exit, best_dir = None, None, None, None
            for cand in dashes:
                if id(cand) in used:
                    continue
                # enter the candidate at the end closer to the current chain end
                if np.hypot(*(cand.near_pt - end)) <= np.hypot(*(cand.far_pt - end)):
                    entry, exit_ = cand.near_pt, cand.far_pt
                else:
                    entry, exit_ = cand.far_pt, cand.near_pt
                vec = entry - end
                gap = float(np.hypot(vec[0], vec[1]))
                if gap > c.chain_max_gap_m or float(vec @ d) < -0.03:
                    continue
                lateral = abs(vec[0] * d[1] - vec[1] * d[0])
                if lateral > c.chain_window_m + c.chain_window_per_m * gap:
                    continue
                cdir = _unit(exit_ - entry)
                if float(cdir @ d) < cos_max:
                    continue
                if (cand.y_bottom < upper_half and cand.img_tilt_deg > c.horizontal_deg
                        and chain[-1].y_top - cand.y_bottom > max_gap_px):
                    continue     # jump across a verge onto a distant horizontal road
                cost = lateral + 0.1 * gap
                if best is None or cost < best_cost:
                    best, best_cost, best_exit, best_dir = cand, cost, exit_, cdir
            if best is None:
                return chain
            chord = _unit(best.center - chain[-1].center)
            chain.append(best)
            used.add(id(best))
            end, d = best_exit, _unit(best_dir + chord)

    def _foreground(self, dashes: List[_Dash], anchor_x: float) -> List[_Dash]:
        """Dashes reaching the bottom anchor zone, inside the corridor around the anchor."""
        c = self.cfg
        y_min = c.anchor_min_y_frac * self.cam.h
        half = c.anchor_corridor_frac * self.cam.w
        return [d for d in dashes if d.y_bottom >= y_min and abs(d.x_bottom - anchor_x) <= half]

    def _best_chain(self, dashes: List[_Dash], anchor_x: float) -> Tuple[List[_Dash], bool]:
        """Chain to follow, and whether it starts in the foreground anchor zone."""
        c = self.cfg
        fg = self._foreground(dashes, anchor_x)
        if fg:
            starts = fg                     # bottom-anchor priority: never start higher up
        else:
            starts = [d for d in dashes if d.near <= c.chain_start_max_forward_m
                      and abs(d.lat_at_near()) <= c.max_near_offset_m]
        starts = sorted(starts, key=lambda d: -d.y_bottom)
        best: List[_Dash] = []
        best_score, covered = -1e9, set()
        for s in starts:
            if id(s) in covered:
                continue
            ch = self._follow(s, dashes)
            covered.update(id(d) for d in ch)
            # big (near) dashes dominate; starting low in the frame is rewarded; the
            # previous anchor only breaks ties
            score = (sum(math.sqrt(d.area_px) for d in ch)
                     + c.chain_bottom_weight * ch[0].y_bottom / self.cam.h
                     - c.chain_anchor_weight * abs(ch[0].x_bottom - anchor_x) / self.cam.w)
            if score > best_score:
                best, best_score = ch, score
        return best, bool(fg)

    def _fit_part(self, chain: List[_Dash]) -> List[_Dash]:
        """Leading part of the chain (within ``fit_max_reach_m`` of its first dash)."""
        c = self.cfg
        out: List[_Dash] = []
        for d in chain:
            if out and float(np.hypot(*(d.far_pt - out[0].near_pt))) > c.fit_max_reach_m:
                break
            out.append(d)
        return out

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

    def _fit_curve(self, f: np.ndarray, lat: np.ndarray, w: np.ndarray, n_groups: int,
                   extend_m: float = 0.0):
        """Fit lateral = poly(forward); when the chain runs more than 45 deg sideways (sharp
        turns), fit in its own frame instead (x axis = chord from nearest to farthest point).
        Returns (coef, curve points (N,2) as (forward, lateral) ordered near -> far, residual)."""
        P = np.stack([f, lat], axis=1)
        p0 = P[int(np.argmin(np.hypot(f, lat)))]
        p1 = P[int(np.argmax(np.hypot(*(P - p0).T)))]
        ex = _unit(p1 - p0)
        if abs(ex[1]) < ex[0]:                # chain heads < 45 deg sideways: plain forward frame
            ex = np.array([1.0, 0.0])
        ey = np.array([-ex[1], ex[0]])        # proper rotation: (forward, right) -> (along, side)
        u = (P[:, 0] - p0[0]) * ex[0] + (P[:, 1] - p0[1]) * ex[1]
        v = (P[:, 0] - p0[0]) * ey[0] + (P[:, 1] - p0[1]) * ey[1]
        coef = self._ridge_fit(u, v, w, n_groups)
        resid = float(np.sqrt(np.average((np.polyval(coef, u) - v) ** 2, weights=w)))
        us = np.linspace(float(u.min()), float(u.max()) + extend_m, 32)
        vs = np.polyval(coef, us)
        curve = p0[None, :] + us[:, None] * ex[None, :] + vs[:, None] * ey[None, :]
        return coef, us, curve, resid

    # ---------------------------------------------------- asphalt-border fallback
    def _edge_points(self, frame: np.ndarray, expected_lat: float):
        """Centre between the two asphalt borders, row by row in a bird's-eye view."""
        c = self.cfg
        bev = cv2.GaussianBlur(cv2.warpPerspective(frame, self.H, (self.bev_w, self.bev_h)), (3, 3), 0)
        v, s = self._v_s(bev)
        vv = v[self.valid_mask]
        if vv.size < 100:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        road = ((v < self._otsu(vv)) & (s < c.max_saturation) & self.valid_mask).astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, self.open_kernel)
        road = (cv2.morphologyEx(road, cv2.MORPH_CLOSE, self.close_kernel) > 0) & self.valid_mask
        lane_px = self.lane_px
        expected = (expected_lat + c.bev_lateral_max_m) / self.res - 0.5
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
            lat_pts.append((center + 0.5) * self.res - c.bev_lateral_max_m)
            wts.append(w)
            expected = center
        return np.asarray(fwd_pts), np.asarray(lat_pts), np.asarray(wts)

    # ------------------------------------------------------------- polylines
    def _clipped_polyline(self, curve: np.ndarray, zone: np.ndarray):
        """Project the curve into the image and keep it (near -> far) only while it is on
        asphalt; samples outside the image (e.g. below the bottom edge) are skipped."""
        u, v = self.cam.project_ground(curve[:, 0], -curve[:, 1])
        ok = np.isfinite(u) & np.isfinite(v)
        ui = np.round(np.where(ok, u, -1)).astype(int)
        vi = np.round(np.where(ok, v, -1)).astype(int)
        inside = ok & (ui >= 0) & (ui < self.cam.w) & (vi >= self.y0) & (vi < self.cam.h)
        on_road = np.zeros(len(ui), bool)
        on_road[inside] = zone[vi[inside] - self.y0, ui[inside]]
        keep = []
        for k in range(len(ui)):
            if not inside[k]:
                if keep:
                    break        # left the image after entering it
                continue
            if not on_road[k]:
                break            # left the asphalt: never draw onto curbs, walls or desks
            keep.append(k)
        pts = np.stack([ui, vi], axis=1)[keep].astype(np.int32)
        share = float(on_road[inside].mean()) if inside.any() else 0.0
        return pts, share

    # --------------------------------------------------------------------- main
    def detect(self, frame: Optional[np.ndarray]) -> LaneEstimate:
        try:
            if self._is_black_line(frame):
                if self._dark is None:
                    from src.vision_dark import DarkDashDetector   # (it subclasses this class)
                    self._dark = DarkDashDetector(self.cfg, self.cam.cfg)
                est = self._dark.detect(frame)
                self.last_mask, self.last_white = self._dark.last_mask, self._dark.last_white
                self.last_dashes, self.last_chain = self._dark.last_dashes, self._dark.last_chain
                return est
            return self._detect(frame)
        except Exception:  # never let one corrupt frame crash a live race
            return self._fallback()

    def _is_black_line(self, frame: Optional[np.ndarray]) -> bool:
        """Track type. "auto" looks at the surface just ahead and keeps its answer for the rest
        of the run once ``auto_latch_frames`` frames in a row agree."""
        if self._black is not None:
            return self._black
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            return self._votes > 0
        h, w = frame.shape[:2]
        v, s = self._v_s(frame[int(0.75 * h)::4, w // 5:4 * w // 5:4].copy())
        if float(v.std()) >= 2.0:                               # (blank frames do not vote)
            d = self.cfg.dark
            if float(((v >= d.mat_min_v) & (s <= d.mat_max_saturation)).mean()) > 0.6:
                self._votes = max(self._votes, 0) + 1
            elif float((v < 0.75 * d.mat_min_v).mean()) > 0.5:
                self._votes = min(self._votes, 0) - 1
            if abs(self._votes) >= self.cfg.auto_latch_frames:
                self._black = self._votes > 0
        return self._votes > 0

    def _detect(self, frame: Optional[np.ndarray]) -> LaneEstimate:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            return self._fallback()
        if frame.shape[1] != self.cam.w or frame.shape[0] != self.cam.h:
            frame = cv2.resize(frame, (self.cam.w, self.cam.h), interpolation=cv2.INTER_AREA)
        c = self.cfg
        seg = self._segment(frame[self.y0:])
        if seg is None:
            self.last_mask = self.last_white = None
            return self._fallback()
        road, white = seg
        self.last_mask, self.last_white = road, white
        zone = cv2.dilate((road | white).astype(np.uint8), self.zone_kernel) > 0

        recent = self.last.valid and self.last.frames_since_valid == 0 and self.last.n_points > 0
        anchor = self.last.near_lateral_m if recent else 0.0
        anchor_x = self._anchor_x if (recent and self._anchor_x is not None) else self.cam.w / 2.0

        # -- 1) dash chain with bottom-anchor priority ---------------------------
        dashes = self._find_dashes(white, road)
        chain, from_fg = self._best_chain(dashes, anchor_x)
        self.last_dashes, self.last_chain = dashes, chain
        chain = self._fit_part(chain)
        est = None
        if len(chain) >= c.chain_min_dashes:
            f = np.concatenate([d.f for d in chain])
            lat = np.concatenate([d.lat for d in chain])
            w = np.concatenate([np.full(len(d.f), 1.0 / len(d.f)) for d in chain])
            est = self._estimate(f, lat, w, len(chain), "dashes", zone, recent)
        elif (len(chain) == 1 and from_fg and chain[0].area_px >= c.single_dash_min_area_px
              and float(np.hypot(*(chain[0].far_pt - chain[0].near_pt))) >= c.single_dash_min_length_m):
            # tight turn with one big foreground dash: follow it (and extrapolate a bit)
            d = chain[0]
            est = self._estimate(d.f, d.lat, np.ones(len(d.f)), 1, "dashes", zone, recent,
                                 extend_m=c.single_dash_extrapolate_m)
        if est is not None:
            self._dash_miss = 0
            self._last_dash_est = est
            self._last_dash_curve = self._curve
            self._anchor_x = chain[0].x_bottom
            self.last = est
            return est

        # -- 2) brief loss: hold the last dash curve with decaying confidence -----
        #       (re-clipped to the *current* asphalt, so a mat bump cannot lift it onto the wall)
        self._dash_miss += 1
        if self._dash_miss < c.hold_frames and self._last_dash_est is not None:
            poly, _ = self._clipped_polyline(self._last_dash_curve, zone)
            held = replace(self._last_dash_est, source="hold", polyline=poly,
                           confidence=self._last_dash_est.confidence * c.hold_decay ** self._dash_miss)
            self.last = held
            return held

        # -- 3) long loss: asphalt-border midpoint, only if it stays on asphalt ----
        if c.edge_fallback:
            f, lat, w = self._edge_points(frame, anchor)
            if len(f) >= c.min_valid_rows and f.min() <= c.max_start_forward_m:
                est = self._estimate(f, lat, w, max(2, len(f) // 8), "edges", zone, recent)
                if est is not None:
                    self.last = est
                    return est
        return self._fallback()

    @staticmethod
    def _bend_ahead(curve: np.ndarray) -> Tuple[float, float]:
        """(direction change, curvature of the arc that starts at the car and rounds it).

        A corner of angle a whose vertex is d metres away is rounded by an arc that starts
        now if its radius is d / tan(a / 2); a tighter arc may start later."""
        step = np.hypot(*np.diff(curve, axis=0).T)
        arc = np.concatenate([[0.0], np.cumsum(step)])
        if arc[-1] < 0.12:
            return 0.0, 0.0
        # direction from 6 cm chords: hand-drawn dashes make shorter ones noisy
        s0 = np.linspace(0.0, arc[-1] - 0.06, 16)
        chord = [np.interp(s0 + 0.06, arc, curve[:, i]) - np.interp(s0, arc, curve[:, i]) for i in (0, 1)]
        turn = np.unwrap(np.arctan2(chord[1], chord[0]))
        turn -= turn[0]
        i = int(np.argmax(np.abs(turn)))
        bend = float(np.clip(turn[i], -math.pi / 2, math.pi / 2))
        half = int(np.argmax(np.abs(turn) >= 0.5 * abs(turn[i])))
        dist = float(np.hypot(*curve[0])) + float(s0[half]) + 0.03
        return bend, math.tan(0.5 * bend) / max(dist, 0.05)

    @staticmethod
    def _dash_confidence(n_dashes: int) -> float:
        return min(1.0, max(n_dashes, 1.5) / 3.0)             # one big foreground dash = 0.5

    def _estimate(self, f, lat, w, n_groups, source, zone, recent,
                  extend_m: float = 0.0) -> Optional[LaneEstimate]:
        c = self.cfg
        i0 = int(np.argmin(np.hypot(f, lat)))
        reach = float(np.hypot(f - f[i0], lat - lat[i0]).max())
        if reach + extend_m < c.min_forward_span_m:
            return None
        coef, us, curve, resid = self._fit_curve(f, lat, w, n_groups, extend_m)
        if abs(float(curve[0, 1])) > c.max_near_offset_m or resid > c.max_fit_residual_m:
            return None   # irregular blob (e.g. plain floor), not our lane
        poly, inside = self._clipped_polyline(curve, zone)
        if source == "edges" and inside < c.edge_min_inside:
            return None   # fallback curve leaves the asphalt (wall, desk, curb): reject

        dist = np.hypot(curve[:, 0], curve[:, 1])
        il = int(np.argmax(dist >= c.lookahead_m)) if (dist >= c.lookahead_m).any() else len(dist) - 1
        ih = int(np.argmax(dist >= c.heading_at_m)) if (dist >= c.heading_at_m).any() else 0
        ih = min(ih, len(curve) - 2)
        tang = curve[ih + 1] - curve[ih]
        heading = float(np.clip(math.atan2(tang[1], max(tang[0], 1e-6)), -1.4, 1.4))
        slope = 2 * coef[0] * us[il] + coef[1]
        curvature = float(2 * coef[0] / (1 + slope ** 2) ** 1.5)
        lat_l = float(curve[il, 1])

        bend, bend_k = self._bend_ahead(curve) if source == "dashes" else (0.0, 0.0)

        # temporal smoothing of the outputs: generous jump clamp + light EMA
        prev = self.last if recent else None
        if prev is not None:
            lat_l = prev.lateral_m + float(np.clip(lat_l - prev.lateral_m, -c.max_jump_m, c.max_jump_m))
            k = c.smoothing
            lat_l = k * lat_l + (1 - k) * prev.lateral_m
            heading = k * heading + (1 - k) * prev.heading
            curvature = k * curvature + (1 - k) * prev.curvature
            bend = k * bend + (1 - k) * prev.bend
            bend_k = k * bend_k + (1 - k) * prev.bend_curvature
        cte = float(np.clip(lat_l / (c.lane_width_m / 2.0), -1.0, 1.0))
        self._curve = curve
        if source == "dashes":
            confidence = self._dash_confidence(n_groups)
        else:
            confidence = float(min(1.0, len(f) / (0.6 * self.bev_h / c.row_step)) * (0.5 + 0.5 * w.mean()) * 0.8)
        return LaneEstimate(valid=True, confidence=confidence, cte=cte, heading=heading,
                            curvature=curvature, lateral_m=lat_l, polyline=poly,
                            image_size=(self.cam.w, self.cam.h), frames_since_valid=0, n_points=len(f),
                            near_lateral_m=float(curve[0, 1]), fit_residual_m=resid,
                            source=source, n_dashes=n_groups if source == "dashes" else 0,
                            bend=bend, bend_curvature=bend_k)
