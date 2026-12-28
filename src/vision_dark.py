"""Black dashed centre line on a white mat with solid black borders.

Same output and same fit / hold / clipping code as ``src.vision.LaneDetector``; only the
parts that depend on the track's look are replaced:

1. Mat mask: bright and unsaturated, relative to the mat brightness in this frame.  The
   concrete floor is darker, the pink mat, wood and skin are more colourful.
2. Ink mask: much darker than the mat.  An ink blob is a dash only if it is short on the
   ground and has white mat on its left AND right side, which drops solid borders, shoes,
   bottles, chair legs and the mat's outer edge.
3. Chain of dash centres with plausible spacing and direction change.  The dashes are
   nearly square, so their own orientation says little; the links define the direction.
   The line is a smooth curve through these centres.
4. Temporal gate: a chain that does not continue the recent line is ignored until it has
   persisted for ``gate_confirm_frames`` frames.
"""

from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.camera import CameraModel
from src.config import CameraConfig, VisionConfig
from src.vision import LaneDetector, _Dash, _unit


class DarkDashDetector(LaneDetector):
    def __init__(self, vision_cfg: Optional[VisionConfig] = None,
                 camera_cfg: Optional[CameraConfig] = None):
        cfg, cam = vision_cfg or VisionConfig(), camera_cfg or CameraConfig()
        self.d = d = cfg.dark
        shared = {f.name for f in fields(VisionConfig)} & {f.name for f in fields(d)}
        super().__init__(replace(cfg, line_color="white", **{k: getattr(d, k) for k in shared}),
                         replace(cam, height_m=d.camera_height_m, pitch_deg=d.camera_pitch_deg))
        self.lens = CameraModel(replace(d.lens, width=self.cam.w, height=self.cam.h))
        rows = np.arange(self.y0, self.cam.h) + 0.5
        f, _, valid = self.lens.pixel_to_ground(np.full(len(rows), self.cam.cx), rows)
        self._row_m = np.where(valid, f, np.inf)
        self._chain: List[_Dash] = []
        self._hidden: Set[int] = set()
        self._real: Dict[int, Tuple[float, float]] = {}   # dash centres in true metres, by id
        self._long: Set[int] = set()                      # oversize dashes (ids), not yet known to be on the line
        self._over: Set[int] = set()                      # ... and all oversize ones
        self._over_at: List[Tuple[float, float]] = []     # their centres (simple model), this frame
        self._pending = 0            # consecutive frames with a chain outside the gate
        self._around = np.ones((d.ink_local_px, d.ink_local_px), np.uint8)   # neighbourhood of an ink pixel
        self._glare = np.ones((d.glare_px, d.glare_px), np.uint8)
        self._paint: Optional[np.ndarray] = None    # ink and dark paint (rings of signs), this frame
        self._sign_reach = np.ones((2 * d.sign_reach_px + 1, 2 * d.sign_reach_px + 1), np.uint8)

    def detect(self, frame):
        self.last_mask = self.last_white = self._white = None
        self.last_dashes = []
        try:
            est = self._detect(frame)
            borders, edges = self._borders()
        except Exception:  # never let one corrupt frame crash a live race
            est, borders, edges = self._fallback(), np.zeros((0, 2)), np.zeros((0, 2))
        if frame is None:
            return est
        near = None if self.last_mask is None else self.last_mask[-self.cam.h // 5:]
        # the chain; without one, single dashes still tell the planner where it is
        use = self._chain if est.source == "dashes" else \
            sorted((q for q in self.last_dashes if id(q) not in self._hidden | self._long),
                   key=lambda q: float(np.hypot(*q.center)))
        seen = np.zeros((0, 2))
        if len(use):
            f, lat = np.array([q.center for q in use]).T
            seen = self._real_ground(*self.cam.project_ground(f, -lat))
        return replace(est, mat_share=0.0 if near is None else float(near.mean()), dashes_m=seen,
                       borders_m=borders, edges_m=edges, white_mat=self._white)

    def _real_ground(self, u, v) -> np.ndarray:
        """Pixels -> (forward, right) on the mat in real metres, with the calibrated lens."""
        f, left, valid = self.lens.pixel_to_ground(np.asarray(u, float), np.asarray(v, float))
        return np.stack([f, -left], 1)[valid]

    def _borders(self) -> Tuple[np.ndarray, np.ndarray]:
        """(borders, edges): where the free white mat ends in each direction, at a border line, the
        mat's edge or an object, and where the mat itself ends (no white again behind it).

        Every image column is one direction from the camera, so the first pixel from the bottom
        that is neither white mat nor part of a dash is the nearest obstacle there."""
        d = self.d
        if self.last_mask is None or self.last_white is None or not self.last_mask.any():
            return np.zeros((0, 2)), np.zeros((0, 2))
        cols = np.arange(d.border_step_px // 2, self.last_mask.shape[1], d.border_step_px)
        blocked = ~self.last_mask
        for q in self.last_dashes:                                   # dashes may be driven over
            half = max(8, int(1.2 * (q.y_bottom - q.y_top + 1)))
            x = int(self.cam.cx + self.cam.fx * q.center[1] / max(q.center[0], 0.05))
            blocked[max(0, q.y_top - self.y0 - 2):q.y_bottom - self.y0 + 3, max(0, x - half):x + half] = False
        up = blocked[::-1, cols]
        up = up[:-1] & up[1:]                                        # (single dark pixels are noise)
        row = up.argmax(0)
        hit = up[row, np.arange(len(cols))]
        y, x = blocked.shape[0] - 1 - row[hit], cols[hit]
        edges = self._mat_edges(blocked, cols)
        points = self._real_ground(x + 0.5, y + self.y0 + 0.5)
        if len(points) > 1:                                          # a lone speck is no border
            step = np.concatenate([[np.inf], np.hypot(*np.diff(points, axis=0).T), [np.inf]])
            points = points[np.minimum(step[:-1], step[1:]) < d.border_link_m]
        if self._last_dash_curve is not None and len(points):        # a missed dash is no border
            f, lat = self._last_dash_curve.T
            line = self._real_ground(*self.cam.project_ground(f, -lat))
            gap = np.hypot(points[:, None, 0] - line[None, :, 0], points[:, None, 1] - line[None, :, 1])
            points = points[gap.min(1) > d.border_min_offset_m]
        return points, edges

    def _mat_edges(self, blocked: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """First place per column where the mat stays away for longer, and in all directions
        wider, than a border line (which may also be seen lengthwise)."""
        far = self._row_m[::-1]                                      # ground distance of each row
        half = cv2.distanceTransform(blocked.astype(np.uint8), cv2.DIST_L2, 3)[::-1, cols]
        wide = half * np.minimum(far, 9.0)[:, None] / self.lens.fx > self.d.edge_half_width_m
        up = blocked[::-1, cols] & (far < self.d.edge_range_m)[:, None]
        out = []
        for i, x in enumerate(cols):
            b = np.flatnonzero(np.diff(np.concatenate([[0], up[:, i], [0]])))
            for start, stop in zip(b[::2], b[1::2]):
                if far[min(stop, len(far) - 1)] - far[start] > self.d.edge_min_width_m and wide[start:stop, i].any():
                    out.append((x, len(far) - 1 - start))
                    break
        if not out:
            return np.zeros((0, 2))
        x, y = np.array(out).T
        points = self._real_ground(x + 0.5, y + self.y0 + 0.5)
        if len(points) < 2:
            return np.zeros((0, 2))
        step = np.concatenate([[np.inf], np.hypot(*np.diff(points, axis=0).T), [np.inf]])
        return points[np.minimum(step[:-1], step[1:]) < self.d.border_link_m]

    def _dash_confidence(self, n_dashes: int) -> float:
        return min(1.0, self.d.confidence_per_dash * n_dashes)

    # ------------------------------------------------------------------ masks
    def _mat_colour(self, bgr: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pixels whose colour may be mat: white (grey-ish, bright enough is checked later) and/or
        pink (red the strongest channel, blue above green, clearly coloured).  Skin and wood lean
        towards yellow (green above blue), the grey floor has hardly any colour."""
        d = self.d
        plain = s <= d.mat_max_saturation if "white" in d.mat_colors else np.zeros(s.shape, bool)
        pink = np.zeros(s.shape, bool)
        if "pink" in d.mat_colors:
            b, g, r = (c.astype(np.int16) for c in cv2.split(bgr))
            pink = (r >= b) & (b >= g) & ((r - g) >= d.pink_min_chroma * r)
        return plain | pink, pink

    def _shade(self, width: int) -> np.ndarray:
        """Lens brightness gain of each column (``lens_shade``), as a row."""
        if getattr(self, "_gain", None) is None or self._gain.shape[1] != width:
            x, gain = zip(*self.d.lens_shade)
            self._gain = np.interp((np.arange(width) + 0.5) / width, x, gain).astype(np.float32)[None, :]
        return self._gain

    def _segment(self, roi_bgr: np.ndarray):
        """(mat, ink) masks of the ROI; None for blank frames or when there is no mat."""
        d = self.d
        blurred = cv2.GaussianBlur(roi_bgr, (3, 3), 0)
        v, s = self._v_s(blurred)
        if float(v.std()) < 2.0:
            return None
        plain, pink = self._mat_colour(blurred, s)
        half = v.shape[0] // 3                                 # reference: surface near the car
        top, left, right = d.pink_patch                       # (the ground right in front: no room behind it)
        n, w = pink.shape
        patch = pink[int(top * n):, int(left * w):int(right * w)]
        self._white = "white" in d.mat_colors and float(patch.mean()) < d.white_max_pink
        if self._white:
            # white mat (hardly any pink in view): undo the lens shading, V as if the sides were as
            # bright as the middle, their blue tint no colour.  The pink mat has its own allowance
            # (pink_rel_v, ink_local_rel).
            gain = self._shade(v.shape[1])
            v = np.minimum(v / gain, 255.0).astype(np.uint8)
            plain |= (s <= d.mat_max_saturation + d.shade_saturation * (1.0 - gain)) \
                & (blurred[..., 0] >= blurred[..., 1])
        near = v[half:][(plain & (v >= d.mat_min_v))[half:]]
        if near.size < d.mat_min_share * v[half:].size:
            return np.zeros(v.shape, bool), np.zeros(v.shape, bool)
        ref = float(np.median(near[::7]))
        self._v, self._ref = v, ref                            # (for _line_piece)
        mat = plain & (v >= max(d.mat_min_v, d.mat_rel_v * ref))
        ink = v < d.ink_rel_v * ref
        around = cv2.dilate(v, self._around)
        if d.pink_rel_v < d.mat_rel_v:
            # pink in shade is still mat (no floor is pink): the lens darkens the picture's edges and
            # corners.  There, ink must also be clearly darker than the mat around it, or a dim patch of
            # mat would pass for a dash (dashes: V under 0.6 of their surroundings, lens shading ~0.85)
            mat |= pink & (v >= d.pink_rel_v * ref)
            ink &= ~(pink & (v > d.ink_local_rel * around))
        # glare on glossy ink: a narrow lighter stripe inside a dash is still the dash
        # (only a dash with such a stripe: it also takes the locally dark pixels beside it, its far
        #  half may be lighter than ink)
        dark = ink | ((v < d.ink_local_rel * around) & (cv2.dilate(ink.astype(np.uint8), self._glare) > 0))
        stripe = (cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, self._glare) > 0) & ~dark \
            & (v < d.glare_rel * around) & (s <= d.glare_max_saturation) \
            & (cv2.dilate(pink.astype(np.uint8), self._glare) > 0)       # (greyer than the pink mat beside it)
        glare = np.zeros(ink.shape, bool)
        if stripe.any():
            n, parts = cv2.connectedComponents((dark | stripe).astype(np.uint8), connectivity=8)
            keep = np.zeros(n, bool)
            keep[parts[stripe]] = True
            keep[0] = False
            glare = keep[parts] & ~ink
        ink |= glare
        mat &= ~glare
        self._paint = (ink | (pink & (v < d.paint_rel * around))) & self.g_valid
        return mat & self.g_valid, ink & self.g_valid

    def _find_dashes(self, ink: np.ndarray, mat: np.ndarray) -> List[_Dash]:
        """Drops blobs too small or too thin for a dash at their distance (scraps of border
        lines that glare has cut into pieces)."""
        out = []
        self._over_at = []
        per_px = 1.0 / (self.cam.fx * self.cam.fy * self.cam.cam_h)      # ground area of a pixel / f^3
        for q in super()._find_dashes(ink & ~self._signs(per_px), mat):
            cut = q.y_bottom >= self.cam.h - 2                           # partly below the image
            area = q.area_px * per_px * q.center[0] ** 3
            length = float(np.hypot(*(q.far_pt - q.near_pt)))
            if cut or (area >= self.d.dash_min_area_m2 and area >= self.d.dash_min_width_m * length):
                out.append(q)
        self._hidden = self._behind_borders(out, ink) if out else set()
        self._real = {}
        self._over = {id(q) for q in out if any(math.hypot(q.center[0] - f, q.center[1] - l) < 1e-3
                                                for f, l in self._over_at)}
        tracking = self._last_dash_curve is not None and self._dash_miss < self.d.gate_confirm_frames
        self._long = {id(q) for q in out if id(q) in self._over and not (tracking and self._on_track(q))}
        if out:
            f, lat = np.array([q.center for q in out]).T
            u, v = self.cam.project_ground(f, -lat)
            g, l, ok = self.lens.pixel_to_ground(u, v)
            self._real = {id(q): (gi, -li) if oki else (math.inf, math.inf) for q, gi, li, oki in zip(out, g, l, ok)}
        return out

    def _signs(self, per_px: float) -> np.ndarray:
        """Paint of signs: every blob of ink or dark paint that rings in a patch of mat of a sign's
        size.  The track never closes round so little mat, a sign's ring does (its arrow and ring
        are no dashes)."""
        paint = self._paint
        if paint is None or not paint.any():
            return np.zeros(self.g_valid.shape, bool)
        free = np.pad(~paint, 1, constant_values=True).astype(np.uint8)  # (the frame: open mat)
        n, labels = cv2.connectedComponents(free, connectivity=4)
        labels = labels[1:-1, 1:-1]
        size = np.bincount(labels.ravel(), np.where(self.g_valid, self.g_f, 0.0).ravel() ** 3 * per_px, n)
        lo, hi = self.d.sign_hole_m2
        holes = (size >= lo) & (size <= hi)
        holes[:2] = False                                                # (paint itself, the open mat round the frame)
        for i in np.flatnonzero(holes):                                  # round, as a sign's disc (a strip of mat
            ys, xs = np.nonzero(labels == i)                             # between a border and the floor is long)
            g = self._real_ground(xs + 0.5, ys + self.y0 + 0.5)
            if len(g) < 3:
                holes[i] = False
                continue
            (_, _), (a, b), _ = cv2.minAreaRect(g.astype(np.float32))
            holes[i] = max(a, b) <= self.d.sign_hole_max_m and min(a, b) >= self.d.sign_hole_round * max(a, b)
        if not holes.any():
            return np.zeros(paint.shape, bool)
        ring = cv2.dilate(holes[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        n, blobs = cv2.connectedComponents(paint.astype(np.uint8), connectivity=8)
        touched = np.zeros(n, bool)
        touched[blobs[ring & paint]] = True
        touched[0] = False
        for _ in range(4):                               # pieces of its handle, cut up by glare
            near = cv2.dilate(touched[blobs].astype(np.uint8), self._sign_reach) > 0
            touched[blobs[near & paint]] = True
            touched[0] = False
        return touched[blobs]

    def _short_enough(self, xs: np.ndarray, ys: np.ndarray) -> bool:
        """Length measured with the real lens.  Its fisheye correction shrinks what the simple
        model stretches beside the car, so a dash to the side in a tight corner is not mistaken
        for a border line."""
        g = self._real_ground(xs + 0.5, ys + 0.5)
        if len(g) < 3:
            return False
        (_, _), (a, b), _ = cv2.minAreaRect(g.astype(np.float32))
        length = max(a, b)
        if self.d.dash_max_real_m < length <= self.d.long_dash_max_real_m:
            rows = ys - self.y0
            self._over_at.append((float(self.g_f[rows, xs].mean()), float(self.g_lat[rows, xs].mean())))
        return length <= max(self.d.dash_max_real_m, self.d.long_dash_max_real_m)

    def _on_track(self, q: _Dash) -> bool:
        """An oversize dash lying along the line tracked in the last frames."""
        c = self._last_dash_curve
        i = int(np.hypot(c[:, 0] - q.center[0], c[:, 1] - q.center[1]).argmin())
        if math.hypot(c[i, 0] - q.center[0], c[i, 1] - q.center[1]) > self.d.long_dash_track_m:
            return False
        way = _unit(c[min(i + 2, len(c) - 1)] - c[max(i - 2, 0)])
        return abs(float(way @ q.direction)) >= math.cos(math.radians(self.d.long_dash_turn_deg))

    def _end_to_end(self, a: _Dash, b: _Dash) -> bool:
        """``b`` goes on where ``a`` ends: a small gap in true metres, both lying along the way across."""
        ends = np.array([a.near_pt, a.far_pt, b.near_pt, b.far_pt])
        g, l, ok = self.lens.pixel_to_ground(*self.cam.project_ground(ends[:, 0], -ends[:, 1]))
        if not np.all(ok):
            return False
        p = np.stack([g, -np.asarray(l)], 1)
        gap = np.hypot(*(p[:2, None] - p[None, 2:]).transpose(2, 0, 1))
        i, j = np.unravel_index(int(gap.argmin()), gap.shape)
        if gap[i, j] > self.d.long_dash_gap_m:
            return False
        way = _unit((p[2] + p[3]) / 2 - (p[0] + p[1]) / 2)
        least = math.cos(math.radians(self.d.long_dash_turn_deg))
        return all(abs(float(_unit(p[k + 1] - p[k]) @ way)) >= least for k in (0, 2))

    def _line_piece(self, xs: np.ndarray, ys: np.ndarray) -> bool:
        """A thin, nearly level blob whose ends both run on as a fainter dark line: a piece of a far
        border line.  Seen from 4 cm up, the far border is a line 1-2 pixels high along the horizon,
        and its faintest stretches fall above the ink threshold, leaving dash-sized pieces with mat
        above and below (run 2026-12-27, fix1: the line jumped onto the far outer border at 42-45 s).
        A dash ends in white mat: across a gap (1.5 cm, ~12 px seen sideways at 0.4 m) the mat
        is back to >= 0.9 of its brightness within a few pixels."""
        d = self.d
        if int(ys.max()) - int(ys.min()) + 1 > d.piece_max_rows or getattr(self, "_v", None) is None:
            return False
        v, h, w = self._v, self._v.shape[0], self._v.shape[1]
        x0, x1 = int(xs.min()), int(xs.max())
        slope = float(np.polyfit(xs, ys, 1)[0]) if x1 > x0 else 0.0
        for end, step in ((x0, -1), (x1, 1)):
            y_end = float(ys[xs == end].mean())
            light = 0.0
            for k in range(2, d.piece_reach_px + 1):
                x = end + step * k
                if not 0 <= x < w:
                    break                                    # (beyond the picture: may go on)
                y = int(round(y_end + slope * step * k))
                col = v[max(0, y - 1):min(h, y + 2), x]
                if col.size:
                    light = max(light, float(col.min()))     # (the darkest of 3 rows: the line may drift)
            if light >= d.piece_rel_v * self._ref:
                return False                                 # mat at this end: a dash
        return True

    def _linked(self, a: _Dash, b: _Dash, gap: float) -> bool:
        """Dash centres close enough to be neighbours on the line (gap: in the simple model)."""
        d = self.d
        if gap < d.link_min_m:
            return False
        if id(a) in self._over or id(b) in self._over:
            return self._end_to_end(a, b)
        if gap <= d.link_max_m:
            return True
        ra, rb = self._real.get(id(a)), self._real.get(id(b))
        return ra is not None and rb is not None and math.hypot(ra[0] - rb[0], ra[1] - rb[1]) <= d.link_max_real_m

    def _behind_borders(self, dashes: List[_Dash], ink: np.ndarray) -> Set[int]:
        """Dashes (their ids) seen across a border line.  They may continue a line round a corner,
        but a line that starts there is another part of the track."""
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        long = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= self.d.border_min_px
        long[0] = False                                              # (label 0: everything but ink)
        if not long.any():
            return set()
        line = long[labels]
        first = np.where(line.any(0), line.shape[0] - 1 - line[::-1].argmax(0), -1) + self.y0
        hidden = set()
        for q in dashes:
            half = max(4, (q.y_bottom - q.y_top) // 2)
            x = int(self.cam.cx + self.cam.fx * q.center[1] / max(q.center[0], 0.05))
            span = first[max(0, x - half):x + half + 1]
            if len(span) and (span > q.y_bottom + 2).all():
                hidden.add(id(q))
        return hidden

    # ------------------------------------------------------------------ curve
    def _fit_curve(self, f, lat, w, n_groups, extend_m=0.0):
        """Smooth curve through the dash centres.  (A quadratic cannot follow this mat's
        tight 90 degree corners, and the centres are precise enough to need no regression.)"""
        ctr = np.array([q.center for q in self._chain])
        lead = _unit(ctr[0] - ctr[1]) * self.d.curve_lead_m          # a little towards the car
        path = np.vstack([ctr[0] + lead, ctr])
        for _ in range(2):                                           # Chaikin corner cutting
            a, b = path[:-1], path[1:]
            cut = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2)
            path = np.vstack([path[:1], cut, path[-1:]])
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        at = np.linspace(0.0, arc[-1], 32)
        curve = np.stack([np.interp(at, arc, path[:, 0]), np.interp(at, arc, path[:, 1])], 1)
        resid = float(np.sqrt(np.mean([np.hypot(*(curve - q).T).min() ** 2 for q in ctr])))
        # mean curvature from the start of the curve to the look-ahead point
        dist = np.hypot(curve[:, 0], curve[:, 1])
        il = int(np.argmax(dist >= self.cfg.lookahead_m)) if dist.max() >= self.cfg.lookahead_m else 31
        il = max(il, 8)
        t0, t1 = curve[1] - curve[0], curve[il] - curve[il - 1]
        turn = math.atan2(t0[0] * t1[1] - t0[1] * t1[0], t0[0] * t1[0] + t0[1] * t1[1])
        k = float(np.clip(turn / max(at[il], 0.05), -self.cfg.max_curvature, self.cfg.max_curvature))
        return np.array([0.5 * k, 0.0, 0.0]), np.zeros(32), curve, resid   # (_estimate reads k from this)

    # ------------------------------------------------------------------ chain
    def _grow(self, first: _Dash, second: _Dash, dashes: List[_Dash],
              off_track: Dict[int, float]) -> List[_Dash]:
        d = self.d
        cos_max = math.cos(math.radians(d.link_max_turn_deg))
        chain = [first, second]
        while True:
            end = chain[-1].center
            heading = _unit(end - chain[-2].center)
            best, best_cost = None, None
            for cand in dashes:
                if any(cand is q for q in chain):
                    continue
                vec = cand.center - end
                gap = math.hypot(vec[0], vec[1])
                if not self._linked(chain[-1], cand, gap):
                    continue
                cos = (vec[0] * heading[0] + vec[1] * heading[1]) / gap
                cost = (gap * (1.0 + d.link_turn_cost * (1.0 - cos))
                        + d.link_track_cost * off_track[id(cand)])
                if cos >= cos_max and (best is None or cost < best_cost):
                    best, best_cost = cand, cost
            if best is None:
                return chain
            chain.append(best)

    def _track_distance(self, q: _Dash) -> float:
        """Distance (m) of a dash from the last tracked curve."""
        c = self._last_dash_curve
        return float(np.hypot(c[:, 0] - q.center[0], c[:, 1] - q.center[1]).min())

    def _best_chain(self, dashes: List[_Dash], anchor_x: float) -> Tuple[List[_Dash], bool]:
        d = self.d
        tracking = self._last_dash_curve is not None and self._dash_miss < self.cfg.hold_frames
        gate = d.gate_m + d.gate_growth_m * self._dash_miss
        order = sorted(dashes, key=lambda q: float(np.hypot(*q.center)))
        off_track = {id(q): min(self._track_distance(q), d.gate_m) if tracking else 0.0 for q in order}

        def start_distance(chain: List[_Dash]) -> float:
            return 0.5 * (self._track_distance(chain[0]) + self._track_distance(chain[1]))

        best: List[_Dash] = []
        best_score = -1e9
        for i, a in enumerate(order[:5]):
            dist_a = float(np.hypot(*a.center))
            if dist_a > d.start_max_dist_m:
                break
            if id(a) in self._long:
                continue                                      # (never the start of a line)
            if id(a) in self._hidden and not (tracking and off_track[id(a)] < 0.5 * d.gate_m):
                continue
            for b in order[i + 1:]:
                gap = float(np.hypot(*(b.center - a.center)))
                if not self._linked(a, b, gap):
                    continue
                chain = self._fit_part(self._grow(a, b, order, off_track))
                if len(chain) < 2:                            # (cut down to one dash: no line)
                    continue
                # many dashes, starting close to the car, continuing the recent line
                score = min(len(chain), 5) - 6.0 * dist_a
                if tracking:
                    score -= 6.0 * max(0.0, start_distance(chain) - 0.5 * d.gate_m)
                if score > best_score:
                    best, best_score = chain, score
        if not best:
            return [], False
        if tracking:
            ok = start_distance(best) <= gate
        else:
            ok = len(best) >= d.cold_start_dashes
        if ok:
            self._pending = 0
            self._chain = best
            return best, False
        self._pending += 1
        if self._pending >= d.gate_confirm_frames:
            self._pending = 0
            self._chain = best
            return best, False
        return [], False
