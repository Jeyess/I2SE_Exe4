"""Procedural tabletop racing mats.

A track is a closed, smooth centre line (periodic Catmull-Rom spline through
a few control points) rendered onto a texture: dark asphalt, a dashed white
centre line, red-and-white curbs and a checkered start/finish line on a green
mat.  World frame: X to the right, Y up (metres), origin at the mat's
bottom-left corner.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Control points (metres) -- counter-clockwise loops on the mat.
TRACK_LAYOUTS: Dict[str, dict] = {
    # Rounded circuit with an S-bend on the back straight.
    "primary": dict(
        size=(3.2, 2.2),
        points=[(0.70, 0.40), (1.60, 0.38), (2.50, 0.42), (2.85, 0.75), (2.80, 1.35),
                (2.35, 1.75), (1.85, 1.50), (1.35, 1.62), (0.75, 1.80), (0.38, 1.40),
                (0.36, 0.75)],
    ),
    # Different layout (never used for tuning): long sweeper, hairpin-ish end, right-hand kink.
    "unseen": dict(
        size=(3.4, 2.4),
        points=[(0.55, 0.45), (1.35, 0.40), (1.95, 0.80), (2.55, 0.50), (3.00, 0.70),
                (3.05, 1.35), (2.70, 1.90), (2.05, 1.95), (1.45, 1.65), (0.90, 1.95),
                (0.40, 1.60), (0.35, 0.95)],
    ),
}

COLORS = dict(
    grass=(52, 112, 48), asphalt=(60, 60, 64), line=(235, 235, 235),
    curb_red=(45, 45, 200), curb_white=(235, 235, 235), floor=(118, 122, 125),
)


def _catmull_rom_closed(points: np.ndarray, samples_per_seg: int = 60) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(out)


def _smooth_closed(pts: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Periodic Gaussian smoothing -- removes curvature spikes at control points."""
    r = int(3 * sigma_samples)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    padded = np.vstack([pts[-r:], pts, pts[:r]])
    return np.stack([np.convolve(padded[:, i], k, mode="valid") for i in range(2)], axis=1)


def _resample_closed(pts: np.ndarray, ds: float) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(s[-1] / ds)
    si = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(si, s, closed[:, 0]), np.interp(si, s, closed[:, 1])], axis=1)


@dataclass
class Track:
    name: str
    size: Tuple[float, float]       # mat width, height (m)
    center: np.ndarray              # (N, 2) uniformly spaced centre line
    lane_width: float
    ds: float
    texture: np.ndarray             # BGR mat image
    ppm: int                        # texture pixels per metre
    borders: Optional[Tuple[np.ndarray, np.ndarray]] = None   # (outer, inner) polygons; None = parallel to the line

    def __post_init__(self):
        nxt = np.roll(self.center, -1, axis=0)
        prv = np.roll(self.center, 1, axis=0)
        tan = nxt - prv
        self.tangent = tan / np.linalg.norm(tan, axis=1, keepdims=True)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)  # left normal
        self.length = len(self.center) * self.ds
        heading = np.unwrap(np.arctan2(self.tangent[:, 1], self.tangent[:, 0]))
        dh = np.gradient(heading)
        self.curvature = dh / self.ds  # + = left turn

    def clearance_map(self) -> np.ndarray:
        """Distance (m) to the nearest border line for every texture pixel, negative outside the lane."""
        half = 0.5 * self.lane_width * self.normal
        rings = sorted((self.world_to_px(b).round().astype(np.int32)
                        for b in self.borders or (self.center + half, self.center - half)),
                       key=lambda r: -abs(cv2.contourArea(r)))
        road = np.zeros((int(round(self.size[1] * self.ppm)), int(round(self.size[0] * self.ppm))), np.uint8)
        cv2.fillPoly(road, [rings[0]], 1)
        cv2.fillPoly(road, [rings[1]], 0)
        return (cv2.distanceTransform(road, cv2.DIST_L2, 5)
                - cv2.distanceTransform(1 - road, cv2.DIST_L2, 5)) / self.ppm

    @property
    def min_radius(self) -> float:
        return float(1.0 / max(np.abs(self.curvature).max(), 1e-9))

    def world_to_px(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        return np.stack([xy[..., 0] * self.ppm, (self.size[1] - xy[..., 1]) * self.ppm], axis=-1)

    def pose_at(self, s: float, lateral: float = 0.0) -> Tuple[float, float, float]:
        i = int(round(s / self.ds)) % len(self.center)
        p = self.center[i] + lateral * self.normal[i]
        yaw = math.atan2(self.tangent[i, 1], self.tangent[i, 0])
        return float(p[0]), float(p[1]), yaw

    def min_separation(self, min_arc: float = 1.2) -> float:
        """Closest approach between parts of the centre line that are far apart along the track."""
        c = self.center[::4]
        d = np.linalg.norm(c[:, None] - c[None], axis=2)
        idx = np.arange(len(c)) * 4 * self.ds
        arc = np.abs(idx[:, None] - idx[None])
        arc = np.minimum(arc, self.length - arc)
        return float(d[arc > min_arc].min())


def _offset(track_c: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    return track_c + d * normal


def render_mat(center: np.ndarray, normal: np.ndarray, size, lane_width: float, ds: float,
               ppm: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = int(round(size[0] * ppm)), int(round(size[1] * ppm))

    def px(xy):
        return np.round(np.stack([xy[:, 0] * ppm, (size[1] - xy[:, 1]) * ppm], axis=1)).astype(np.int32)

    img = np.empty((h, w, 3), np.uint8)
    img[:] = COLORS["grass"]
    half = lane_width / 2.0
    curb = 0.03
    a = _offset(center, normal, half + curb)
    b = _offset(center, normal, -(half + curb))

    def area(p):
        return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))

    outer, inner = (a, b) if area(a) > area(b) else (b, a)
    # curbs = full band, asphalt band on top
    cv2.fillPoly(img, [px(outer)], COLORS["curb_white"], cv2.LINE_AA)
    cv2.fillPoly(img, [px(inner)], COLORS["grass"], cv2.LINE_AA)
    n = len(center)
    seg = max(1, int(round(0.05 / ds)))
    for side in (1, -1):
        e0 = _offset(center, normal, side * half)
        e1 = _offset(center, normal, side * (half + curb))
        for k, i in enumerate(range(0, n, seg)):
            if k % 2:
                continue
            j = min(i + seg, n)
            idx = list(range(i, j + 1))
            idx = [q % n for q in idx]
            quad = np.vstack([e0[idx], e1[idx][::-1]])
            cv2.fillPoly(img, [px(quad)], COLORS["curb_red"], cv2.LINE_AA)
    a2 = _offset(center, normal, half)
    b2 = _offset(center, normal, -half)
    outer2, inner2 = (a2, b2) if area(a2) > area(b2) else (b2, a2)
    asphalt_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(asphalt_mask, [px(outer2)], 255, cv2.LINE_AA)
    cv2.fillPoly(asphalt_mask, [px(inner2)], 0, cv2.LINE_AA)
    asphalt = np.empty_like(img)
    asphalt[:] = COLORS["asphalt"]
    m = asphalt_mask.astype(np.float32)[..., None] / 255.0
    img = (img * (1 - m) + asphalt * m).astype(np.uint8)

    # dashed centre line: 6 cm dash, 6 cm gap, 1.2 cm wide
    dash = int(round(0.06 / ds))
    thick = max(2, int(round(0.012 * ppm)))
    for i in range(0, n, 2 * dash):
        idx = [q % n for q in range(i, i + dash + 1)]
        cv2.polylines(img, [px(center[idx])], False, COLORS["line"], thick, cv2.LINE_AA)

    # checkered start/finish line at s = 0 (two rows of squares)
    sq = 0.03
    t0, n0 = (center[1] - center[-1]), normal[0]
    t0 = t0 / np.linalg.norm(t0)
    k = int(lane_width / sq)
    for row in range(2):
        for col in range(k):
            if (row + col) % 2:
                continue
            o = center[0] + n0 * (-half + col * sq) + t0 * (row * sq)
            quad = np.array([o, o + n0 * sq, o + n0 * sq + t0 * sq, o + t0 * sq])
            cv2.fillPoly(img, [px(quad)], (20, 20, 20), cv2.LINE_AA)
            # white partner square
            o2 = center[0] + n0 * (-half + col * sq) + t0 * ((1 - row) * sq)
            quad2 = np.array([o2, o2 + n0 * sq, o2 + n0 * sq + t0 * sq, o2 + t0 * sq])
            cv2.fillPoly(img, [px(quad2)], (235, 235, 235), cv2.LINE_AA)

    noise = rng.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_track(name: str = "primary", lane_width: float = 0.30, ppm: int = 400,
               image_path: Optional[str] = None,
               points: Optional[Sequence[Tuple[float, float]]] = None,
               size: Optional[Tuple[float, float]] = None) -> Track:
    """Build a named track (``primary`` / ``unseen``) or a custom one from control points.

    ``image_path`` optionally replaces the generated texture with your own mat
    photo (top-down, same physical ``size``); the centre line is still needed
    for lap counting and off-track detection.
    """
    if points is None:
        if name not in TRACK_LAYOUTS:
            raise ValueError(f"Unknown track '{name}'. Choose one of {list(TRACK_LAYOUTS)}")
        layout = TRACK_LAYOUTS[name]
        points, size = layout["points"], layout["size"]
    assert size is not None
    ds = 0.005
    center = _resample_closed(_catmull_rom_closed(np.asarray(points)), ds)
    center = _resample_closed(_smooth_closed(center, 0.15 / ds), ds)
    tmp = Track(name, tuple(size), center, lane_width, ds, np.zeros((1, 1, 3), np.uint8), ppm)
    if image_path:
        tex = cv2.imread(image_path)
        if tex is None:
            raise FileNotFoundError(image_path)
        tex = cv2.resize(tex, (int(size[0] * ppm), int(size[1] * ppm)))
    else:
        tex = render_mat(center, tmp.normal, size, lane_width, ds, ppm, seed=zlib.crc32(name.encode()) % 1000)
    tmp.texture = tex
    return tmp


def available_tracks() -> List[str]:
    return list(TRACK_LAYOUTS)
