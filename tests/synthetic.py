"""Synthetic FPV frames of a road seen by the configured camera (no simulator needed)."""

from __future__ import annotations

import math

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


def real_mat_track(name: str = "lab_mat"):
    """A real mat (photo from above): true dashes, borders and corner shapes.  ``lab_mat``: the S-shaped
    mat "#1" (13 cm lane); ``white_mat_60x160``: the 60 x 160 cm white mat (12.1 cm lane, corners of
    12-17 cm radius, tighter than the car's full lock), driven clockwise."""
    import json
    from pathlib import Path

    from sim.tracks import Track, _resample_closed, _smooth_closed

    data = Path(__file__).parent / "data"
    info = json.loads((data / f"{name}.json").read_text(encoding="utf-8"))
    texture = cv2.imread(str(data / f"{name}.jpg"))
    h, w = texture.shape[:2]
    ppm = info["px_per_m"]

    def world(px):
        px = np.asarray(px, float)
        return np.stack([px[:, 0], h - px[:, 1]], 1) / ppm
    line = _resample_closed(_smooth_closed(_resample_closed(world(info["dashes"]), 0.002), 5.0), 0.002)
    return Track("real", (w / ppm, h / ppm), line, info.get("lane_m", 0.13), 0.002, texture, ppm,
                 borders=(world(info["outer_border"]), world(info["inner_border"])))


MAT_SCALE = 0.13 / 0.30     # the layouts below are drawn with a 0.30 m lane, the real one is 13 cm wide


def hairpin_points(r1=0.065, r2=0.25, gap=0.9):
    """Centre line (m) of a teardrop driven anticlockwise: a hairpin of radius r1 (the lanes on both
    sides share one border line, as on the pink mat), two straights and a wide turn of radius r2."""
    phi = math.asin((r2 - r1) / gap)
    c1, c2 = np.array([0.30, 0.40]), np.array([0.30 + gap, 0.40])
    hair = np.linspace(math.pi / 2 + phi, 3 * math.pi / 2 - phi, 120)
    wide = np.linspace(-math.pi / 2 - phi, math.pi / 2 + phi, 160)
    arc = lambda c, r, a: c + r * np.stack([np.cos(a), np.sin(a)], 1)
    points = np.vstack([arc(c1, r1, hair), arc(c2, r2, wide)])[::-1]    # anticlockwise
    return points, (0.30 + gap + r2 + 0.20, 0.80)


def white_mat_track(name: str = "primary", seed: int = 0):
    """Simulator track in the real mat's look and size: white paper on a grey floor, solid black
    borders and short, slightly irregular black centre dashes.  "corners" is a rounded rectangle with
    13 cm corner radius; "square" has the real mat's tightest one, 9 cm, less than the car can steer."""
    from sim.tracks import Track, _resample_closed, make_track

    if name == "hairpin":                       # teardrop: the pink mat's 180 degree hairpin, 6.5 cm radius
        points, size = hairpin_points()
        points, size = points / MAT_SCALE, (size[0] / MAT_SCALE, size[1] / MAT_SCALE)
    elif name in ("corners", "square"):
        r = 0.30 if name == "corners" else 0.21
        a = np.linspace(0, np.pi / 2, 30)
        points = np.vstack([np.stack([cx + r * np.cos(a + k * np.pi / 2), cy + r * np.sin(a + k * np.pi / 2)], 1)
                            for k, (cx, cy) in enumerate([(2.68 - r, 1.68 - r), (0.32 + r, 1.68 - r),
                                                          (0.32 + r, 0.32 + r), (2.68 - r, 0.32 + r)])])
        size = (3.0, 2.0)
    else:
        base = make_track(name)
        points, size = base.center, base.size
    size = (size[0] * MAT_SCALE, size[1] * MAT_SCALE)
    track = Track(name, size, _resample_closed(points * MAT_SCALE, 0.002), 0.13, 0.002,
                  np.zeros((1, 1, 3), np.uint8), 923)
    rng = np.random.default_rng(seed)
    ppm, half = track.ppm, track.lane_width / 2
    tex = np.full((int(track.size[1] * ppm), int(track.size[0] * ppm), 3), (172, 168, 165), np.uint8)
    floor = np.full_like(tex, (110, 112, 108))                       # the mat ends 3.5 cm outside the outer line
    rings = [track.world_to_px(track.center + q * (half + 0.035) * track.normal).round().astype(np.int32) for q in (1, -1)]
    mat = np.zeros(tex.shape[:2], np.uint8)
    cv2.fillPoly(mat, [max(rings, key=lambda q: abs(cv2.contourArea(q)))], 1)
    tex = np.where(mat[..., None] > 0, tex, floor)
    for side in (half, -half):
        line = track.world_to_px(track.center + side * track.normal).round().astype(np.int32)
        cv2.polylines(tex, [line], True, (25, 25, 25), 5, cv2.LINE_AA)
    s = 0.0
    while s < track.length - 0.03:                                   # dashes ~2 cm long, every ~5 cm
        n = int((0.020 + rng.uniform(-0.003, 0.003)) / track.ds)
        i = int(s / track.ds)
        dash = track.center[i:i + n] + rng.uniform(-0.002, 0.002) * track.normal[i:i + n]
        cv2.polylines(tex, [track.world_to_px(dash).round().astype(np.int32)], False, (22, 22, 22),
                      int(0.007 * ppm), cv2.LINE_AA)
        s += 0.05 + rng.uniform(-0.004, 0.004)
    noise = rng.normal(0, 3, tex.shape).astype(np.int16)
    track.texture = np.clip(tex.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return track


def reverse(track):
    """The same track driven the other way round."""
    track.center = track.center[::-1].copy()
    track.__post_init__()
    return track


class MeasuredCar:
    """Simulator that answers like the real car did in the live run of 2026-12-21.

    0.44 s from a command to its visible effect, real speeds (12-14 cm/s straight on at 64 %, only
    ~5 cm/s at full lock, where the tyres scrub) and separate steering limits (1/m) left and right.
    Fast, it turns less than the wheels say (``VehicleConfig.left_grip`` / ``right_grip``, measured live).
    Full lock as measured on the pink mat (bench section 7, 2026-12-22: 64 % 4.5, 82 % 16.5, 86 % 22,
    91 % 24.5, 100 % 31 cm/s steady at a 15-16 cm radius, no loss of grip); 68-77 % is not measured
    and taken on the straight line between 64 and 82 %.  Straight on above 77 % is a guess."""

    SPEEDS = (0, 24, 40, 50, 54, 64, 68, 73, 77, 82, 86, 91, 100)
    STRAIGHT = (0, 0, 0.03, 0.055, 0.07, 0.13, 0.16, 0.22, 0.26, 0.30, 0.33, 0.37, 0.42)
    FULL_LOCK = (0, 0, 0.015, 0.022, 0.025, 0.045, 0.072, 0.105, 0.132, 0.165, 0.22, 0.245, 0.31)

    def __init__(self, track, cfg, left=7.4, right=7.4, pace=1.0, start=0.03, back_mps=0.023):
        import math

        from sim.fpv_sim import FPVSimulator

        sc = cfg.sim
        sc.wheelbase_m, sc.max_speed_mps, sc.accel_time_const_s, sc.steer_latency_s = 0.048, 1.0, 0.35, 0.0
        sc.max_steer_deg = math.degrees(math.atan(right * sc.wheelbase_m))
        sc.left_lock_share = math.atan(left * sc.wheelbase_m) / math.atan(right * sc.wheelbase_m)
        camera, cfg.camera = cfg.camera, cfg.vision.dark.lens
        self.sim, self.pace = FPVSimulator(track, cfg), pace
        self.vehicle = cfg.vehicle       # fast, it turns less than the wheels say (VehicleConfig.left_grip)
        self.back_mps = back_mps         # backing speed: 0x6C..0x72 at full lock on the pink mat, 2026-12-22
        cfg.camera = camera
        self.sim.reset(start)
        self.queue = [(50.0, 0.0)] * 11
        gray = cv2.cvtColor(track.texture, cv2.COLOR_BGR2GRAY)
        light = gray > 0.85 * np.median(gray)
        if light.mean() > 0.99:                  # mostly floor (the teardrop): its median is no mat
            light = gray > cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        mat = cv2.morphologyEx(light.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41)))
        self._mat = cv2.distanceTransform(mat, cv2.DIST_L2, 5) / track.ppm

    def step(self, wheel, speed):
        self.queue.append((wheel, speed))
        w, v = self.queue.pop(0)
        lock = min(max((abs(w - 50) / 50 - 0.15) / 0.6, 0.0), 1.0)
        real = (1 - lock) * np.interp(v, self.SPEEDS, self.STRAIGHT) + lock * np.interp(v, self.SPEEDS, self.FULL_LOCK)
        if v < 0.0:                      # backwards: as measured at full lock, whatever the throttle
            real = -self.back_mps
        else:                            # it slides wide when fast, as measured from the dashes live
            w = 50.0 + (w - 50.0) * float(self.vehicle.grip(w - 50.0, self.sim.state.v))
        self.sim.set_command(w, 100.0 * self.pace * real)
        self.sim.step(1 / 25)

    def edge_distance(self) -> float:
        """From the car body to the end of the mat (0 = over it)."""
        st, tr = self.sim.state, self.sim.track
        f, r = self.sim.cfg.vehicle.outline().T
        c, s = np.cos(st.yaw), np.sin(st.yaw)
        px = tr.world_to_px(np.stack([st.x + f * c + r * s, st.y + f * s - r * c], 1)).astype(int)
        h, w = self._mat.shape
        return float(self._mat[np.clip(px[:, 1], 0, h - 1), np.clip(px[:, 0], 0, w - 1)].min())
