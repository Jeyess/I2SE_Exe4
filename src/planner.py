"""Path planning for a car with a real size (white mat with black lines).

The camera sits at the nose, but the car turns about its rear axle, and it is about a third as
wide as the lane.  Steering the camera along the dashes therefore drags the rear wheels over the
inside line.  Two small classes fix that; all coordinates are (forward, right) in metres:

* ``LocalMap`` remembers the last dashes and border points around the car, including those that
  have already passed below the camera, and measures the car's real motion from the dashes.
* ``PathPlanner`` tries many paths of three arcs, moves the whole body outline along each one
  (after the car's response delay) and picks the one that keeps the body clear of the borders and
  the rear axle near the dashes.  The car turns wider than the tightest corners, so the best path
  often swings out before a corner; that follows from the costs, there is no special case for it.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.config import PlannerConfig, VehicleConfig

NO_POINTS = np.zeros((0, 2))


def rotate(points: np.ndarray, yaw: float) -> np.ndarray:
    """Turns (forward, right) points to the right by ``yaw``."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([points[..., 0] * c - points[..., 1] * s, points[..., 0] * s + points[..., 1] * c], -1)


class LocalMap:
    """Dashes (in driving order) and border points in a fixed frame, plus the rear-axle pose in it."""

    def __init__(self, cfg: PlannerConfig, vehicle: VehicleConfig):
        self.c, self.lens, self.vehicle = cfg, np.array([vehicle.axle_to_camera_m, 0.0]), vehicle
        self.reset()

    def reset(self) -> None:
        self.pos, self.yaw = np.zeros(2), 0.0
        self.v = self.c.min_speed_mps        # measured speed (m/s) and turn rate (rad/s, + = right)
        self.v_safe = self.v                 # for stopping: unseen, the last measured speed only fades away
        self.lag = 0.0                       # unseen, how much further the car may be than the map says (m)
        self.yaw_rate = 0.0
        self.path, self.borders, self.edges = NO_POINTS, NO_POINTS, NO_POINTS
        self.further = NO_POINTS             # known dashes beyond the path's end, not seen in the last frames ...
        self._further_t = np.zeros(0)        # ... and when they were last seen
        self._ages = {}                      # (time, distance driven) of every border / edge point
        self._driven = 0.0                   # distance driven so far (m)
        self.seen = False                    # dashes of the followed line in this frame
        self.lost_s = 0.0                    # time since that was last true
        self._drive, self._gain = 0.0, None  # recent throttle above standstill; speed per throttle
        self._poses: deque = deque()         # (time, pos, yaw) of the last speed_window_s
        self._time = 0.0

    def to_car(self, points: np.ndarray) -> np.ndarray:
        return rotate(points - self.pos, -self.yaw)

    def _to_map(self, points: np.ndarray) -> np.ndarray:
        return rotate(points + self.lens, self.yaw) + self.pos

    def update(self, dashes: np.ndarray, borders: np.ndarray, curvature: float, dt: float,
               chained: bool = True, edges: np.ndarray = NO_POINTS, throttle: Optional[float] = None) -> None:
        """One frame.  ``chained``: the dashes are a line in driving order, not just single finds.  ``curvature``: steering in effect, used only while no dash can be matched.
        ``throttle``: speed command in effect; tells how the speed changes while it cannot be measured."""
        c = self.c
        if throttle is not None:
            drive = max(throttle - c.standstill_speed, 0.0)
            self._drive += (drive - self._drive) * min(1.0, dt / c.speed_window_s)
            if not self.seen and self._gain is not None:
                self.v = float(np.clip(self._gain * self._drive, c.min_speed_mps, c.max_speed_mps))
        bench = None
        if not self.seen and abs(curvature) >= c.blind_turn_curvature and throttle is not None:
            x, y = zip(*c.lock_speeds)
            bench = float(np.interp(throttle, x, y))
            self.v = max(min(self.v, bench), c.min_speed_mps)
        # 1) expected motion since the last frame, 2) correction from the dashes seen again
        turn = self.yaw_rate * dt if self.seen else self.v * dt * curvature * float(self.vehicle.grip(curvature, self.v))
        self.pos = self.pos + self.v * dt * np.array([math.cos(self.yaw + turn / 2), math.sin(self.yaw + turn / 2)])
        self.yaw += turn
        self._driven += self.v * dt
        self.seen = len(dashes) > 0 and self._add_dashes(np.asarray(dashes, float), chained)
        self.lost_s = 0.0 if self.seen else self.lost_s + dt
        self.borders, self.edges = self._remember("borders", borders), self._remember("edges", edges)
        if len(self.path):                                    # forget what is far behind
            gone = np.hypot(*(self.path - self.pos).T) > c.map_radius_m
            self.path = self.path[int(np.argmin(gone)):] if not gone.all() else NO_POINTS
        self._time += dt
        self._poses.append((self._time, self.pos, self.yaw))
        while self._time - self._poses[0][0] > c.speed_window_s:
            self._poses.popleft()
        t0, p0, y0 = self._poses[0]
        if self.seen and self._time - t0 > 0.5 * c.speed_window_s:
            span = self._time - t0
            self.v = float(np.clip(np.hypot(*(self.pos - p0)) / span, c.min_speed_mps, c.max_speed_mps))
            self.yaw_rate = float(np.clip((self.yaw - y0) / span, -2.0, 2.0))
            self._gain = self.v / self._drive if self._drive > 5.0 else None
        # the blind guess (bench full-lock speeds) may be far below a car that came in fast: a stop
        # check taken at 7 cm/s let a car measured at 25 cm/s run over the end of the mat (run 12:39)
        self.v_safe = self.v if self.seen else max(self.v, self.v_safe - c.safe_decel * dt)
        # ... and a blind crawl taken at 2 cm/s really rolled ~10 cm/s at 68 % (the bench: 7) and crossed the
        # lane unseen: the stop check looks that much further ahead
        high = self.v_safe if bench is None else max(self.v_safe, bench)
        self.lag = 0.0 if self.seen else min(self.lag + (high - self.v) * dt, c.max_lag_m)

    def coast(self, step: float, curvature: float) -> None:
        """Moves the pose by dead reckoning only (``step`` < 0: backwards), e.g. while backing up
        with no view behind.  Afterwards the car stands: its speed is measured from scratch."""
        turn = step * curvature
        self.pos = self.pos + step * np.array([math.cos(self.yaw + turn / 2), math.sin(self.yaw + turn / 2)])
        self.yaw += turn
        self._driven += abs(step)
        self._poses.clear()
        self.v = self.v_safe = self.c.min_speed_mps
        self.lag = 0.0

    def _remember(self, name: str, points: np.ndarray) -> np.ndarray:
        """Adds near points and forgets old ones (their place gets wrong as the map drifts).  A crawling
        car keeps them for memory_m of driving even when that takes longer than memory_s."""
        near = points[np.hypot(points[:, 0], points[:, 1]) < self.c.border_range_m] if len(points) else NO_POINTS
        known = np.vstack([getattr(self, name), self._to_map(near)])
        ages = np.vstack([self._ages.get(name, np.zeros((0, 2))), np.tile([self._time, self._driven], (len(near), 1))])
        keep = (ages[:, 0] > self._time - self.c.memory_s) | (ages[:, 1] > self._driven - self.c.memory_m)
        self._ages[name] = ages[keep]
        return known[keep]

    def _add_dashes(self, seen: np.ndarray, chained: bool) -> bool:
        """Corrects the pose and extends the path; False if the dashes do not belong to it."""
        c = self.c
        if not len(self.path):
            if chained:
                self.path = self._to_map(seen)
            return chained
        matched = False
        for k in range(2):
            now = self._to_map(seen)
            gap = np.hypot(now[:, None, 0] - self.path[None, :, 0], now[:, None, 1] - self.path[None, :, 1])
            near, i = gap.argmin(1), np.arange(len(seen))
            ok = (gap[i, near] < c.match_m) & (gap.argmin(0)[near] == i)
            if not ok.any() and k == 0 and chained and len(seen) >= 2:
                # spinning at full lock the pose falls behind by a few cm within two frames (run 2026-12-22
                # 20:28): a chain that is the known line shifted as a whole is still the known line
                ok = (gap[i, near] < c.rematch_m) & (gap.argmin(0)[near] == i)
                shift = self.path[near[ok]] - now[ok]
                if ok.sum() < 2 or np.hypot(*(shift - shift.mean(0)).T).max() > c.match_m:
                    ok[:] = False
            if not ok.any():
                break
            matched = True
            # rigid motion that puts the dashes back on the remembered ones (near ones count most)
            a, b = now[ok], self.path[near[ok]]
            w = 1.0 / np.maximum(np.hypot(seen[ok, 0], seen[ok, 1]), 0.1) ** 2
            w /= w.sum()
            ca, cb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
            da, db = a - ca, b - cb
            turn = math.atan2(float((w * (da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0])).sum()),
                              float((w * (da * db).sum(1)).sum()))
            turn = float(np.clip(turn, -0.1, 0.1))
            self.pos = cb + rotate(self.pos - ca, turn)
            self.yaw += turn
        now = self._to_map(seen)
        if not chained:                                       # maybe the next dash after the known ones
            if len(self.path) > 1:                            # ... or, past a gap (a smudged dash), a row of
                d = self.path[-1] - self.path[-2]             # them further on, straight ahead
                beyond = now[(now - self.path[-1]) @ d > 0.5 * c.dash_gap_m * float(np.hypot(*d))]
                beyond = beyond[np.argsort(np.hypot(*(beyond - self.path[-1]).T))]
                if (len(beyond) and float(np.hypot(*(beyond[0] - self.path[-1]))) > 1.6 * c.dash_gap_m
                        and self._straight_on(beyond)):
                    self.path = np.vstack([self.path, beyond])
                    return True
            step = now - self.path[-1]
            gap = np.hypot(*step.T)
            i = int(gap.argmin())
            if len(self.path) > 1 and 0.5 * c.dash_gap_m < gap[i] < 1.6 * c.dash_gap_m:
                last = self.path[-1] - self.path[-2]
                if step[i] @ last > 0.5 * gap[i] * np.hypot(*last):
                    self.path = np.vstack([self.path, now[i]])
                    matched = True
            return matched
        gap = np.hypot(now[:, None, 0] - self.path[None, :, 0], now[:, None, 1] - self.path[None, :, 1])
        j = int(gap[0].argmin())
        if gap[0, j] < c.match_m:                             # same dash again: average, renew the rest
            near = gap.argmin(1)
            same = gap[np.arange(len(seen)), near] < c.match_m
            now[same] += c.map_keep * (self.path[near[same]] - now[same])
            self._renew(j, now)
        elif (j := self._known_from(now, gap)) is not None:   # a dash hidden so far, in front of known ones
            self._renew(j, now)
        elif gap[0, -1] < 2.5 * c.dash_gap_m or self._goes_on(now):   # first dash follows the last known one
            self.path = np.vstack([self.path, now])
        elif self.lost_s > c.relock_s:                        # really lost: start again
            self.path = now
            self.further, self._further_t = NO_POINTS, np.zeros(0)
            self._poses.clear()
        else:                                                 # another line
            return False
        return True

    def _renew(self, j: int, now: np.ndarray) -> None:
        """The path from its ``j``-th dash on becomes ``now``; known dashes further on are kept apart."""
        c = self.c
        old = np.vstack([self.path[j:], self.further])
        t = np.concatenate([np.full(len(self.path) - j, self._time), self._further_t])
        self.path = np.vstack([self.path[:j], now])
        way = now[-1] - self.path[-2] if len(self.path) > 1 else np.zeros(2)
        new = np.hypot(old[:, None, 0] - now[None, :, 0], old[:, None, 1] - now[None, :, 1]).min(1) > c.match_m
        keep = new & ((old - now[-1]) @ way > 0.0) & (t > self._time - c.keep_dashes_s)
        self.further, self._further_t = old[keep], t[keep]

    def known(self) -> np.ndarray:
        """The path and the known dashes further on, in driving order (map frame)."""
        return np.vstack([self.path, self.further]) if len(self.path) else self.path

    def _known_from(self, now: np.ndarray, gap: np.ndarray) -> Optional[int]:
        """The nearest dashes of the chain are new but at least two of the next ones are known, in order, and
        the new ones fill a gap before them: how many known dashes come before that gap, or None.  The start
        mark of the white mat hid a dash until the car was 15 cm from it; the chain that now began with it was
        refused as another line, although its other four dashes were the known ones, and the car stood on a
        clear straight (run 2026-12-28 19:28, 22.4 s).  Taking new dashes anywhere else too cost simulated laps clearance."""
        c, near = self.c, gap.argmin(1)
        same = np.flatnonzero(gap[np.arange(len(now)), near] < c.match_m)
        if len(same) < 2 or (np.diff(near[same]) <= 0).any():  # (a line that crosses it shares one dash only)
            return None
        s, j = int(same[0]), int(near[same[0]])
        if j == 0:
            return None
        d = self.path[j] - self.path[j - 1]
        wide = float(np.hypot(*d))
        d = d / max(wide, 1e-6)
        along, off = (now[:s] - self.path[j - 1]) @ d, (now[:s] - self.path[j - 1]) @ np.array([-d[1], d[0]])
        hidden = (wide > 1.6 * c.dash_gap_m and np.abs(off).max() < 0.5 * c.match_m
                  and along.min() > 0.5 * c.dash_gap_m and along.max() < wide - 0.5 * c.dash_gap_m)
        return j if hidden else None

    def _goes_on(self, now: np.ndarray) -> bool:
        """The first two of these dashes lie on the known line's continuation (where line() extends it): a
        few dashes went unseen (run 2026-12-23 17:48 lost 14 cm of them and drove half the run blind).  A
        line that crosses it meets it in one point only."""
        c = self.c
        if len(now) < 2 or len(self.path) < 2:
            return False
        far = np.arange(0.01, 2.0 * c.extend_m, 0.005)
        # (along the smoothed line, as line() does: the dash centres lie ~6 cm apart, more than half the
        # bend window, so on them its middle fell on the last dash and the bend came out as nonsense; after
        # the start mark's gap a car 1-2 cm from the line missed its own line by 18-24 cm and drove blind)
        ext = self._bend_on(self._smooth(self.path), far)
        off = np.hypot(now[:2, None, 0] - ext[None, :, 0], now[:2, None, 1] - ext[None, :, 1]).min(1)
        return bool((off < c.match_m).all()) or self._straight_on(now)

    def _straight_on(self, now: np.ndarray) -> bool:
        """The first three of these dashes (map frame, driving order) lie in a row on the known line's own
        direction, beyond its last dash.  Just out of a corner the bend of the last few centimetres still
        turns hard, and a smudged dash (the start mark of the white mat, run 2026-12-27) left a 17 cm gap:
        the straight line beyond it was taken for another one and the car stood on the mark."""
        c, p = self.c, self.path
        if len(now) < 3 or len(p) < 2:
            return False
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        a = p[min(int(np.searchsorted(arc, arc[-1] - c.bend_window_m)), len(p) - 2)]
        d = (p[-1] - a) / max(float(np.hypot(*(p[-1] - a))), 1e-6)
        if ((now[:3] - p[-1]) @ d).min() <= 0.0:
            return False
        ray = p[-1] + np.arange(0.01, 2.0 * c.extend_m, 0.005)[:, None] * d
        off = np.hypot(now[:3, None, 0] - ray[None, :, 0], now[:3, None, 1] - ray[None, :, 1]).min(1)
        return bool((off < c.match_m).all())

    def line(self) -> np.ndarray:
        """The dashes as a smooth line in the car's frame.  Extended straight behind the car and, ahead,
        along the bend of its last few centimetres: dashes that leave the picture on the way into a
        corner do not turn into a straight line."""
        p = self.to_car(self.path)
        if len(p) < 2:
            return p
        p = self._smooth(p)
        head, tail = p[0] - p[min(4, len(p) - 1)], p[-1] - p[-min(4, len(p))]
        far = np.linspace(0.02, self.c.extend_m, 12)
        return np.vstack([p[0] + far[::-1, None] * head / max(np.hypot(*head), 1e-6), p, self._bend_on(p, far)])

    @staticmethod
    def _smooth(p: np.ndarray) -> np.ndarray:
        """Corner cutting, as in the detector."""
        for _ in range(2):
            a, b = p[:-1], p[1:]
            p = np.vstack([p[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2), p[-1:]])
        return p

    def _bend_on(self, p: np.ndarray, far: np.ndarray) -> np.ndarray:
        """Points ``far`` beyond the end of ``p``, on the arc that its last ``bend_window_m`` follow."""
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        a = p[np.searchsorted(arc, arc[-1] - self.c.bend_window_m)]
        m = p[np.searchsorted(arc, arc[-1] - 0.5 * self.c.bend_window_m)]
        h1, h2 = math.atan2(*(m - a)[::-1]), math.atan2(*(p[-1] - m)[::-1])
        k = ((h2 - h1 + math.pi) % (2 * math.pi) - math.pi) / max(0.5 * min(self.c.bend_window_m, arc[-1]), 1e-3)
        k = float(np.clip(k, -self.c.max_bend, self.c.max_bend))
        h = h2 + k * far
        step = np.diff(np.concatenate([[0.0], far]))
        return p[-1] + np.cumsum(np.stack([np.cos(h - 0.5 * k * step), np.sin(h - 0.5 * k * step)], 1) * step[:, None], 0)


@dataclass
class Plan:
    steer: float                             # -1 (full left) .. +1 (full right)
    clearance_m: float                       # smallest distance body - border on the chosen path
    edge_m: float                            # smallest distance body - end of the mat on its first part
    demand: float                            # sharpest curvature of the line ahead, share of full lock
    far_demand: float = 0.0                  # the same up to exit_ahead_m
    look_demand: float = 0.0                 # the same up to look_ahead_m: corners still far ahead
    ahead_m: float = 1.0                     # how far ahead real dashes are known
    angle: float = 0.0                       # rad between the car and the line just ahead (+ = line to the right)
    blocked: bool = False                    # even this path brings the body onto the mat's edge before a
                                             # stop sent now could hold the car
    over_m: float = 1.0                      # least clearance (lane / border, < 0: over the line) of the body
                                             # on the way it covers before a stop sent now holds the car
    now_m: float = 1.0                       # ... of the body where it stands


class PathPlanner:
    def __init__(self, cfg: PlannerConfig, vehicle: VehicleConfig):
        self.c, self.vehicle = cfg, vehicle
        self.map = LocalMap(cfg, vehicle)
        self.outline = vehicle.outline()
        # candidate paths: every combination of one curvature per segment.  The same steps to both
        # sides (no pull on straights), then whatever the stronger side can do beyond that.
        left, right = vehicle.left_lock_curvature, vehicle.right_lock_curvature
        both, best = min(left, right), max(left, right) * (1.0 if right > left else -1.0)
        extra = [] if left == right else [0.5 * (math.copysign(both, best) + best), best]
        first = np.concatenate([both * np.linspace(-1.0, 1.0, 9), extra])
        rest = np.concatenate([both * np.linspace(-1.0, 1.0, 5), extra[1:]])
        self.fan = np.stack(np.meshgrid(first, rest, rest, indexing="ij"), -1).reshape(-1, 3)
        self._locks = (-left, right)                 # a whole path at full lock is one of the fan
        self._lock_edge, self._lock_free, self._lock_over = {}, {}, {}
        # the outline every 5 mm: its 12 corner and side points alone let a line slip between them
        lo, hi = self.outline.min(0), self.outline.max(0)
        f = np.linspace(lo[0], hi[0], int((hi[0] - lo[0]) / 0.005) + 2)
        r = np.linspace(lo[1], hi[1], int((hi[1] - lo[1]) / 0.005) + 2)
        self.rim = np.vstack([np.stack([f, np.full_like(f, lo[1])], 1), np.stack([f, np.full_like(f, hi[1])], 1),
                              np.stack([np.full_like(r, lo[0]), r], 1), np.stack([np.full_like(r, hi[0]), r], 1)])
        self.reset()

    def reset(self) -> None:
        self.map.reset()
        self.steer = 0.0
        self._sent: deque = deque()          # (duration, steer, speed) the car has not reacted to yet

    def in_effect(self) -> float:
        """Curvature the car is showing now, i.e. from the command one response delay ago."""
        return float(self.vehicle.curvature(self.steer_in_effect()))

    def steer_in_effect(self) -> float:
        """Steering (-1..1) the car is showing now, i.e. from the command one response delay ago."""
        return self._sent[0][1] if self._sent else self.steer

    def throttle_in_effect(self) -> Optional[float]:
        return self._sent[0][2] if self._sent else None

    def note_command(self, steer: float, dt: float, speed: float = 0.0) -> None:
        """Call once per frame with what is really sent."""
        self.steer = steer
        self._sent.append((dt, steer, speed))
        while sum(s[0] for s in self._sent) > self.c.response_delay_s + 1e-9:
            self._sent.popleft()

    # ------------------------------------------------------------------ paths
    def _start(self):
        """Rear axle at the moment a command sent now starts to act."""
        return self._delay_poses()[-1]

    def _delay_poses(self) -> list:
        """Rear axle now and after each command already sent, up to the moment a command sent now acts."""
        x = y = yaw = 0.0
        poses = [(x, y, yaw)]
        # frames sent as a stop (or backwards) do not carry the car on: a braked car taken 0.44 s on at its
        # last speed (9 cm) was planned past the end of the mat and stood for good (run 2026-12-23 10:53)
        for d, u, speed in self._sent:
            step = self.map.v * d if speed > 0.0 else 0.0
            k = float(self.vehicle.curvature(u))
            turn = step * k * float(self.vehicle.grip(k, self.map.v))
            x, y, yaw = x + step * math.cos(yaw + turn / 2), y + step * math.sin(yaw + turn / 2), yaw + turn
            poses.append((x, y, yaw))
        return poses

    def _paths(self, start):
        """Rear-axle positions and headings, (n paths, n steps) each."""
        n = len(self.fan)
        x, y, a = (np.full(n, q) for q in start)
        # as fast as the car may be, it turns less than the wheels say (it slides wide)
        fan = self.fan * self.vehicle.grip(self.fan, max(self.map.v, self.map.v_safe))
        out = []
        for j, length in enumerate(self.c.segments_m):
            h = length / self.c.steps
            for _ in range(self.c.steps):
                turn = h * fan[:, j]
                x, y, a = x + h * np.cos(a + turn / 2), y + h * np.sin(a + turn / 2), a + turn
                out.append((x, y, a))
        return np.array(out).transpose(1, 2, 0)

    # -------------------------------------------------------------- clearance
    def _grids(self, line: np.ndarray, borders: np.ndarray, blind: bool = False):
        """Distance to the line and free distance for a body point, on a grid around the car."""
        c = self.c
        size = (int(0.8 / c.cell_m), int(0.8 / c.cell_m))
        off = self._off(line, size)
        free = c.half_lane_m - off
        known = self.map.to_car(self.map.known() if self.map.seen else self.map.path)
        if len(borders) and len(known) > 1:
            # bits of thick dashes: on the dashes seen (not on the line's guessed continuation, which may cut
            # across a corner's border), unlike a border that crosses them
            band = ((self._look_up(self._off(known, size), borders[:, 0], borders[:, 1]) < c.border_off_line_m)
                    & (borders[:, 0] > -0.1))                # (behind the car the remembered dashes drift)
            rest = self._distance(borders[~band], size)
            if rest is not None:
                band &= self._look_up(rest, borders[:, 0], borders[:, 1]) > c.border_off_line_m + 0.005
            borders = borders[~band]
        near = self._distance(borders, size)
        if near is not None:
            free = np.where(free > 0.0, np.minimum(free, near), free)
            if blind and c.centre_from_borders:              # without dashes: half a lane from a border line
                off = np.minimum(off, np.abs(near - c.half_lane_m))
        edge = self._distance(self.map.to_car(self.map.edges), size, c.edge_votes)
        return off, free, edge

    def _off(self, line: np.ndarray, size) -> np.ndarray:
        """Distance to the polyline ``line`` on the grid."""
        c = self.c
        px = (np.stack([line[:, 1] + 0.4, line[:, 0] + 0.2], 1) / c.cell_m * 16).round().astype(np.int32)
        canvas = np.full(size, 255, np.uint8)
        cv2.polylines(canvas, [px], False, 0, 1, cv2.LINE_8, 4)
        return cv2.distanceTransform(canvas, cv2.DIST_L2, 5) * c.cell_m

    def _distance(self, points: np.ndarray, size, votes: int = 1) -> Optional[np.ndarray]:
        """Distance to the nearest of ``points`` on the grid, or None if there is none on it.
        With ``votes`` only places count that have at least so many points within ~1 cm."""
        c = self.c
        row, col = ((points[:, 0] + 0.2) / c.cell_m).astype(int), ((points[:, 1] + 0.4) / c.cell_m).astype(int)
        ok = (row >= 0) & (row < size[0]) & (col >= 0) & (col < size[1])
        if votes > 1 and ok.any():
            count = np.zeros(size, np.float32)
            np.add.at(count, (row[ok], col[ok]), 1.0)
            count = cv2.boxFilter(count, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
            ok[ok] = count[row[ok], col[ok]] >= votes
        if not ok.any():
            return None
        canvas = np.full(size, 255, np.uint8)
        canvas[row[ok], col[ok]] = 0
        return cv2.distanceTransform(canvas, cv2.DIST_L2, 5) * c.cell_m

    def _look_up(self, grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c = self.c
        row = np.clip((x + 0.2) / c.cell_m, 0, grid.shape[0] - 1).astype(int)
        col = np.clip((y + 0.4) / c.cell_m, 0, grid.shape[1] - 1).astype(int)
        return grid[row, col]

    def plan(self) -> Optional[Plan]:
        """Best steering for the present map, or None without a line."""
        c = self.c
        line = self.map.line()
        if len(line) < 2:
            return None
        off, free, edge = self._grids(line, self.map.to_car(self.map.borders), not self.map.seen)
        poses = self._delay_poses()
        x, y, a = self._paths(poses[-1])
        ca, sa = np.cos(a)[..., None], np.sin(a)[..., None]
        fwd, right = self.outline.T
        body = x[..., None] + fwd * ca - right * sa, y[..., None] + fwd * sa + right * ca
        clear = self._look_up(free, *body).min(-1)
        tight = np.maximum(1.0 - clear / self.vehicle.buffer_m, 0.0)
        end = np.stack([x[:, -1], y[:, -1]], 1)
        i = np.hypot(end[:, None, 0] - line[None, :, 0], end[:, None, 1] - line[None, :, 1]).argmin(1)
        i = np.clip(i, 1, len(line) - 1)
        t = line[i] - line[i - 1]
        angle = (a[:, -1] - np.arctan2(t[:, 1], t[:, 0]) + math.pi) % (2 * math.pi) - math.pi
        cost = (c.centre_weight * (self._look_up(off, x, y) / c.half_lane_m) ** 2
                + c.border_weight * tight ** 2 + c.outside_weight * np.maximum(-clear, 0.0) / self.vehicle.buffer_m).mean(1)
        cost += c.angle_weight * angle ** 2 + c.change_weight * ((self.fan[:, 0] - float(self.vehicle.curvature(self.steer)))
                                                                  / self.vehicle.left_lock_curvature) ** 2
        to_edge = np.full(clear.shape, 1.0)
        if edge is not None:
            to_edge = self._look_up(edge, *body).min(-1)
            cost += c.edge_weight * (np.maximum(1.0 - to_edge / c.edge_gap_m, 0.0) ** 2).mean(1)
        along = np.cumsum(np.repeat(c.segments_m, c.steps)) / c.steps - 1e-9
        self._lock_edge = {k: float(to_edge[np.all(self.fan == k, 1)][0, along <= c.stop_reach_m].min())
                           for k in self._locks}
        free_path = self._wall_free(edge, poses, x, y, a, along)
        self._lock_free = {k: bool(free_path[np.all(self.fan == k, 1)][0]) for k in self._locks}
        best = int(cost.argmin())
        k_stop = max(int(np.searchsorted(along, self._stop_reach())), 1)
        on_way = self._body_min(free, *np.array(poses).T)
        now = float(on_way[0])
        self._lock_over = {k: float(min(on_way.min(), clear[np.all(self.fan == k, 1)][0, :k_stop].min())) for k in self._locks}
        w = np.exp(-(cost - cost[best]) / c.softness)
        k = float((w * self.fan[:, 0]).sum() / w.sum())
        return Plan(steer=k / abs(float(self.vehicle.curvature(math.copysign(1.0, k)))),
                    clearance_m=float(clear[best].min()),
                    edge_m=float(to_edge[best, along <= c.stop_reach_m].min()), blocked=not free_path[best],
                    over_m=float(min(on_way.min(), clear[best, :k_stop].min())), now_m=now,
                    demand=self._demand(line), far_demand=self._demand(line, c.exit_ahead_m),
                    look_demand=self._demand(line, c.look_ahead_m),
                    **self._outlook(line))

    def _wall_free(self, wall, poses, x, y, a, along) -> np.ndarray:
        """Per path: the body keeps wall_gap_m from the mat's edge on the way the car covers before a
        stop sent now holds it (the response delay, then the stop reach), or at least comes no closer
        to it if already that close.  Unknown ground counts as free."""
        c = self.c
        if wall is None:
            return np.ones(len(self.fan), bool)
        lowest = lambda px, py, pa: self._body_min(wall, px, py, pa)
        now = float(lowest(*(np.array([q]) for q in poses[0]))[0])
        on_way = float(lowest(*np.array(poses).T).min())
        k = max(int(np.searchsorted(along, self._stop_reach())), 1)
        ahead = lowest(x[:, :k], y[:, :k], a[:, :k]).min(1)
        return np.minimum(ahead, on_way) >= min(c.wall_gap_m, now - 0.002)

    def _stop_reach(self) -> float:
        """How far beyond the start of a path (after the response delay) the car may still roll after a
        stop sent now: a little, its coasting at the speed it may have, what the delay adds at that
        speed, and how much further it may be than the map says."""
        c, v = self.c, self.map.v
        v_safe = max(self.map.v_safe, v)
        return c.wall_reach_m + v_safe * c.wall_coast_s + (v_safe - v) * c.response_delay_s + self.map.lag

    def _body_min(self, grid, px, py, pa) -> np.ndarray:
        """Least grid value under the body outline (every 5 mm) for each pose (..., poses)."""
        fwd, right = self.rim.T
        ca, sa = np.cos(pa)[..., None], np.sin(pa)[..., None]
        return self._look_up(grid, px[..., None] + fwd * ca - right * sa, py[..., None] + fwd * sa + right * ca).min(-1)

    def near_line(self, points) -> float:
        """Closest distance (m) of any of these points (car frame) to the remembered line; inf without either."""
        line = self.map.line()
        if len(points) == 0 or len(line) < 2:
            return float("inf")
        pts = np.asarray(points, float)
        return float(np.hypot(pts[:, None, 0] - line[None, :, 0], pts[:, None, 1] - line[None, :, 1]).min())

    def line_side(self, reach: float) -> float:
        """Sideways offset (+ = right) of the line ``reach`` along it from its point nearest the car; 0 without one."""
        line = self.map.line()
        if len(line) < 2:
            return 0.0
        i = int(np.hypot(*line.T).argmin())
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line[i:], axis=0).T))])
        return float(line[i + min(int(np.searchsorted(arc, reach)), len(arc) - 1), 1])

    def lock_free(self, side: int) -> bool:
        """From the last plan(): the path at full lock to one side (-1 left, +1 right) keeps clear of the walls."""
        return self._lock_free.get(self._locks[side > 0], True)

    def lock_over(self, side: int) -> float:
        """From the last plan(): Plan.over_m for the path at full lock to one side (-1 left, +1 right)."""
        return self._lock_over.get(self._locks[side > 0], 1.0)

    def lock_edge(self, side: int) -> float:
        """From the last plan(): closest the body comes to the mat's edge within stop_reach_m on
        the path at full lock to one side (-1 left, +1 right); 1 m without a known edge."""
        return self._lock_edge.get(self._locks[side > 0], 1.0)

    def room(self, curvature: float, reach: float, backwards: bool = False, gap: float = 0.0,
             border_gap: Optional[float] = None) -> float:
        """How far the car can go on one arc (up to ``reach``) before its body comes closer than
        ``gap`` to a remembered point of the mat's edge, or ``border_gap`` to one of a border line
        (default, or < 0: border lines do not count).  Unknown ground counts as free."""
        border_gap = -1.0 if border_gap is None else border_gap
        edges = self.map.to_car(self.map.edges)
        borders = self.map.to_car(self.map.borders) if border_gap >= 0.0 else NO_POINTS
        gaps = np.concatenate([np.full(len(edges), gap), np.full(len(borders), border_gap)])
        edges = np.vstack([edges, borders])
        keep = np.hypot(edges[:, 0], edges[:, 1]) < reach + gaps + 0.1
        edges, gaps = edges[keep], gaps[keep]
        if not len(edges):
            return reach
        outline = self.rim                                    # corners alone seem to come closer while sliding past
        sign = -1.0 if backwards else 1.0
        s = np.arange(1, int(reach / 0.005) + 1) * 0.005
        a = sign * s * curvature
        if abs(curvature) > 1e-6:
            x, y = np.sin(a) / curvature, (1.0 - np.cos(a)) / curvature
        else:
            x, y = sign * s, np.zeros_like(s)
        fwd, right = outline.T
        bx = x[:, None] + fwd * np.cos(a)[:, None] - right * np.sin(a)[:, None]
        by = y[:, None] + fwd * np.sin(a)[:, None] + right * np.cos(a)[:, None]
        body = np.stack([bx.ravel(), by.ravel()], 1)
        near = np.hypot(body[:, None, 0] - edges[None, :, 0], body[:, None, 1] - edges[None, :, 1])
        near = near.reshape(len(s), len(fwd), -1).min(1)                 # (step, edge point)
        # an edge point already closer than gap only counts once the body comes closer still (moving away)
        now = np.hypot(*(outline[:, None, :] - edges[None, :, :]).transpose(2, 0, 1)).min(0)
        bad = np.flatnonzero((near < np.minimum(gaps, now - 0.002)).any(1))
        return float(s[bad[0] - 1]) if len(bad) and bad[0] > 0 else 0.0 if len(bad) else reach

    def _outlook(self, line: np.ndarray) -> dict:
        """How far real dashes reach ahead, and the angle of the line a little ahead of the car."""
        known = self.map.to_car(self.map.path)
        ahead = float(np.hypot(*known[known[:, 0] > 0.0].T).max(initial=0.0)) if len(known) else 0.0
        front = line[line[:, 0] > 0.0]
        if len(front) < 2:
            return dict(ahead_m=ahead)
        j = int(np.argmin(np.abs(np.hypot(front[:, 0], front[:, 1]) - self.c.align_at_m)))
        d = front[min(j + 2, len(front) - 1)] - front[max(j - 2, 0)]
        return dict(ahead_m=ahead, angle=float(math.atan2(d[1], d[0])))

    def _demand(self, line: np.ndarray, reach: Optional[float] = None) -> float:
        """Sharpest curvature of the line up to ``reach`` (default: the braking distance), as a share of full lock."""
        if reach is None:
            reach = self.c.brake_ahead_m + self.c.brake_ahead_s * max(self.map.v - 0.15, 0.0)
        ahead = line[(line[:, 0] > 0.0) & (np.hypot(line[:, 0], line[:, 1]) < reach)]
        if len(ahead) < 3:
            return 0.0
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ahead, axis=0).T))])
        at = np.arange(0.0, arc[-1], 0.01)
        w = 5                                                 # direction from 5 cm chords
        if len(at) < 2 * w + 1:
            return 0.0
        p = np.stack([np.interp(at, arc, ahead[:, j]) for j in (0, 1)], 1)
        d = p[w:] - p[:-w]
        ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        k = (ang[w:] - ang[:-w]) / (w * 0.01)
        k = k[np.abs(k).argmax()]
        return float(min(k / self.vehicle.curvature(math.copysign(1.0, k)), 1.0))
