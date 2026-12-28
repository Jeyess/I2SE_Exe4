"""Autonomous control: PID steering + dynamic speed, and car interfaces.

``AutonomousController.update(estimate, dt)`` turns a ``LaneEstimate`` into
``(wheel, speed)`` using the project-wide convention:

    wheel: 0..100 (50 straight, <50 left, >50 right)
    speed: 0..100 (forward only)

The same controller drives the simulator (``SimCarInterface``) and the real
"Tech FPV Car" (``RealCarInterface``), which uses the exact RTSP + UDP
protocol of ``starter/beginner_car_control.py``.
"""

from __future__ import annotations

import math
import socket
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from src.config import CarConfig, Config, ControllerConfig, PlannerConfig, VehicleConfig
from src.planner import PathPlanner
from src.vision import LaneEstimate

STOP_WHEEL, STOP_SPEED = 50.0, 0.0


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# =============================================================================
# PID steering + dynamic speed
# =============================================================================
class PID:
    """Textbook PID with output clamping and conditional-integration anti-windup."""

    def __init__(self, kp: float, ki: float, kd: float, out_limit: float = 1.0,
                 integral_limit: float = 1.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit = out_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error: Optional[float] = None

    def update(self, error: float, dt: float, feedforward: float = 0.0) -> float:
        dt = max(dt, 1e-3)
        deriv = 0.0 if self.prev_error is None else (error - self.prev_error) / dt
        self.prev_error = error
        unsat = self.kp * error + self.ki * self.integral + self.kd * deriv + feedforward
        out = clamp(unsat, -self.out_limit, self.out_limit)
        # anti-windup: only integrate when not pushing further into saturation
        if out == unsat or (unsat > 0) != (error > 0):
            self.integral = clamp(self.integral + error * dt, -self.integral_limit, self.integral_limit)
        return out


class AutonomousController:
    """Two ways to steer: estimates with ground points (white mat) go to the ``PathPlanner``, which
    knows the car's size; all others (asphalt) are steered by the PID with corner feed-forward."""

    def __init__(self, cfg: Optional[ControllerConfig] = None, vehicle: Optional[VehicleConfig] = None,
                 planner: Optional[PlannerConfig] = None):
        self.cfg = cfg or ControllerConfig()
        self.planner = PathPlanner(planner or PlannerConfig(), vehicle or VehicleConfig())
        c = self.cfg
        self.pid = PID(c.kp, c.ki, c.kd, out_limit=1.0, integral_limit=c.integral_limit)
        self.reset()

    def reset(self) -> None:
        self.pid.reset()
        self.planner.reset()
        self.push = 0.0              # 0..1: from the normal speed to scrub_speed (white mat)
        self.near_time = 0.0         # time the body has been about to touch a border line
        self.wheel, self.speed = STOP_WHEEL, STOP_SPEED
        self.lost_time = 0.0
        self.turn_side = 0           # sharp turn under way: -1 left, +1 right, 0 none
        self.turn_age = 0.0          # time since that was last true
        self.blind_time = 0.0        # time spent in the present blind turn
        self.blind_m = 0.0           # distance driven in it (white mat)
        self.exit_cap = 100.0        # rises smoothly once the line ahead is clear and straight
        self.straight_time = 0.0     # time the line has been straight near and far (straightaway boost)
        self.seen_time = 0.0         # time the dashes have been in view without a gap
        self.gave_up = False         # stopped; only seeing the dashes again releases it
        self.lock_time = 0.0         # time the wheels have been near full lock
        self.pace = 0.0              # recent speed command without scrub boost (how fast the car may be)
        self.recover: Optional[dict] = None   # three-point turn under way: phase, side, time, ...
        self.recover_count = 0       # three-point turns in this corner
        self.recover_ok_m = 0.0      # normal driving since the last one
        self.white_mat = False       # last mat seen was white (backs up faster than the pink one)
        self.low_share_time = 0.0    # time with less mat just ahead than edge_mat_share
        self.over_line = 0           # frames in a row the best path crosses a line

    def bend_weight(self, est: LaneEstimate) -> float:
        """0 on straights and gentle curves .. 1 for a real corner ahead."""
        c = self.cfg
        return clamp((abs(est.bend) - c.bend_start_rad) / max(c.bend_full_rad - c.bend_start_rad, 1e-6), 0.0, 1.0)

    def steering(self, est: LaneEstimate, dt: float) -> float:
        """Normalised steering command in [-1, 1] (+ = right, 1 = full lock)."""
        c = self.cfg
        error = est.cte + c.heading_gain * est.heading
        error *= 1.0 + c.kp_far * error * error              # gentle near the line, firm away from it
        # share of the full lock needed to round the bend with an arc that starts right here;
        # builds up shortly before the last possible moment, so the car does not cut the corner
        share = clamp((self.pace - c.lead_floor_speed) / max(c.lead_speed - c.lead_floor_speed, 1e-6), 0.0, 1.0)
        half = max(abs(math.tan(0.5 * est.bend)), 1e-3)
        distance = half / max(abs(est.bend_curvature), 1e-3)  # to the bend (see LaneEstimate)
        half = max(half, math.tan(0.5 * c.min_corner_rad * self.bend_weight(est)))
        need = math.copysign(half / max(distance - share * c.turn_in_lead_m, 0.05), est.bend_curvature)
        need /= c.full_lock_curvature
        build = clamp((abs(need) - c.turn_in_start) / max(c.turn_in_full - c.turn_in_start, 1e-6), 0.0, 1.0)
        corner = c.corner_gain * self.bend_weight(est) * math.copysign(build, need)
        return self.pid.update(error, dt, feedforward=corner)

    def target_speed(self, steer: float, est: LaneEstimate) -> float:
        """Slow down for the worst of: the bend in view, the steering demand, the angle to the line."""
        c = self.cfg
        top = min(c.max_speed, c.speed_cap)
        low = min(c.corner_speed, top)
        demand = clamp((abs(steer) - c.slow_steer_start) / max(c.slow_steer_full - c.slow_steer_start, 1e-6), 0.0, 1.0)
        angle = clamp((abs(est.heading) - c.slow_heading_start)
                      / max(c.slow_heading_full - c.slow_heading_start, 1e-6), 0.0, 1.0)
        return top - (top - low) * max(self.bend_weight(est), demand, angle)

    def _note_turn(self, est: LaneEstimate, dt: float) -> None:
        """Remember a sharp turn while the dashes are in view (uses the wheel of this frame)."""
        c = self.cfg
        self.gave_up = False
        self.seen_time += dt
        if self.seen_time >= c.relock_s:
            self.blind_time = 0.0
        side = 0
        if abs(self.wheel - 50.0) > c.blind_wheel:
            side = 1 if self.wheel > 50.0 else -1
        elif len(est.polyline):                               # line about to leave the frame sideways
            x = est.polyline[:, 0] / float(est.image_size[0])
            side = 1 if x.min() > 1.0 - c.blind_edge_frac else -1 if x.max() < c.blind_edge_frac else 0
        self.turn_age += dt
        if side:
            self.turn_side, self.turn_age = side, 0.0
        elif self.turn_age > c.blind_memory_s:
            self.turn_side = 0

    def _blind_turn(self, est: LaneEstimate, dt: float) -> Optional[Tuple[float, float]]:
        """(wheel, speed) while no dash is seen, or None if the normal hold applies."""
        c = self.cfg
        self.seen_time = 0.0
        if est.mat_share is not None and est.mat_share < c.min_mat_share:
            self.gave_up = True                               # left the mat
        elif self.turn_side:
            self.blind_time += dt
            self.gave_up = self.gave_up or self.blind_time > c.blind_turn_s
        if self.gave_up:
            return self.wheel, 0.0
        return (50.0 + 50.0 * self.turn_side, c.corner_speed) if self.turn_side else None

    def _planned(self, est: LaneEstimate, dt: float) -> Tuple[float, float]:
        """(wheel, speed) on the white mat, from the local map and the car's real outline."""
        c, p = self.cfg, self.planner
        if self.recover is not None and self.recover["phase"] != "forward":
            return self._backing_up(dt)
        was_stopped = self.gave_up
        p.map.update(est.dashes_m, est.borders_m, p.in_effect(), dt, chained=est.source == "dashes",
                     edges=est.edges_m, throttle=p.throttle_in_effect())
        seen = p.map.seen
        share = 1.0 if est.mat_share is None else est.mat_share
        self.low_share_time = self.low_share_time + dt if share < c.edge_mat_share else 0.0   # (a lurch is no edge)
        if seen:
            self.seen_time += dt
            self.gave_up = False
            if self.seen_time >= c.relock_s:
                self.blind_time = self.blind_m = 0.0
        else:                                                 # go on along the remembered line
            self.seen_time = 0.0
            self.blind_time += dt
            self.blind_m += p.map.v * dt                      # a crawling car may take its time
            self.gave_up = (self.gave_up or self.blind_m > c.blind_turn_m or self.blind_time > c.blind_max_s
                            or self.low_share_time >= c.share_hold_s - 1e-6)
        plan = p.plan()
        if self.recover is not None:
            out = self._turning_forward(plan, seen, share, dt, est.dashes_m)
            if out is not None:
                return out
        # even the best path takes the body over a line before a stop could hold it (rather than crawl
        # across it at the lock: run 2026-12-23 12:39), or onto the mat's edge
        # (only where a three-point turn follows: a stop for good, or in front of a line, is worse)
        hard = plan is not None and self._at_lock(plan.steer * 50.0)
        over = hard and plan.over_m < min(-self._cross_m(), plan.now_m - c.cross_worse_m)
        self.over_line = self.over_line + 1 if over else 0    # two frames: one is lane-model noise
        crossing = over and self.over_line >= 2 and (was_stopped or self._may_recover(True))
        blocked = plan is not None and (plan.blocked or crossing) and not was_stopped and hard
        if plan is not None and (plan.edge_m < p.c.stop_gap_m or plan.blocked or crossing):
            self.gave_up = True
        if seen and self.recover_count:
            self.recover_ok_m += p.map.v * dt
            if self.recover_ok_m > c.recover_reset_m:          # past that corner
                self.recover_count = 0
        # the line (seen, or remembered while blind) clearly off to one side: a stop there is worth a turn
        # whatever the wheel (run 2026-12-23 19:08 overshot a hairpin, gave up blind facing the mat's edge
        # with the wheel at 60 % and stood for good; the line lay 9-10 cm to the right)
        aside = p.line_side(c.recover_look_m) if self.gave_up and not was_stopped else 0.0
        aside = aside if abs(aside) >= c.recover_side_m else 0.0
        if self.gave_up and not was_stopped and self._may_recover(blocked or aside != 0.0):
            # towards the side the line ahead lies on: the wheel of the last frames may have followed far
            # dashes of another piece of line (run 2026-12-23 17:40); without a line as the wheel stands,
            # or walled in before the wheels reached the lock, where the plan steers
            side = aside
            if side == 0.0:
                side = self.wheel - 50.0 if self._at_lock(self.wheel - 50.0) or not blocked else plan.steer
            return self._start_recovery(int(math.copysign(1, side)), dt)
        if self.gave_up or plan is None:
            self.push = 0.0
            self.straight_time = 0.0
            return self.wheel, 0.0
        straight = (seen and est.confidence >= c.boost_confidence and plan.ahead_m >= c.boost_clear_m
                    and max(plan.look_demand, plan.demand, abs(plan.steer)) <= c.boost_bend
                    and abs(plan.angle) <= c.boost_angle)
        self.straight_time = self.straight_time + dt if straight else 0.0
        boost = c.straight_boost and self.straight_time >= c.boost_after_s
        top = min(max(c.max_speed, c.boost_speed) if boost else c.max_speed, c.speed_cap)
        low = min(c.mat_corner_speed, c.max_speed, c.speed_cap)
        entry = min(c.mat_entry_speed, low)
        need = max(plan.demand, abs(plan.steer))
        need = clamp((need - c.slow_steer_start) / max(c.slow_steer_full - c.slow_steer_start, 1e-6), 0.0, 1.0)
        # the same throttle gives very different speeds: ease off when the car runs faster than planned;
        # with lookahead_brake a corner coming up in the far dashes lowers that limit (off by default)
        look = clamp((plan.look_demand - c.look_bend_start) / max(c.look_bend_full - c.look_bend_start, 1e-6),
                     0.0, 1.0) if c.lookahead_brake else 0.0
        limit = c.top_mps - (c.top_mps - c.look_mps) * look
        need = max(need, clamp((p.map.v - limit) / c.top_band_mps, 0.0, 1.0))
        speed = top - (top - entry) * need
        # short chute: no top speed before a straight, lined-up piece of line is in view; then
        # back up smoothly
        # (exit_grade_hi > exit_bend: a bend between the two lets the cap rise part of the way only)
        graded = c.exit_grade_hi > c.exit_bend
        if (plan.far_demand > (c.exit_grade_hi if graded else c.exit_bend) or plan.ahead_m < c.exit_clear_m
                or abs(plan.angle) > c.exit_angle):
            self.exit_cap = c.transition_speed
        else:
            roof = 100.0
            if graded:
                ease = clamp((c.exit_grade_hi - plan.far_demand) / (c.exit_grade_hi - c.exit_bend), 0.0, 1.0)
                roof = c.transition_speed + max(top - c.transition_speed, 0.0) * ease
            self.exit_cap = min(self.exit_cap + c.exit_rise * dt, roof)
        speed = min(speed, self.exit_cap)
        # border: single frames do not count while the car is slow
        v, push_to = p.map.v, c.scrub_speed
        self.near_time = self.near_time + dt if plan.clearance_m < c.caution_clearance_m else 0.0
        near = self.near_time > (c.caution_after_s if v < c.brisk_mps else 0.0)
        lock = abs(plan.steer) >= c.push_steer
        # loose towards the end of the mat, or so fast at the lock that even the best path (taken as wide
        # as the car slides at that speed) leaves the lane: let it slow down first (run 14:29 slid off the
        # mat twice at ~20 cm/s and 68 %).  Blind it may still be that fast.
        fast = max(v, p.map.v_safe) > c.fast_mps
        if lock and fast and (plan.edge_m < c.brake_edge_m or plan.clearance_m < -c.brake_over_m):
            self.push = 0.0
            return 50.0 + 50.0 * plan.steer, 0.0
        far = clamp((plan.edge_m - c.push_edge_min_m) / (c.push_edge_m - c.push_edge_min_m), 0.0, 1.0)
        if near:
            # a painted border only: crawling at 50 % (2.5 cm/s) cost 30 % of a lap (run 2026-12-22
            # 16:54) and 56 % at <= 64 % (run 17:51).  At full lock the floor rises with the distance
            # to the real end of the mat; close to it the strict cap stays.
            if lock:
                floor = clamp((plan.edge_m - c.caution_edge_min_m) / (c.caution_edge_m - c.caution_edge_min_m),
                              0.0, 1.0)
                speed = min(c.caution_speed + (c.lock_caution_speed - c.caution_speed) * floor, top)
                push_to = c.lock_push_speed
            else:
                speed = min(speed, c.caution_speed)
                push_to = low                                 # (a full push while swinging wide overshot a hairpin)
        # scrub at full lock: the slower the car really rolls, the closer to scrub_speed.  A share of
        # the gap, so the throttle stays steady while the demand wobbles.  Brushing a border line it
        # only builds while the car crawls (a sudden full push broke the tyres loose, run 2026-12-22
        # 11:54).  Blind, the real speed is unknown: no push.
        rise = seen and lock and v < (c.crawl_mps if near else c.brisk_mps)
        rate = c.push_rise + (c.lock_push_rise - c.push_rise) * far if near else c.push_rise
        self.push = min(self.push + rate * dt, 1.0) if rise else max(self.push - c.push_fall * dt, 0.0)
        self.push = min(self.push, clamp((c.fast_mps - v) / (c.fast_mps - c.brisk_mps), 0.0, 1.0))
        # near the end of the mat a surge (tyres breaking loose, ~20 cm/s) must not reach it
        push_to = low + (push_to - low) * far if push_to > low else push_to
        if not seen:
            speed = min(speed, low)
        elif est.confidence < c.mat_min_confidence:           # (on the mat the map tracks the line)
            speed = min(speed, c.low_confidence_speed)
            push_to = c.low_confidence_speed if v > c.brisk_mps else push_to
        return 50.0 + 50.0 * plan.steer, speed + self.push * max(push_to - speed, 0.0)

    # ---------------------------------------------------------- three-point turn
    def _may_recover(self, walled: bool = False) -> bool:
        """Only a stop with the wheels at a lock (a corner too tight for the car), or one in front of a
        border line or the mat's edge (``walled``), is worth a three-point turn."""
        c = self.cfg
        return (c.reverse_recovery and self.recover_count < c.recover_tries
                and (walled or self._at_lock(self.wheel - 50.0)))

    def _cross_m(self) -> float:
        """How far over the lane the best path may take the body: less while blind (the map may lag)."""
        return self.cfg.cross_m if self.planner.map.seen else self.cfg.cross_blind_m

    def _at_lock(self, off: float) -> bool:
        """Wheel (or plan) this far from centre counts as turning hard (recover_wheel; 0.01 spare: the
        smoothed wheel settles at 74.9996 for the planner's 75 % step, and a stop there stood for good)."""
        return abs(off) >= self.cfg.recover_wheel - 0.01

    def _start_recovery(self, side: int, dt: float) -> Tuple[float, float]:
        self.recover_count += 1
        self.recover_ok_m = 0.0
        self.over_line = 0
        self.recover = {"phase": "pause", "side": side, "t": 0.0, "dur": 0.0, "m": 0.0,
                        "hold": 50.0 + 50.0 * self.planner.steer_in_effect()}
        self.gave_up, self.push = False, 0.0
        return self._backing_up(dt)

    def _backing_up(self, dt: float) -> Tuple[float, float]:
        """Pause (first the wheels stay put while the car rolls to a stop, then they go to the other lock, or
        straight when that would swing the nose over the end of the mat), back up, pause again (wheels to
        the turning lock).
        Backwards nothing is seen: the map is moved by dead reckoning at the assumed speed."""
        c, p, r = self.cfg, self.planner, self.recover
        r["t"] += dt
        side = r["side"]
        if r["phase"] == "pause" and "back" not in r:      # chosen at once: the servo gets the whole pause
            back = -side
            # the other lock, else straight (the nose would swing over the edge); clear of border lines if
            # either leaves room, else of the mat's edge only (a turn over a line beats a stop for good)
            for borders in (c.reverse_border_gap_m, None):
                for back in (-side, 0):
                    room = p.room(float(p.vehicle.curvature(back)), c.reverse_m, backwards=True,
                                  gap=c.reverse_gap_m, border_gap=borders)
                    if room >= c.reverse_min_m:
                        break
                if room >= c.reverse_min_m:
                    break
            if room < c.reverse_min_m:                       # mat edge right behind: no turn possible; the
                self.recover, self.gave_up = None, True      # wheels stay where they are (run 2026-12-23 10:53
                return self.wheel, 0.0                       # stood with them swung straight to no use)
            r.update(back=back, room=room)
        if r["phase"] == "pause" and r["t"] > c.recover_hold_s + c.recover_pause_s + 1e-6:   # whole frames standing
            r.update(phase="back", t=0.0, dur=min(r["room"] / self._reverse_mps(), c.reverse_max_s))
        if r["phase"] == "back":
            if r["t"] <= r["dur"]:
                p.map.coast(-self._reverse_mps() * dt, float(p.vehicle.curvature(r["back"])))
                return 50.0 + 50.0 * r["back"], -c.reverse_speed
            r.update(phase="settle", t=0.0)
        if r["phase"] == "settle" and r["t"] > c.recover_pause_s + 1e-6:
            r.update(phase="forward", t=0.0, m=0.0)
            self.blind_time = self.blind_m = self.seen_time = 0.0
            return 50.0 + 50.0 * side, c.recover_speed
        if r["phase"] == "pause":                            # the wheels it rolls on with, held while it stops
            return (r["hold"] if r["t"] <= c.recover_hold_s + 1e-6 else 50.0 + 50.0 * r["back"]), 0.0
        return 50.0 + 50.0 * side, 0.0

    def _reverse_mps(self) -> float:
        return self.cfg.white_reverse_mps if self.white_mat else self.cfg.reverse_mps

    def _turning_forward(self, plan, seen: bool, share: float, dt: float, dashes=()) -> Optional[Tuple[float, float]]:
        """Forward at the turning lock after backing up; None once the dashes are back (normal driving)."""
        c, p, r = self.cfg, self.planner, self.recover
        side = r["side"]
        r["t"] += dt
        r["m"] += p.map.v * dt
        # a dash in view on the remembered line also means the line is back: backing up blind leaves the map
        # a few cm off along the line, so single dashes miss the remembered ones (run 2026-12-27 17:16, white
        # mat: 3.2 s at full right lock with a centre-line dash 1-2 cm from the line ahead, past the line,
        # until the map gave the line up and took the far side of the track instead)
        r["on"] = r.get("on", 0.0) + dt if p.near_line(dashes) < p.c.match_m else 0.0
        if (seen and self.seen_time >= c.relock_s) or r["on"] >= c.relock_s - 1e-9:
            self.recover = None
            self.blind_time = self.blind_m = 0.0
            self.gave_up = False
            return None
        if ((plan is not None and (p.lock_edge(side) < p.c.stop_gap_m or not p.lock_free(side)))
                or self.low_share_time >= c.share_hold_s - 1e-6
                or r["m"] > c.recover_forward_m or r["t"] > c.blind_max_s):
            self.recover = None                              # mat edge again or still no dashes: once more, or stop
            if self._may_recover():
                return self._start_recovery(side, dt)
            self.gave_up = True
            return self.wheel, 0.0
        self.gave_up = False
        return 50.0 + 50.0 * side, c.recover_speed

    def update(self, est: LaneEstimate, dt: float) -> Tuple[float, float]:
        c = self.cfg
        if est.white_mat is not None:
            self.white_mat = est.white_mat
        if len(est.dashes_m) or len(self.planner.map.path):
            return self._send(*self._planned(est, dt), dt)
        seen = est.valid and est.source != "hold"
        blind = None if seen else self._blind_turn(est, dt)
        if blind is not None:
            target_wheel, speed = blind
        elif est.valid:
            self.lost_time = 0.0
            u = self.steering(est, dt)
            target_wheel = 50.0 + 50.0 * u
            speed = self.target_speed(u, est)
            if est.confidence < 0.5:
                speed = min(speed, c.low_confidence_speed)
        else:
            # hold the last steering briefly at low speed, then stop safely
            self.lost_time += dt
            target_wheel = self.wheel
            speed = c.low_confidence_speed if self.lost_time < c.lost_timeout_s else 0.0
        self._limit_wheel(target_wheel, dt)
        self.pace += (speed - self.pace) * min(1.0, dt / c.lead_memory_s)
        self.lock_time = self.lock_time + dt if abs(self.wheel - 50.0) >= c.scrub_wheel else 0.0
        if speed > 0.0 and self.lock_time > c.scrub_delay_s:
            speed = max(speed, c.scrub_speed)
        self._limit_speed(speed, dt)
        if seen:
            self._note_turn(est, dt)
        return self.wheel, self.speed

    def _send(self, wheel: float, speed: float, dt: float) -> Tuple[float, float]:
        if self.recover is not None and self.recover["phase"] in ("pause", "settle"):
            self.wheel = clamp(wheel, 0.0, 100.0)             # standing: the servo gets the whole pause
        else:
            self._limit_wheel(wheel, dt)
        self._limit_speed(speed, dt)
        self.planner.note_command((self.wheel - 50.0) / 50.0, dt, self.speed)
        return self.wheel, self.speed

    def _limit_wheel(self, target: float, dt: float) -> None:
        max_dw = self.cfg.max_wheel_rate * max(dt, 1e-3)
        self.wheel = clamp(clamp(target, self.wheel - max_dw, self.wheel + max_dw), 0.0, 100.0)

    def _limit_speed(self, speed: float, dt: float) -> None:
        c = self.cfg
        if speed < 0.0:                                       # backing up (always from standing)
            self.speed = -min(-speed, c.speed_cap, 100.0)
            return
        if self.speed > 0.0:                                  # (a standing car starts at once)
            speed = min(speed, self.speed + c.max_speed_rise * max(dt, 1e-3))
        if speed > 0.0:                                       # roll or stop, nothing in between
            speed = max(speed, c.min_rolling_speed)
        self.speed = clamp(speed, 0.0, min(c.speed_cap, 100.0))


def open_rtsp(url: str, decoder_threads: int = 0):
    """RTSP capture; ``decoder_threads`` 0 = OpenCV's default (see ``CarConfig.decoder_threads``)."""
    if decoder_threads <= 0:
        return cv2.VideoCapture(url)
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, int(decoder_threads)])


# =============================================================================
# Car interfaces
# =============================================================================
class BaseCarInterface(ABC):
    """Common interface for anything that yields FPV frames and accepts commands."""

    fps: float = 30.0

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]: ...

    @abstractmethod
    def send(self, wheel: float, speed: float) -> None: ...

    def stop(self) -> None:
        """Immediate safe stop: speed 0, wheels centred."""
        self.send(STOP_WHEEL, STOP_SPEED)

    @abstractmethod
    def disconnect(self) -> None: ...

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        try:
            self.stop()
        finally:
            self.disconnect()
        return False


class SimCarInterface(BaseCarInterface):
    """Drives ``sim.fpv_sim.FPVSimulator`` with a fixed time step (deterministic)."""

    def __init__(self, track: str = "primary", cfg: Optional[Config] = None, seed: int = 0,
                 track_image: Optional[str] = None):
        from sim.fpv_sim import FPVSimulator  # local import keeps src/ importable without sim/
        from sim.tracks import make_track

        self.cfg = cfg or Config()
        self.fps = float(self.cfg.sim.fps)
        tr = make_track(track, self.cfg.vision.lane_width_m, self.cfg.sim.mat_px_per_m,
                        image_path=track_image)
        self.sim = FPVSimulator(tr, self.cfg, seed=seed)
        self._started = False

    def connect(self) -> None:
        self.sim.reset()
        self._started = False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._started:
            self.sim.step(1.0 / self.fps)
        self._started = True
        return True, self.sim.render()

    def send(self, wheel: float, speed: float) -> None:
        self.sim.set_command(wheel, speed)

    def disconnect(self) -> None:
        self.sim.set_command(STOP_WHEEL, STOP_SPEED)


class CarProtocol:
    """Exact UDP packet format of the starter "Tech FPV Car" (see starter/beginner_car_control.py)."""

    def __init__(self, cfg: CarConfig):
        self.cfg = cfg
        self.base = bytearray.fromhex(cfg.base_packet_hex)

    def build_packet(self, steering: int, throttle: int) -> bytearray:
        c = self.cfg
        packet = self.base[:]
        packet[c.steering_byte_offset] = int(clamp(steering, 0, 255))
        packet[c.throttle_byte_offset] = int(clamp(throttle, 0, 255))
        checksum = 0
        for off in c.checksum_input_offsets:
            checksum ^= packet[off]
        packet[c.checksum_byte_offset] = checksum
        return packet

    def wheel_to_byte(self, wheel: float) -> int:
        c = self.cfg
        wheel = clamp(wheel, 0.0, 100.0)
        neutral = 50.0 + clamp(c.steer_trim, -25.0, 25.0)     # wheel 50 goes here, the ends stay put
        wheel = wheel * neutral / 50.0 if wheel < 50.0 else 100.0 - (100.0 - wheel) * (100.0 - neutral) / 50.0
        u = (wheel - 50.0) / 50.0                             # -1 left .. +1 right
        if c.steering_invert:
            u = -u
        span = (c.steering_max - c.steering_center) if u >= 0 else (c.steering_center - c.steering_min)
        return int(round(c.steering_center + u * span))

    def speed_to_byte(self, speed: float) -> int:
        """Speed 0..100 forward; negative = backwards on the mirrored scale (reverse_* bytes)."""
        c = self.cfg
        s = clamp(abs(speed), 0.0, 100.0) / 100.0
        if s <= 0.0:
            return c.throttle_stop
        cap = max(c.throttle_cap - c.throttle_stop, 0)                 # --max-throttle: both ways
        if speed > 0.0:
            delta_min = c.throttle_min_moving - c.throttle_stop
            delta_max = c.throttle_max - c.throttle_stop
        else:
            delta_min = c.throttle_stop - c.reverse_min_moving
            delta_max = c.throttle_stop - c.reverse_max
            cap = min(cap, delta_max)                                 # never below reverse_max
        delta = delta_min + s * (delta_max - delta_min)
        delta = min(delta, cap)                                       # last line of defence
        if speed < 0.0:
            delta = -delta
        if c.throttle_invert:
            delta = -delta
        return int(round(c.throttle_stop + delta))

    def throttle_cap_as_speed(self) -> float:
        """``throttle_cap`` as a 0-100 speed, so HUD and CSV show what is really sent."""
        c = self.cfg
        return clamp(100.0 * (c.throttle_cap - c.throttle_min_moving)
                     / max(c.throttle_max - c.throttle_min_moving, 1), 1.0, 100.0)  # 0 would mean "stopped"

    def command_packet(self, wheel: float, speed: float) -> bytearray:
        if speed <= 0.0 and wheel == STOP_WHEEL:              # the starter's plain stop packet, no trim
            return self.build_packet(self.cfg.steering_center, self.cfg.throttle_stop)
        return self.build_packet(self.wheel_to_byte(wheel), self.speed_to_byte(speed))


class RealCarInterface(BaseCarInterface):
    """Physical WiFi FPV car: RTSP video in, UDP drive packets out.

    A background heartbeat thread re-sends the latest command at
    ``heartbeat_hz`` (20 Hz, as in the starter) so the car never times out
    while the vision loop is busy.  A second thread keeps only the newest
    camera frame, so we never act on stale video.

    Watchdog: if ``send`` is not called for ``command_timeout_s`` (main loop
    frozen or lagging), the heartbeat switches to stop + centre until the next
    ``send``.  With ``dry_run=True`` no UDP packet is ever sent.
    """

    def __init__(self, cfg: Optional[CarConfig] = None,
                 video_source: Optional[Union[str, int]] = None,
                 sock: Optional[socket.socket] = None,
                 capture_factory=None, dry_run: bool = False):
        self.cfg = cfg or CarConfig()
        self.dry_run = dry_run
        self._is_rtsp = video_source is None
        self.protocol = CarProtocol(self.cfg)
        self.video_source = self.cfg.rtsp_url if video_source is None else video_source
        self._sock = sock
        self._own_sock = sock is None
        if capture_factory is None:         # a webcam has no decoder to set up
            capture_factory = ((lambda url: open_rtsp(url, self.cfg.decoder_threads)) if self._is_rtsp
                               else cv2.VideoCapture)
        self._capture_factory = capture_factory
        self.cap = None
        self._lock = threading.Lock()
        self._wheel, self._speed = STOP_WHEEL, STOP_SPEED
        self._command_time = 0.0
        self.watchdog_stops = 0             # times the watchdog had to stop a moving car
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._read_id = 0
        self._running = False
        self._threads: list = []
        self.fps = self.cfg.fallback_fps
        self.last_frame_time = 0.0

    # -- network ----------------------------------------------------------
    def _send_raw(self, wheel: float, speed: float) -> None:
        if self.dry_run or self._sock is None:
            return
        try:
            self._sock.sendto(self.protocol.command_packet(wheel, speed),
                              (self.cfg.ip, self.cfg.control_port))
        except OSError:
            pass  # UDP is fire-and-forget; the heartbeat will retry

    def connect(self) -> None:
        if self._sock is None and not self.dry_run:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cap = self._capture_factory(self.video_source)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not self.cap.isOpened():
            self.disconnect()
            raise ConnectionError(
                f"Could not open the video stream {self.video_source!r}. Is this computer on the "
                f"car's WiFi? Try the URL in VLC (Media > Open Network Stream).")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self._is_rtsp:
            self.fps = self.cfg.stream_fps
        else:
            self.fps = fps if 1.0 < fps < 121.0 else self.cfg.fallback_fps
        self._command_time = time.monotonic()
        self._running = True
        self._threads = [threading.Thread(target=self._heartbeat_loop, daemon=True),
                         threading.Thread(target=self._capture_loop, daemon=True)]
        for t in self._threads:
            t.start()

    def _heartbeat_loop(self) -> None:
        period = 1.0 / max(self.cfg.heartbeat_hz, 1.0)
        while self._running:
            with self._lock:
                if time.monotonic() - self._command_time > self.cfg.command_timeout_s:
                    if self._speed > 0.0:
                        self.watchdog_stops += 1
                    self._wheel, self._speed = STOP_WHEEL, STOP_SPEED
                w, s = self._wheel, self._speed
            self._send_raw(w, s)
            time.sleep(period)

    def _capture_loop(self) -> None:
        while self._running and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self.last_frame_time = time.monotonic()

    def read_frame(self, timeout: float = 0.5) -> Tuple[bool, Optional[np.ndarray]]:
        """Newest frame not returned before; (False, None) if none arrives within ``timeout``."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame_id != self._read_id and self._frame is not None:
                    self._read_id = self._frame_id
                    return True, self._frame
            time.sleep(0.002)
        return False, None

    def send(self, wheel: float, speed: float) -> None:
        with self._lock:
            self._wheel = clamp(wheel, 0.0, 100.0)
            self._speed = clamp(speed, -100.0, 100.0)               # negative: backwards (three-point turn)
            self._command_time = time.monotonic()
            w, s = self._wheel, self._speed
        self._send_raw(w, s)

    def stop(self) -> None:
        """Send stop + centre repeatedly (UDP may drop packets), like the starter."""
        with self._lock:
            self._wheel, self._speed = STOP_WHEEL, STOP_SPEED
        if self.dry_run:
            return
        for _ in range(self.cfg.stop_repeats):
            self._send_raw(STOP_WHEEL, STOP_SPEED)
            time.sleep(0.05)

    def disconnect(self) -> None:
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads = []
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self._sock is not None and self._own_sock:
            self._sock.close()
        self._sock = None if self._own_sock else self._sock
