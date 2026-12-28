"""Single source of truth for every tunable parameter.

Change lighting thresholds, PID gains, speeds, camera geometry or the RC
car's network settings here (or in an optional JSON override file, see
``load_config``) -- never in the algorithm code.

Units: distances in metres, angles in degrees, time in seconds.
Control convention used everywhere in this project:
    wheel: 0..100   (50 = straight, <50 = left, >50 = right)
    speed: 0..100   (0 = stopped, forward only)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np


@dataclass
class CameraConfig:
    """Pinhole model of the roof-mounted FPV camera.

    Defaults were matched by eye to ``starter/video/*.mp4``: the lens sits
    ~6 cm above the floor, the far floor/wall line is at ~55 % of the frame
    height (camera tilted ~4 deg *up*) and the field of view is very wide.
    """

    width: int = 640            # processing resolution (frames are resized to this)
    height: int = 360
    hfov_deg: float = 110.0     # horizontal field of view
    pitch_deg: float = -4.0     # downward tilt of the optical axis (negative = up)
    height_m: float = 0.06
    fisheye: float = 0.0                 # barrel distortion: r_ideal = tan(k r) / k, r in focal lengths      # lens height above the ground plane


@dataclass
class DarkLineConfig:
    """White mat with BLACK centre dashes and solid black borders (``src/vision_dark.py``).

    Measured on the first dry run with the real car (2026-12-21, 1280x720): mat V 143-205,
    concrete floor V 83-116, dashes V 17-95; horizon at 55-57 % of the frame height.
    The two border lines are ~3.55 lens heights apart.  Only that ratio is measurable from
    video, so all lengths below assume a 0.30 m lane (``VisionConfig.lane_width_m``).
    """

    camera_height_m: float = 0.0845       # = 0.30 m lane / 3.55
    camera_pitch_deg: float = -5.0        # horizon at row ~200 of 360

    # Fields named as in VisionConfig replace the asphalt values.
    roi_top_frac: float = 0.58            # strictly below the horizon
    max_forward_m: float = 1.0
    dash_min_length_m: float = 0.012
    dash_max_length_m: float = 0.085      # real dashes ~0.035 m; longer = border line
    dash_max_real_m: float = 0.09         # true metres (lens below): the simple model above stretches
                                          # dashes beside the car, so a pink-mat corner dash (5-6 cm) still passes;
                                          # the narrow white mat's dashes are 7-9 cm (run 2026-12-23 17:48 dropped
                                          # them at 7 cm and drove half the run blind; 9 cm: 80 % seen, 10 cm: 81 %,
                                          # but more lost laps in the understeering simulation), border scraps >= 11.6 cm
    long_dash_max_real_m: float = 0.11    # a dash up to this long counts where it continues the known line only: on
                                          # the line tracked in the last frames, or end to end with a dash of the
                                          # chain (the 60 x 160 cm mat has one of 10-11 cm in its tight left-hand
                                          # bend; without it the wheel went straight there, runs 2026-12-28).
                                          # As dash_max_real_m, for every dash, simulated cars left the lane.
                                          # 0 = off
    long_dash_gap_m: float = 0.045        # ... its nearer end at most this far from the end of its neighbour,
    long_dash_track_m: float = 0.045      # ... or its centre this near the tracked line (simple model, ~2 cm real)
    long_dash_turn_deg: float = 40.0      # ... lying along the way there
    dash_max_thickness_m: float = 0.045
    dash_min_aspect: float = 1.0          # hand-drawn dashes are nearly square
    dash_min_fill: float = 0.45
    dash_min_road_ring: float = 0.75      # share of white mat around a dash
    dash_side_ring: float = 0.60          # ... and separately on its left and right side
    dash_min_area_m2: float = 1.8e-4      # dashes ~3.5e-4 .. 7e-4, in the U-turns only ~2e-4
    dash_min_width_m: float = 0.0065      # mean width: dashes 0.007-0.013, border scraps 0.005-0.007
    dash_slack_px: float = 2.0            # length tolerance in image rows (far dashes are blurred)
    piece_max_rows: int = 3               # a blob this few rows high whose ends both run on, within
    piece_reach_px: int = 8               # this many pixels, no lighter than this share of the mat, is a
    piece_rel_v: float = 0.88             # piece of the far border line (pieces: <= 0.84; dashes: >= 0.9)
    chain_min_dashes: int = 2
    fit_max_reach_m: float = 0.45
    max_near_offset_m: float = 0.45
    max_curvature: float = 10.0
    max_fit_residual_m: float = 0.03
    min_forward_span_m: float = 0.04
    lookahead_m: float = 0.28             # closed-loop test on a white mat: ~half the error of 0.35
    edge_fallback: bool = False           # floor, shoes and borders must never replace the dashes

    # Mat and ink thresholds
    mat_min_v: int = 120                  # darker than this is never mat (floor <= 116)
    mat_rel_v: float = 0.78               # mat: V above this share of the median mat brightness
    mat_colors: tuple = ("white", "pink")  # mat surfaces accepted (the floor is darker and grey)
    mat_max_saturation: int = 70          # white mat: wood and skin are more colourful
    # The lens darkens the picture's sides and tints them blue: the white mat beside the picture's right
    # edge fell to 0.66 of its brightness (S 60-90), below the mat rule and even below ink, so false
    # borders and mat edges closed the right-lock path through a hairpin and the car went wide over the
    # border (run 2026-12-23 11:18).  Brightness share of the mat across the picture (x / width, gain;
    # 80th percentile of 3 white-mat runs, both directions); V is divided by it before every threshold.
    lens_shade: Tuple[Tuple[float, float], ...] = ((0.0, 0.78), (0.03, 0.81), (0.10, 0.86), (0.19, 0.92),
                                                   (0.31, 0.99), (0.50, 1.0), (0.69, 0.94), (0.81, 0.85),
                                                   (0.91, 0.78), (0.97, 0.72), (1.0, 0.66))
    shade_saturation: float = 100.0       # ... and bluish pixels (blue >= green) may be this much more coloured
                                          # per unit of shading (1 - gain): S limit 104 at the right edge
    white_max_pink: float = 0.08          # ... only on the white mat: less pink than this right in front of the car
    pink_patch: Tuple[float, float, float] = (0.67, 0.25, 0.75)   # ... there: from this share of the ROI's height
                                          # down, between these shares of its width.  A pink mat beside the white one
                                          # filled 36 % of the whole ROI (run 2026-12-23 17:48) but <= 3 % of this
                                          # patch; pink runs >= 22 % of it while on the mat
    pink_min_chroma: float = 0.20         # pink mat: red strongest, blue above green, (R - G) / R at least this
    pink_rel_v: float = 0.65              # pink mat: this share of its brightness is enough (no floor is pink); the
                                          # car's corner of the picture is dim and purple (run 2026-12-22 14:47)
    mat_min_share: float = 0.10           # less mat than this in the lower image: no estimate
    ink_rel_v: float = 0.72               # ink: V below this share of the median mat brightness
    ink_local_rel: float = 0.75           # pink ink: also darker than this share of the brightest mat nearby ...
    ink_local_px: int = 25                # ... within this square (pixels at 640x360); shaded lens edges are ~0.85
    glare_rel: float = 0.9                # glossy ink: a stripe of glare up to glare_px wide between ink, darker
    glare_px: int = 5                     # than this share of the mat nearby and nearly grey, is ink too (lights
    glare_max_saturation: int = 80        # straight ahead split every dash into two thin halves, glare S 45-70 on
                                          # pink S ~90: run 2026-12-22 18:28)
    paint_rel: float = 0.85               # painted sign: pink darker than this share of the mat nearby is paint ...
    sign_hole_m2: Tuple[float, float] = (0.002, 0.008)   # ... and a ring of it round this much mat (the start
                                          # sign's light disc: 0.0035) is a sign: no dashes there (its arrow was
                                          # followed as a line, run 2026-12-22 18:29)
    sign_hole_max_m: float = 0.09         # ... round (disc 5.5 x 5.5 cm; mat strips between a border and the
    sign_hole_round: float = 0.6          # floor that size: 13-15 x 3 cm)
    sign_reach_px: int = 4                # paint this close to a sign belongs to it (glare cuts up its handle)

    # Dash chain (distances between dash centres; the real spacing is ~0.075 m)
    link_min_m: float = 0.03
    link_max_m: float = 0.15              # bridges one missed dash; longer links reached border stubs
    link_max_real_m: float = 0.10         # ... or this in true metres: corner dashes beside the car on the pink
                                          # mat are 8-9 cm apart (0.17 above), border stubs 12 cm
    link_max_turn_deg: float = 55.0
    link_turn_cost: float = 3.0           # prefers going straight on over a nearer blob to the side
    link_track_cost: float = 1.0          # prefers dashes near the recently tracked line
    curve_lead_m: float = 0.03            # the line starts this far before the first dash centre
    start_max_dist_m: float = 0.50        # the chain must start this close to the car

    # Border points for the planner
    border_step_px: int = 12              # one direction every this many image columns
    border_min_px: int = 140              # ink this long in the 640 px image is a border line, never a dash
    edge_range_m: float = 0.60            # real metres; the mat's edge is looked for up to here
    edge_min_width_m: float = 0.025       # ... and is no white mat for longer than this (lines ~0.004)
    edge_half_width_m: float = 0.010      # ... and at least twice this wide across
    border_link_m: float = 0.04           # real metres; border points have a neighbour this close
    border_min_offset_m: float = 0.03     # real metres; the lane reaches 0.065 m to either side

    # The real lens, for points handed to the planner in real metres.  Fitted to ~250 frames of a
    # live run with the overhead map of the mat (0.6 cm rms).  The detector keeps its simpler
    # pinhole model above, in which all its limits are tuned.
    lens: CameraConfig = field(default_factory=lambda: CameraConfig(
        hfov_deg=95.0, pitch_deg=-4.66, height_m=0.0439, fisheye=0.819))

    # Temporal gate: a chain away from the recent line is ignored until it persists
    gate_m: float = 0.07
    gate_growth_m: float = 0.02           # wider for every frame without a detection
    gate_confirm_frames: int = 5
    cold_start_dashes: int = 3            # first lock needs a longer chain than tracking
    confidence_per_dash: float = 0.22     # 2 dashes = 0.44 -> low-confidence speed


@dataclass
class VisionConfig:
    # --- Track type -----------------------------------------------------------
    # "white": white dashes on dark asphalt; "black": black dashes on a white mat;
    # "auto": decided from the brightness of the surface in front of the car, then kept.
    line_color: str = "auto"
    auto_latch_frames: int = 5
    dark: DarkLineConfig = field(default_factory=DarkLineConfig)

    # --- Region of interest -------------------------------------------------
    # Image rows above this fraction of the frame height are ignored entirely
    # (horizon, wall, desks, distant parallel lanes): only the mat in front of the car.
    roi_top_frac: float = 0.55
    max_forward_m: float = 1.2            # ground farther than this is ignored

    lane_width_m: float = 0.30            # drivable asphalt width (normalises the CTE)

    # --- Road mask: dark (V below an adaptive Otsu threshold) and unsaturated -
    max_saturation: int = 90              # S above this is never road (red curbs, grass, beige wall)
    min_otsu_contrast: float = 35.0       # below this the V-histogram is not bimodal
    otsu_offset: float = 0.0              # bias added to the Otsu threshold

    # --- Strictly white centre dashes ----------------------------------------
    white_min_delta: float = 40.0         # V must exceed the asphalt median by at least this
    white_rel_delta: float = 0.30         # ... or by this fraction of (255 - asphalt median)
    white_max_saturation: int = 55        # strictly white: yellow pit marks / red curbs rejected
    # Oriented geometry (cv2.minAreaRect of the blob projected onto the ground, metres)
    dash_min_pixels: int = 6
    dash_min_length_m: float = 0.015
    dash_max_length_m: float = 0.35       # longer = continuous edge / curb line
    dash_max_thickness_m: float = 0.05    # thicker = checkered bar / crosswalk / verge
    dash_min_aspect: float = 1.6          # length / thickness (single checker squares are ~1)
    dash_min_fill: float = 0.50           # blob pixels / image min-area-rect (rejects zig-zags)
    dash_min_road_ring: float = 0.65      # share of asphalt around the blob (rejects edge lines)
    dash_side_ring: float = 0.0           # same, for the left and right half separately (0 = off)
    dash_slack_px: float = 0.0            # extra length allowed, in image rows at that distance

    # --- Global dash-chain linking -------------------------------------------
    chain_start_max_forward_m: float = 0.40   # a chain must start close to the car
    chain_max_gap_m: float = 0.25             # max distance between consecutive dashes
    chain_window_m: float = 0.04              # lateral tolerance around the predicted path ...
    chain_window_per_m: float = 0.5           # ... widened per metre of gap (allows curvature)
    chain_max_turn_deg: float = 45.0          # max direction change between linked dashes
    chain_min_dashes: int = 2
    fit_max_reach_m: float = 0.70             # fit only dashes within this distance of the first one
    max_near_offset_m: float = 0.30           # chain must start roughly in front of the car

    # --- Bottom-anchor priority (image space: robust to camera pitch on mat bumps) ---
    # If any dash reaches the foreground zone (lowest part of the frame, inside a corridor
    # around the previous anchor), chains may ONLY start there; distant parallel roads
    # higher up are considered only when the foreground has no dash at all.
    anchor_min_y_frac: float = 0.75           # foreground = dash bottom below 75 % of frame height
    anchor_corridor_frac: float = 0.45        # half-width of the corridor, as a fraction of the width
    chain_bottom_weight: float = 20.0         # score bonus for starting low in the frame
    chain_anchor_weight: float = 10.0         # tie-breaker: penalty per frame-width from last anchor
    # Never link a chain to a near-horizontal dash in the upper half of the ROI that sits
    # clearly above the previous dash (a separate, distant road beyond a verge/asphalt band).
    horizontal_deg: float = 55.0              # "near-horizontal" = more than this from vertical
    max_link_gap_frac: float = 0.07           # max vertical image gap (fraction of height) to such a dash
    # One large foreground dash alone (tight turns): fit it and extrapolate a little.
    single_dash_min_length_m: float = 0.03
    single_dash_min_area_px: int = 300        # ... and big in the image (truly in the foreground)
    single_dash_extrapolate_m: float = 0.12

    # --- Loss handling --------------------------------------------------------
    hold_frames: int = 8                  # hold the last dash curve this many frames ...
    hold_decay: float = 0.85              # ... with confidence *= decay per frame
    edge_fallback: bool = True            # afterwards: centre between the asphalt borders
    edge_min_inside: float = 0.8          # fallback curve must lie inside the asphalt this much

    # Bird's-eye-view window used only by the asphalt-border fallback.
    bev_forward_min_m: float = 0.10
    bev_forward_max_m: float = 0.80
    bev_lateral_max_m: float = 0.60
    bev_resolution_m: float = 0.005       # metres per BEV pixel
    row_step: int = 2
    close_kernel_m: float = 0.05          # bridges the dashed centre line inside the road
    min_width_ratio: float = 0.55         # plausible measured road width / lane width
    max_width_ratio: float = 1.60
    min_valid_rows: int = 8
    max_start_forward_m: float = 0.30

    # --- Curve fit + temporal smoothing --------------------------------------
    ridge_curvature: float = 0.02         # damping of the quadratic term, divided by n_dashes^2
    ridge_slope: float = 0.0005           # light damping of the heading term
    max_curvature: float = 6.0            # 1/m clamp (the car cannot turn tighter anyway)
    lookahead_m: float = 0.35             # CTE and curvature are evaluated here
    heading_at_m: float = 0.15            # heading error is measured near the car
    min_forward_span_m: float = 0.12      # detected lane must extend at least this far
    max_fit_residual_m: float = 0.06      # centre points must form a smooth curve
    smoothing: float = 0.6                # EMA weight of the newest fit (1 = none)
    max_jump_m: float = 0.15              # max frame-to-frame change of the look-ahead offset
    min_confidence: float = 0.15


@dataclass
class ControllerConfig:
    # Steering PID on e = cte + heading_gain * heading_error (both normalised), plus a
    # feed-forward for the bend ahead.  Output 1 = full lock (wheel 0 % or 100 %).
    kp: float = 0.45
    kp_far: float = 0.5                  # gain grows with the error: kp * (1 + kp_far * e^2)
    ki: float = 0.02
    kd: float = 0.02
    heading_gain: float = 0.3
    # Early turn-in: steer for the arc that rounds the bend ahead (LaneEstimate.bend_curvature).
    # A car has to start about one turning radius before a 90 degree corner.
    full_lock_curvature: float = 6.6     # 1/m; simulator value, live/video use car.full_lock_curvature
    corner_gain: float = 1.0             # 0 = no early turn-in
    turn_in_start: float = 0.5           # feed-forward starts when the bend needs this share of full lock
    turn_in_full: float = 0.9            # ... and is complete here (1.0 = last possible moment)
    # Command-to-motion delay is ~0.45 s: at speed, treat the bend as this much closer than it looks.
    turn_in_lead_m: float = 0.20         # at lead_speed; shrinks to 0 at lead_floor_speed
    lead_speed: float = 78.0             # = max_speed
    lead_floor_speed: float = 55.0       # (the old corner_speed; corners are faster on the mat now)
    # Only the first part of a corner is visible from afar (90 deg looks like 40-55).  A clear bend
    # is therefore taken to be at least this sharp (0 = believe what is visible).
    min_corner_rad: float = 1.57
    lead_memory_s: float = 0.5           # the car keeps its speed for a while after the throttle drops
    bend_start_rad: float = 0.35         # smaller bends are left to the PID (keeps straights calm)
    bend_full_rad: float = 0.9           # ... and from here on the bend counts fully
    integral_limit: float = 0.5
    max_wheel_rate: float = 450.0        # max |d wheel / dt| in %/s (<= 18 %/frame at 25 FPS)

    # Dynamic speed (percent): from the straight-line speed (max_speed or speed_cap, whichever
    # is lower) down to corner_speed as a bend comes into view or the steering demand rises.
    max_speed: float = 78.0              # throttle byte 0x95 (0x94 = 73 % ran the straights at 12-21 cm/s); see top_mps.
                                         # 84 % (0x96) reached a simulated hairpin at 27 cm/s, too fast to get round
    corner_speed: float = 63.0           # throttle byte 0x92; also the speed of a blind turn (asphalt)
    mat_entry_speed: float = 68.0        # 0x93: braking for a corner or a too fast straight goes down to this
                                         # this (at 73 % the car hit a 90 degree corner at ~30 cm/s, run 2026-12-22 16:54)
    mat_corner_speed: float = 73.0       # 0x94: the same on the mat (planner), and the most a crawl beside a
                                         # border may push to (full lock ~10 cm/s, between the bench's 4.5 cm/s
                                         # at 64 % and 16.5 cm/s at 82 %)
    # Tyre scrub: at full lock 54 % turns the car only ~9 deg/s.  Once the entry momentum is gone
    # (the wheels have been near full lock for scrub_delay_s), push harder until they straighten.
    scrub_speed: float = 82.0            # throttle byte 0x96; may exceed max_speed, never speed_cap.  Bench at full
                                         # lock (2026-12-22): 82 % 16.5, 86 % 22, 100 % 31 cm/s, no loss of grip;
                                         # the push stops by itself above brisk_mps, 88 % overshot more
    scrub_wheel: float = 35.0            # "near full lock": wheel this far from centre (<15 % / >85 %)
    scrub_delay_s: float = 0.6
    # Same push on the white mat, by the real speed measured from the dashes.
    brisk_mps: float = 0.08              # slower than this: go to scrub_speed and stay there ...
    fast_mps: float = 0.11               # ... none from here on (a car that broke loose left the mat)
    crawl_mps: float = 0.05              # near a border: only below this, and only up to mat_corner_speed (full lock
                                         # crawls at 2-4 cm/s)
    top_mps: float = 0.20                # faster than this on a straight: ease off, down to (mat_)corner_speed
    top_band_mps: float = 0.06           # ... when it is this much faster
    # Lookahead brake (planner.look_ahead_m, the far dashes): a bend up there lowers top_mps, from
    # look_bend_start (share of full lock) to look_mps at look_bend_full: a car rolling fast towards a
    # corner slows down (to mat_entry_speed) before the steering asks for it.  Off: in the measured-car
    # simulator every setting tried left the body 2-5 mm closer to the lines in some laps (real mat at
    # 0.75 pace backwards: +2.7 mm instead of +7.6), and a flat 73 % cap there made laps 0.5 s slower.
    # The steering-based braking already looks brake_ahead_m (+ brake_ahead_s of speed) ahead.
    lookahead_brake: bool = False
    look_bend_start: float = 0.5          # (0.3 counted nearly the whole white mat as a bend ahead)
    look_bend_full: float = 0.9
    look_mps: float = 0.15
    # Straightaway boost: line straight near and far, lined up, known far ahead and with confidence for
    # boost_after_s: top speed rises to boost_speed, never above speed_cap (--max-throttle; at 0x95 it
    # changes nothing).  The real-speed ease-off (top_mps) stays: the boost helps a car that rolls slower
    # than planned, it does not take a faster one into the next corner (with that limit at 0.26 m/s it
    # did, and cut the inside line of a simulated 9 cm corner).  The first sign of a bend up ahead drops
    # it at once.  Off: uncapped in the simulator it gained no lap time on the mats' short straights
    # (24-run median 29.9 s either way) and one test lap (real mat backwards) then ended 1 cm over a line.
    straight_boost: bool = False
    boost_speed: float = 82.0            # 0x96; with --max-throttle 0x95 (77.3 %) the boost is capped away
    boost_after_s: float = 0.25
    boost_bend: float = 0.15             # look_demand and |steer| at most this
    boost_angle: float = 0.12            # rad between car and line at most this
    boost_clear_m: float = 0.32          # dashes known at least this far ahead
    boost_confidence: float = 0.5
    push_rise: float = 1.1               # share per second
    lock_push_rise: float = 2.5          # ... crawling beside a painted border at full lock, mat edge far away
    caution_speed: float = 50.0          # throttle byte 0x8F, body about to touch a border line (45 % crawled
                                         # tight corners at 2.5 cm/s for 18 s of the 95 s lap, run 2026-12-22 15:05)
    lock_caution_speed: float = 68.0     # 0x93: the same at full lock with the end of the mat at least caution_edge_m
                                         # away (bench at full lock: 50 % 2.5 cm/s, 64 % 4.5 cm/s; 73 % crossed a
                                         # line in the simulated fast backwards lap) ...
    caution_edge_m: float = 0.05         # ... down to caution_speed with the planned body caution_edge_min_m
    caution_edge_min_m: float = 0.02     # from it (64 % rolls ~2 cm in the 0.44 s delay)
    lock_push_speed: float = 82.0        # 0x96: a crawl at full lock beside a painted border may push to this, the
                                         # end of the mat at least push_edge_m away (less closer to it)
    mat_min_confidence: float = 0.0      # on the mat: below this lane confidence, low_confidence_speed (0: off;
                                         # the map still matched the dashes while 2-dash chains held 54 % for
                                         # 5.6 s of run 2026-12-22 17:51)
    caution_clearance_m: float = 0.002   # planned body touches a border (0) or leaves the lane; not mere
                                         # closeness: a tight U-turn of the mat leaves only ~1 cm anyway
    caution_after_s: float = 0.10        # ... for this long (at once when faster than brisk_mps)
    push_steer: float = 0.5              # push only with the wheels at least this far towards full lock (share)
    push_fall: float = 3.0               # share per second: gone soon after full lock or a border warning
    push_edge_m: float = 0.08            # full push only this far from the end of the mat (planned body) ...
    push_edge_min_m: float = 0.03        # ... none from here on: tyres that break loose surge to 20 cm/s
    brake_edge_m: float = 0.05           # near full lock, rolling faster than fast_mps with the end of the mat this
                                         # close: stop (white mat 2026-12-22 20:58: tyres loose after a 75 % push,
                                         # 50 % at full lock still rolled at 15-22 cm/s and went over the edge)
    brake_over_m: float = 0.005          # ... or with the best path (as wide as the car slides) this far over the lane
                                         # (-0.005, i.e. 5 mm inside, did worse in simulated laps with the slide)
    # Out of a corner: transition_speed until the line is known, nearly straight and lined up ahead
    transition_speed: float = 68.0       # throttle byte 0x93 (73 % left the lane in 3 of 24 simulated laps)
    exit_clear_m: float = 0.22           # dashes known at least this far ahead
    exit_bend: float = 0.3               # sharpest bend within planner.exit_ahead_m, share of full lock
    exit_angle: float = 0.25             # rad between car and line
    exit_rise: float = 45.0              # %/s from transition_speed up, once all that holds
    exit_grade_hi: float = 0.0           # off (<= exit_bend).  Above exit_bend: a bend between exit_bend and this
                                         # lets the cap rise only part of the way, from transition_speed (bend here)
                                         # to the top speed (bend at exit_bend).  0.8 in the randomized simulator
                                         # (120 runs): 120/120 laps, -1.9 +- 1.5 % on the 60 x 160 cm mat, -3.1 %
                                         # elsewhere; the measured car's lab mat at 0.75 backwards went from 6 mm
                                         # inside to 9 mm over, with a three-point turn.  For a live A/B test.
    min_rolling_speed: float = 36.5      # 0x8C: with the wheels at full lock the car stalls below this
    slow_steer_start: float = 0.5        # steering demand (0..1) where slowing starts ...
    slow_steer_full: float = 0.95        # ... and where corner_speed is reached
    slow_heading_start: float = 0.4      # rad, same for the angle between car and line: no full
    slow_heading_full: float = 0.8       # ... throttle before the car points along the new straight
    max_speed_rise: float = 80.0         # %/s, accelerate gently out of corners (braking is immediate)
    low_confidence_speed: float = 54.0
    speed_cap: float = 100.0             # upper limit on every speed command (live: set from car.throttle_cap)
    lost_timeout_s: float = 0.5          # no valid lane for this long -> stop

    # Blind corner: in a sharp turn the dashes leave the frame sideways before the next straight
    # swings into view.  Keep turning at corner_speed until they are back, or stop.
    blind_turn_m: float = 0.15           # longest blind turn (distance driven), from the last frame with dashes ...
    blind_max_s: float = 8.0             # ... and in time
    blind_turn_s: float = 3.5            # longest blind turn on asphalt
    #                                      (2 s ended a live run half-way, still turning on the mat)
    blind_wheel: float = 30.0            # committed to a turn: wheel this far from centre (<20 % / >80 %)
    blind_memory_s: float = 0.3          # ... within this time before the dashes were lost
    blind_edge_frac: float = 0.2         # or: whole visible line inside this outer part of the frame
    relock_s: float = 0.2                # dashes back for this long -> the next blind turn gets full time
    min_mat_share: float = 0.15          # less white mat than this just ahead: off the mat -> stop
    edge_mat_share: float = 0.50         # same while no dash is seen (>= 0.7 on a whole real lap)
    share_hold_s: float = 0.2            # ... for this long: starting off after backing up the car lurched, the
                                         # camera looked up for 3+ frames (mat share 0.88 -> 0.19) and a second
                                         # reverse took it off the mat (run 2026-12-23 11:50)

    # Three-point turn (mat): a stop at the mat's edge or at the end of a blind turn while the wheels
    # are at a lock becomes pause, back up at the opposite lock, pause, forward at the turning lock
    # until the dashes are back.  Corners the car can drive never get here, so they cost nothing.
    reverse_recovery: bool = True        # off: such a stop stays a stop
    cross_m: float = 0.012               # the best path takes the body this far beyond the lane (planner's
                                         # map: half a lane from the dashes, or a border line) before a stop
                                         # could hold the car: stop, and turn in three points if turning hard
                                         # (0.3 cm spent turns in a simulated hairpin 4 cm inside the line)
    cross_blind_m: float = 0.003         # the same without dashes in view: the map may lag the car (run 12:39
                                         # planned 0.4-0.9 cm over, blind, and was over the line 3 s later)
    cross_worse_m: float = 0.005         # ... and only if that is this much further over than the body is now:
                                         # run 2026-12-27 16:36 (pink, 24.8 s) took the real line, 3 cm off the
                                         # remembered one, for another; blind and "1.1 cm over" it, a path 1-3 mm
                                         # worse turned in three points needlessly (with 2 mm).  Real saves
                                         # (chicane) plan 4-4.5 cm worse than the body is.
    recover_wheel: float = 25.0          # turning: wheel at least this far from centre (<=25 % / >=75 %); the right
                                          # side has planner steps at 79.9 % and 89.9 % (run 2026-12-22 14:47)
    recover_tries: int = 3               # three-point turns per corner, then a real stop
    recover_look_m: float = 0.15         # the turn goes to the side the line lies on this far along it from the
                                         # car: the wheel of one frame may follow far dashes of another piece of
                                         # line (run 2026-12-23 17:40 turned three times the wrong way)
    recover_side_m: float = 0.02         # ... when it lies at least this far to that side (17:40: 4-12 cm); else
                                         # the wheel's side, as before
    recover_reset_m: float = 0.15        # tries count again from 0 after this much normal driving
    recover_pause_s: float = 0.2         # standing still before and after backing up; the wheels jump to the
                                         # other lock at its start (0.3 s with a 0.22 s ramp left the servo ~0.08 s)
    recover_hold_s: float = 0.2          # ... before which the wheels stay where they are: the stop takes effect only
                                         # after the response delay, and the car rolls on; swung to the other lock at
                                         # once, it steered the nose out of the corner over the outer line (simulated
                                         # 60 x 160 cm mat, anticlockwise: stopped 4 mm inside, 11 mm over by the time
                                         # it backed up)
    reverse_speed: float = 66.7          # backwards, same scale as forward: 66.7 % -> 0x6E (floor check 2026-12-22)
    reverse_mps: float = 0.023           # real backing speed at full lock on the pink mat (0x6E: 2.3 cm in 1 s)
    white_reverse_mps: float = 0.045     # ... on the white mat 3.4-5.8 cm/s (camera pan, run 2026-12-23 11:50), the
                                         # mean: timed at 2.3 cm/s it backed 9 cm instead of 5.5, its rear to the mat
                                         # edge; at 0.055 a slow 3.4 cm/s reverse stalled a simulated hairpin
    reverse_m: float = 0.055             # back up this far (~23 degrees at right lock), less if a mat edge is behind ...
    reverse_min_m: float = 0.02          # ... not at all if less room than this
    reverse_max_s: float = 2.5           # ... and never longer than this (0.055 m at 0.023 m/s: 2.4 s)
    reverse_gap_m: float = 0.03          # body keeps this far from a remembered mat edge while backing (and
                                         # planner.wall_gap_m from a border line)
    reverse_border_gap_m: float = -1.0   # ... and this far off a remembered border line, if that leaves room at all
                                         # (< 0: off; 0.003 cut the back-ups in a simulated hairpin short on
                                         # noisy border points: 12 of 16 laps instead of 15)
    recover_speed: float = 55.0          # forward at the turning lock afterwards
    recover_forward_m: float = 0.20      # ... at most this far (or blind_max_s) before the dashes are back


@dataclass
class VehicleConfig:
    """Size of the car and its steering, in real metres.

    Steering limits measured by placing the car on a map of the mat (live run 2026-12-21): at full
    lock it turns right with ~13 cm radius but left only with ~21 cm."""

    width_m: float = 0.042               # outside of the wheels
    length_m: float = 0.068
    axle_to_camera_m: float = 0.048      # the car turns about its rear axle, this far behind the lens
    rear_overhang_m: float = 0.015       # rear bumper behind the rear axle
    buffer_m: float = 0.030              # wanted distance between the body and a border line
    left_lock_curvature: float = 5.9     # 1/m at wheel 0 % (0x30): 15-17 cm radius, overhead video 2026-12-22
    right_lock_curvature: float = 7.4    # 1/m at wheel 100 %
    # share of that curvature the car really turns at a speed (m/s): it slides wide when fast.  Measured
    # from the dashes (yaw rate / speed) in runs 2026-12-23 12:24-14:29: the left lock keeps ~0.95 below
    # 6 cm/s and ~0.75 from 12 cm/s on (pink and white); the right one ~0.95 up to 14 cm/s, and slid wide
    # at ~20 cm/s (run 14:29, wheels off the mat).  Between the points: linear.
    left_grip: tuple = ((0.05, 1.0), (0.12, 0.75))
    right_grip: tuple = ((0.10, 1.0), (0.20, 0.75))

    def outline(self) -> np.ndarray:
        """(N, 2) points (forward, right) around the body, from the middle of the rear axle."""
        xs = np.linspace(-self.rear_overhang_m, self.length_m - self.rear_overhang_m, 5)
        w = 0.5 * self.width_m
        return np.array([(x, y) for y in (-w, w) for x in xs] + [(xs[0], 0.0), (xs[-1], 0.0)])

    def curvature(self, steer):
        """Curvature (1/m, + = right) for steering -1 .. +1."""
        return np.where(np.asarray(steer) < 0.0, self.left_lock_curvature, self.right_lock_curvature) * steer

    def grip(self, curvature, v: float):
        """Share of ``curvature`` (sign: side) the car really turns at speed ``v``."""
        left = np.interp(v, *zip(*self.left_grip))
        right = np.interp(v, *zip(*self.right_grip))
        return np.where(np.asarray(curvature) < 0.0, left, right)


@dataclass
class PlannerConfig:
    """Steering for the real car's size on the white mat (``src/planner.py``), in real metres."""

    half_lane_m: float = 0.065           # dashes to either border line (lane ~13 cm)
    border_off_line_m: float = 0.025     # border points closer than this to the line are bits of thick dashes (the
                                         # narrow white mat, run 2026-12-23 17:48: the body "touched" them and crawled),
                                         # unless a border runs on from them (one across the lane)
    keep_dashes_s: float = 0.0           # while the line is in view, a known dash further on that the detector misses
                                         # is still a dash, no border, this long (0 = off).  Else its ink closed the
                                         # lane and the wheel eased off on the way into a corner (run B3-cw, 53.4 s).
                                         # On for the 60 x 160 cm mat clockwise only (exp_cw.json): simulated
                                         # cars came too near the borders of the pink mat with it
    response_delay_s: float = 0.44       # command -> visible motion, measured 0.44-0.48 s
    segments_m: tuple = (0.09, 0.11, 0.14)   # a candidate path is one arc per segment
    steps: int = 4                       # points checked per segment
    centre_weight: float = 0.10          # rear axle on the dashes
    border_weight: float = 1.0           # body closer to a border than VehicleConfig.buffer_m
    outside_weight: float = 6.0          # body over a border line
    edge_weight: float = 20.0            # body closer than edge_gap_m to the mat's edge: hard wall
    edge_gap_m: float = 0.02
    edge_votes: int = 12                 # sightings that make a mat edge real (a single frame may err)
    stop_gap_m: float = 0.005            # best path still comes this close to the edge: stop
    stop_reach_m: float = 0.09           # ... within this distance
    # The mat's edge is a wall: if the chosen path brings any part of the body closer than wall_gap_m
    # to it on the way the car covers before a stop sent now holds it (the response delay, then
    # wall_reach_m plus wall_coast_s of coasting at the speed it may have), the car stops.  Painted
    # border points are too noisy near the car (1-4 cm in the simulator) for such a hard rule: as walls
    # they stopped 20 of 24 simulated laps for good; see ControllerConfig.cross_m for them.
    wall_gap_m: float = 0.005
    wall_reach_m: float = 0.03
    wall_coast_s: float = 0.35
    safe_decel: float = 0.1              # m/s^2: unseen, the measured speed is taken to fade no faster
    max_lag_m: float = 0.15              # unseen, the car may be at most this much further on than the map says
    angle_weight: float = 0.05           # end of the path parallel to the line
    change_weight: float = 0.02          # calm steering
    softness: float = 0.01               # blends nearly equal paths (no jumps between candidates)
    brake_ahead_m: float = 0.30          # line watched for corners
    brake_ahead_s: float = 0.9           # plus the way covered in this time beyond 0.15 m/s (delay + coasting)

    # Local map and measured motion
    cell_m: float = 0.005
    map_radius_m: float = 0.40
    dash_gap_m: float = 0.05
    match_m: float = 0.02                # less than half a dash gap
    rematch_m: float = 0.06              # ... or this, for a chain shifted as a whole by less than match_m apart
    map_keep: float = 0.7                # weight of the remembered position of a dash
    relock_s: float = 2.0                # a line that does not continue the known one is ignored this long
    border_range_m: float = 0.25
    memory_s: float = 3.0                # border and edge points are forgotten after this time
    memory_m: float = 0.10               # ... or this much driving, whichever is longer
    extend_m: float = 0.25               # the line goes on beyond the last dash ...
    bend_window_m: float = 0.08          # ... with the bend of its last this many metres
    max_bend: float = 8.0                # 1/m, at most
    centre_from_borders: bool = True     # without dashes the lane centre is also half a lane from a border
    exit_ahead_m: float = 0.22           # out of a corner: the line must be nearly straight this far ...
    look_ahead_m: float = 0.45           # lookahead for the speed: corners within this distance (far dashes)
    align_at_m: float = 0.10             # (angle between car and line measured here)
    speed_window_s: float = 0.32
    standstill_speed: float = 36.0       # above this throttle the real speed grows about linearly
    min_speed_mps: float = 0.02
    # Blind in a turn the speed per throttle learnt on the way in is far too high: full lock scrubs the
    # car down to 2-4 cm/s (overhead videos 2026-12-22), and the dashes beside the lens edge overstate
    # the speed 2-3x.  Overstated, the car turns too far on the map and the line seems to bend away.
    blind_turn_curvature: float = 3.0    # 1/m (about half lock): turning at least this hard, a blind car is taken
    # to roll as fast as the bench measured at full lock for the throttle in effect (%, m/s), no faster
    lock_speeds: Tuple[Tuple[float, float], ...] = ((36.0, 0.0), (50.0, 0.022), (64.0, 0.045), (82.0, 0.165),
                                                    (86.0, 0.22), (91.0, 0.245), (100.0, 0.31))
    max_speed_mps: float = 0.40


@dataclass
class SimConfig:
    fps: int = 30
    mat_px_per_m: int = 400              # texture resolution of the generated track mat
    wheelbase_m: float = 0.08
    max_steer_deg: float = 28.0
    left_lock_share: float = 1.0         # full-left curvature / full-right curvature
    steer_trim: float = 0.0              # wheel % added by the car itself (servo/linkage offset)
    max_speed_mps: float = 1.2           # speed=100% in metres/second
    steer_latency_s: float = 0.06        # pure transport delay of steering commands
    steer_time_const_s: float = 0.05     # first-order steering servo lag
    accel_time_const_s: float = 0.25     # first-order throttle response
    offtrack_margin_m: float = 0.0       # violation when |lateral| > lane_half_width + margin
    render_max_dist_m: float = 6.0
    race_duration_s: float = 60.0
    noise_std: float = 4.0               # per-frame camera noise (0 disables)
    lens_shading: bool = False           # darken the picture's sides like the real lens (vision.dark.lens_shade)


@dataclass
class CarConfig:
    """Network + packet protocol of the "Tech FPV Car" (see starter/beginner_car_control.py)."""

    ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    base_packet_hex: str = "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
    steering_byte_offset: int = 9
    throttle_byte_offset: int = 10
    checksum_byte_offset: int = 14
    checksum_input_offsets: tuple = (9, 10, 11)

    steering_center: int = 0x80
    steering_min: int = 0x30             # full lock at wheel = 0 (left); bench: 0x28 and 0x20 turn no further
    steering_max: int = 0xC0             # full lock at wheel = 100 (right)
    # Turning ability at full lock, 1/m in units where the lane is 0.30 m wide (real radius ~1.2 lane
    # widths, plausible 2.0 .. 3.5 from the live runs).  Best estimate 2.7; assuming a bit
    # less makes the car turn in earlier, which costs little if it turns better than that.
    full_lock_curvature: float = 4.0
    # Correction for a car that pulls to one side, in wheel % (negative = left), applied only when
    # the UDP packet is built: wheel 50 % is sent as 50 + steer_trim (-5 -> 0x78), while 0 % and
    # 100 % still reach full lock.  HUD and CSV show the wheel before this correction.
    steer_trim: float = -5.0             # straight ahead stays 0x78 (was -6 with steering_min 0x40)
    steering_invert: bool = False        # flip if the car steers the wrong way

    throttle_stop: int = 0x80
    throttle_min_moving: int = 0x84      # smallest byte that overcomes static friction
    throttle_max: int = 0x9A             # byte sent at speed = 100 (raise carefully!)
    throttle_invert: bool = False        # flip if "forward" drives backward
    throttle_cap: int = 0xFF             # never send more than this (0xFF = no cap); CLI: --max-throttle
    # Backwards (negative speed, three-point turns only): 0x7A .. 0x68.  Bench 2026-12-22, wheels up:
    # 0x7C nothing, 0x7A..0x72 smooth.  On the pink mat at full right lock for 1 s: 0x76 0 cm, 0x72 1.7,
    # 0x70 1.9, 0x6E 2.3, 0x6C 2.2 cm (all ~7 degrees of yaw): 0x6E is used (controller.reverse_speed).
    reverse_min_moving: int = 0x7A       # byte at the smallest reverse speed (closest to 0x80 that spins the wheels)
    reverse_max: int = 0x68              # byte at reverse speed 100, and the hard limit backwards (mirror of 0x98)

    heartbeat_hz: float = 20.0
    stop_repeats: int = 10
    command_timeout_s: float = 0.4       # no new command for this long -> heartbeat sends stop
    decoder_threads: int = 0             # RTSP video decoder; 0 = OpenCV's default (one per core), whose frame
                                         # threading held back 9 frames (0.35 s) of a 25 FPS H.264 stream on a
                                         # 10-core Mac.  CLI: --decoder-threads.  planner.response_delay_s
                                         # (0.44 s) was measured with 0: change the two together, as exp_*.json do
                                         # (1 thread, 0.20 s): mixed, simulated cars turned late
    stream_fps: float = 25.0             # measured RTSP rate (the stream itself wrongly reports 30)
    fallback_fps: float = 25.0           # webcam only: used when it does not report FPS


@dataclass
class OverlayConfig:
    line_color_bgr: tuple = (0, 255, 255)   # yellow
    text_color_bgr: tuple = (0, 255, 0)     # green
    line_thickness: int = 4
    font_scale: float = 0.8


@dataclass
class RecorderConfig:
    root_dir: str = "recordings"
    fourcc: str = "mp4v"
    queue_size: int = 64                    # frames buffered for the writer thread


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    car: CarConfig = field(default_factory=CarConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _apply(obj: Any, overrides: dict) -> None:
    valid = {f.name: f for f in fields(obj)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        elif isinstance(current, tuple):
            setattr(obj, key, tuple(value))
        else:
            setattr(obj, key, type(current)(value) if current is not None else value)


def load_config(path: Optional[Union[str, Path]] = None) -> Config:
    """Default config, optionally overridden by a (partial) JSON file, e.g.

    {"vision": {"lane_width_m": 0.25}, "car": {"ip": "192.168.1.1"}}
    """
    cfg = Config()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            _apply(cfg, json.load(fh))
    return cfg
