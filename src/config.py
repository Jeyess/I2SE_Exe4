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
from typing import Any, Optional, Union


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
    height_m: float = 0.06      # lens height above the ground plane


@dataclass
class VisionConfig:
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
    # Steering PID on e = cte + heading_gain * heading_error (both normalised).
    # Tuned by headless grid search (see docs/results.md): ~2 cm mean lateral error.
    kp: float = 0.45
    ki: float = 0.02
    kd: float = 0.02
    heading_gain: float = 0.3
    curvature_ff: float = 0.0            # feed-forward steering per (1/m) of curvature (+ = right)
    integral_limit: float = 0.5
    max_wheel_rate: float = 450.0        # max |d wheel / dt| in %/s (<= 18 %/frame at 25 FPS)

    # Dynamic speed (percent).
    max_speed: float = 85.0
    min_speed: float = 35.0
    steer_slowdown: float = 0.55         # 0..1 speed loss at full steering lock
    curvature_slowdown: float = 0.55     # 0..1 speed loss at curvature_ref
    curvature_ref: float = 3.0           # 1/m ("sharp" corner)
    low_confidence_speed: float = 25.0
    lost_timeout_s: float = 0.5          # no valid lane for this long -> stop


@dataclass
class SimConfig:
    fps: int = 30
    mat_px_per_m: int = 400              # texture resolution of the generated track mat
    wheelbase_m: float = 0.08
    max_steer_deg: float = 28.0
    max_speed_mps: float = 1.2           # speed=100% in metres/second
    steer_latency_s: float = 0.06        # pure transport delay of steering commands
    steer_time_const_s: float = 0.05     # first-order steering servo lag
    accel_time_const_s: float = 0.25     # first-order throttle response
    offtrack_margin_m: float = 0.0       # violation when |lateral| > lane_half_width + margin
    render_max_dist_m: float = 6.0
    race_duration_s: float = 60.0
    noise_std: float = 4.0               # per-frame camera noise (0 disables)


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
    steering_min: int = 0x40             # full lock at wheel = 0 (left)
    steering_max: int = 0xC0             # full lock at wheel = 100 (right)
    steering_invert: bool = False        # flip if the car steers the wrong way

    throttle_stop: int = 0x80
    throttle_min_moving: int = 0x84      # smallest byte that overcomes static friction
    throttle_max: int = 0x9A             # byte sent at speed = 100 (raise carefully!)
    throttle_invert: bool = False        # flip if "forward" drives backward

    heartbeat_hz: float = 20.0
    stop_repeats: int = 10
    fallback_fps: float = 25.0           # used when the stream does not report FPS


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
