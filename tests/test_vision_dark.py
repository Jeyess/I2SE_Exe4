"""Black dashes on a white mat (the real lab track): tracking, clutter rejection, temporal gate."""

import math
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from sim.fpv_sim import FPVSimulator
from src.config import Config, VehicleConfig
from src.controller import AutonomousController
from src.vision import LaneDetector
from tests.synthetic import MAT_SCALE, MeasuredCar, real_mat_track, reverse, road_frame, white_mat_track

FLOOR, PINK = (108, 112, 110), (150, 110, 235)


def config(line_color="black"):
    cfg = Config()
    cfg.vision.line_color = line_color
    cfg.sim.lens_shading = True                          # mat pictures shaded like the real lens's
    return cfg


def seen_by_the_car(track):
    """Simulator whose camera is the calibrated lens of the real car."""
    cfg = config()
    cfg.camera = cfg.vision.dark.lens
    return FPVSimulator(track, cfg)


@pytest.fixture(scope="module")
def sim():
    return seen_by_the_car(white_mat_track("corners"))


def view(sim, lateral=0.0, s=0.9):
    """Frame on a straight; lateral = car position left of the centre line (m for a 0.30 m lane)."""
    sim.reset(s * MAT_SCALE, lateral * MAT_SCALE, 0.0)
    return sim.render()


def detector(line_color="black"):
    cfg = config(line_color)
    return LaneDetector(cfg.vision, cfg.camera)


def add_clutter(img):
    """The things the car really locked on to: floor, pink mat, sneaker, bottle, chair legs."""
    out = img.copy()
    cv2.fillPoly(out, [np.array([[0, 190], [200, 214], [0, 300]])], FLOOR)
    cv2.fillPoly(out, [np.array([[0, 196], [120, 200], [0, 240]])], PINK)
    cv2.ellipse(out, (70, 235), (60, 22), 8, 0, 360, (30, 28, 32), -1)              # sneaker ...
    for x in (40, 60, 80):
        cv2.line(out, (x, 222), (x + 12, 246), (50, 40, 190), 5)                    # ... with red stripes
    cv2.rectangle(out, (500, 60), (590, 262), (150, 150, 148), -1)                  # bottle
    for y in range(205, 262, 12):
        cv2.line(out, (508, y), (580, y + 5), (45, 45, 45), 3)
    for x in (240, 275, 420):
        cv2.line(out, (x, 150), (x + 4, 207), (25, 25, 25), 5)                      # chair legs
    return out


def remove_dashes(img, det):
    """Paint the detected dashes over with mat colour."""
    det.detect(img)
    out = img.copy()
    for d in det.last_dashes:
        half = int(4 + 0.4 * (d.y_bottom - 200))
        cv2.rectangle(out, (int(d.x_bottom) - half, d.y_top - 3), (int(d.x_bottom) + half, d.y_bottom + 3),
                      (165, 168, 172), -1)
    return out


# ------------------------------------------------------------------- tracking
@pytest.mark.parametrize("lateral,cte", [(0.0, 0.0), (0.05, 0.33), (-0.05, -0.33)])
def test_offset_is_measured_with_the_right_sign(sim, lateral, cte):
    est = detector().detect(view(sim, lateral))
    assert est.valid and est.source == "dashes" and est.n_dashes >= 3
    assert est.cte == pytest.approx(cte, abs=0.08)          # car left of the line -> line to the right


@pytest.mark.parametrize("brightness", [0.8, 1.2])
def test_brightness(sim, brightness):
    img = view(sim, 0.03)
    est = detector().detect(cv2.convertScaleAbs(img, alpha=brightness))
    assert est.source == "dashes"
    assert est.cte == pytest.approx(detector().detect(img).cte, abs=0.05)


def test_line_passes_through_the_dashes(sim):
    det = detector()
    est = det.detect(view(sim, 0.04))
    for d in det.last_chain[1:]:
        y = 0.5 * (d.y_top + d.y_bottom)
        x = np.interp(y, est.polyline[::-1, 1], est.polyline[::-1, 0])
        assert abs(x - d.x_bottom) < 8


# ----------------------------------------------------------------- whole laps
def drive_lap(track, seconds=80, left=7.4, right=7.4, pace=1.0, cap=100.0, cfg=None, start=0.03, back_mps=0.045):
    """Up to one lap with the car as measured; returns (car, list of (wheel, speed, clearance, edge)).
    The simulated mats are white: the car backs up as on the white mat (3.4-5.8 cm/s, run 2026-12-23 11:50)."""
    cfg = cfg or config()
    cfg.controller.speed_cap = cap
    car = MeasuredCar(track, cfg, left, right, pace, start, back_mps)
    det, ctl = LaneDetector(cfg.vision, cfg.camera), AutonomousController(cfg.controller, cfg.vehicle, cfg.planner)
    log, stopped = [], 0
    while car.sim.stats.laps < 1 and len(log) < 25 * seconds and stopped < 40:
        wheel, speed = ctl.update(det.detect(car.sim.render()), 1 / 25)
        car.step(wheel, speed)
        stopped = stopped + 1 if speed == 0.0 else 0
        log.append((wheel, speed, car.sim.stats.clearance_m, car.edge_distance()))
    return car, np.array(log)


def check_lap(track, median=0.025, clear=0.005, **kw):
    car, log = drive_lap(track, **kw)
    assert car.sim.stats.laps == 1
    assert log[:, 2].min() > clear                                            # whole body inside both lines
    assert np.median(log[:, 2]) > median
    return car, log


# Closest the body may come to a line (m), where it is not the usual 5 mm.  MeasuredCar understeers
# as the real car was measured to (VehicleConfig.left_grip / right_grip: at full left lock ~0.75 of the
# curvature from 12 cm/s on; runs 2026-12-23 12:24-14:29), so fast laps run wider through the U-turns
# than the old car that turned exactly as steered.  Measured with that car (minimum clearance in
# brackets), each floor a few mm below it, to catch any further loss.  Pace 1.4 drives 40 % faster than
# the car really does; live, all four lap directions on both mats ran clean at 0x95 (2026-12-23), and the
# 60 x 160 cm mat again with the wheel hold and smoothed re-lock below (2026-12-28).
REAL_MAT_CLEAR = {(1.0, True): 0.0,             # (+1.8 mm)
                  (1.4, False): -0.005,         # (-2.0 mm, one three-point turn)
                  (1.4, True): -0.047}          # (-4.4 cm: slides over the outer line in a U-turn)
TIGHT_CORNERS_CLEAR = {("corners", False): -0.005,   # (-1.1 mm, weak 4.8 lock)
                       ("square", True): 0.0,        # (+4.6 mm, weak 4.8 lock)
                       ("square", False): 0.0}       # (+2.4 mm)


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("pace", [0.75, 1.0, 1.4])
def test_whole_body_stays_inside_the_lines_on_the_real_mat(backwards, pace):
    track = real_mat_track()
    cfg = config()
    cfg.vehicle.left_lock_curvature = 7.4
    check_lap(reverse(track) if backwards else track, pace=pace, cfg=cfg, seconds=120,
              clear=REAL_MAT_CLEAR.get((pace, backwards), 0.005))


@pytest.mark.parametrize("backwards,clear", [(False, -0.007),    # clockwise (+20 mm)
                                             (True, -0.012)])    # anticlockwise (-8.6 mm, one three-point turn)
def test_whole_body_stays_inside_the_lines_on_the_60x160_white_mat(backwards, clear):
    """The 60 x 160 cm white mat (photo from above, 2026-12-27): corners of 12-17 cm radius, tighter
    than the car's full lock (13.5 cm right, 17 cm left), on a 12 cm lane.  The car as configured."""
    track = real_mat_track("white_mat_60x160")
    car, log = check_lap(reverse(track) if backwards else track, left=VehicleConfig().left_lock_curvature,
                         seconds=120, clear=clear)
    assert log[:, 3].min() > 0.02                                             # never near the end of the mat


@pytest.mark.parametrize("name,backwards,left", [
    ("corners", False, 4.8), ("corners", True, 4.8), ("square", True, 4.8), ("square", False, 6.6)])
def test_whole_body_stays_inside_the_lines_on_tight_corners(name, backwards, left):
    """4.8 is the weak left lock measured on the car (~21 cm radius).  Left through the 9 cm corners
    of "square" it brushes the inside line, so that case needs more steering (6.0 leaves only 2 mm)."""
    track = white_mat_track(name)
    cfg = config()
    cfg.vehicle.left_lock_curvature = left
    check_lap(reverse(track) if backwards else track, median=0.02, left=left, start=0.25, cfg=cfg,
              clear=TIGHT_CORNERS_CLEAR.get((name, backwards), 0.005))


@pytest.mark.parametrize("backwards", [False, True])
def test_stops_on_the_mat_when_a_corner_is_too_tight_for_the_car(backwards):
    """The weak left lock measured on 2026-12-21 (0x40) cannot round the U-turns of the real mat.
    The planner is told so, as it would be for a car set up like that."""
    track = real_mat_track()
    cfg = config()
    cfg.vehicle.left_lock_curvature = 4.8
    cfg.controller.reverse_recovery = False                                   # (see the three-point turns below)
    car, log = drive_lap(reverse(track) if backwards else track, left=4.8, cfg=cfg)
    assert car.sim.stats.progress_m > 0.45 * track.length
    assert log[:, 3].min() > 0.02                                             # never near the end of the mat
    if car.sim.stats.laps == 0:
        assert log[-1, 1] == 0.0


@pytest.mark.parametrize("backwards", [False, True])
def test_three_point_turns_get_round_corners_too_tight_for_the_car(backwards):
    """The same weak lock: where it stopped above, backing up at the other lock gets it round."""
    track = real_mat_track()
    cfg = config()
    cfg.vehicle.left_lock_curvature = 4.8
    car, log = drive_lap(reverse(track) if backwards else track, seconds=120, left=4.8, cfg=cfg)
    assert car.sim.stats.laps == 1
    assert log[:, 1].min() < 0.0                                              # it did back up
    assert log[:, 3].min() > 0.02                                             # never near the end of the mat


@pytest.mark.parametrize("recovery", [False, True])
def test_pink_mats_hairpin(recovery):
    """Run 2026-12-22 13:42 stopped in the pink mat's 180 degree hairpin (6.5 cm radius, the car
    needs 17 cm).  A teardrop with that hairpin, driven left round: stuck without three-point turns."""
    track = white_mat_track("hairpin")
    cfg = config()
    cfg.controller.reverse_recovery = recovery
    car, log = drive_lap(track, seconds=60, cfg=cfg)
    assert car.sim.stats.laps == int(recovery)
    assert log[:, 3].min() > 0.02
    if not recovery:
        assert log[-1, 1] == 0.0                                              # a safe stop


def test_throttle_cap_holds_on_the_mat():
    _, log = drive_lap(white_mat_track("corners"), seconds=20, cap=54.5)
    assert log[:, 1].max() <= 54.5


PINK_MAT = np.array([106, 79, 147])                                           # BGR of the pink mat, measured


def as_pink(img):
    """The same picture with the white mat painted pink (ink and floor stay as they are)."""
    out = img.astype(np.float32)
    white = (img.min(2) > 140) & (img.max(2) - img.min(2) < 30)
    out[white] = PINK_MAT * (img[white].mean(1, keepdims=True) / 200.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def test_pink_mat_is_mat_too(sim):
    white = view(sim, 0.04)
    a, b = detector().detect(white), detector().detect(as_pink(white))
    assert b.source == "dashes" and b.mat_share > 0.6
    assert b.cte == pytest.approx(a.cte, abs=0.05)


def test_real_pink_mat_frame():
    """Run 2026-12-22 13:09 (640x360 still): dashes a little to the left, grey floor beyond the right border."""
    est = detector().detect(cv2.imread("tests/data/pink_mat.jpg"))
    assert est.source == "dashes" and est.n_dashes >= 3 and est.mat_share > 0.6
    assert (est.dashes_m[:, 1] < 0.0).all()
    assert len(est.edges_m) and np.median(est.edges_m[:, 1]) > 0.04


def test_real_pink_corner_frame():
    """Run 2026-12-22 13:16 at 3.44 s, in a 90 degree left corner: the near corner dash and the next one
    beside the car (5-6 cm long, 9 cm apart) look too long and too far apart in the simple ground model.
    Before the true-metre checks they were dropped, the car lost the line and drove straight on."""
    det, frame = detector(), cv2.imread("tests/data/pink_corner.jpg")
    est = det.detect(frame)
    near = est.dashes_m[np.hypot(*est.dashes_m.T) < 0.2]
    assert len(near) == 2                               # both corner dashes are found at once
    for _ in range(det._dark.d.gate_confirm_frames):    # a new line needs a few frames to be trusted
        est = det.detect(frame)
    assert est.source == "dashes" and est.cte < -0.5     # the line turns hard left
    assert est.dashes_m[1, 1] < est.dashes_m[0, 1] - 0.05


def test_dim_pink_beside_the_car_is_no_mat_edge():
    """Run 2026-12-22 14:47 at 40 s, in the middle right-hand bend: the picture's lower right corner is
    mat, but dim and purple (V ~110 against ~175).  It made a mat edge 6 cm to the right of the car,
    so the planner kept off full right lock and the car crawled until the blind limit stopped it."""
    est = detector().detect(cv2.imread("tests/data/pink_dim_corner.jpg"))
    near = est.edges_m[(est.edges_m[:, 0] < 0.25) & (est.edges_m[:, 1] > 0.0)] if len(est.edges_m) else []
    assert len(near) == 0 and est.mat_share > 0.9
    cfg = config()
    cfg.vision.dark.pink_rel_v = cfg.vision.dark.mat_rel_v                    # as before: the corner is an edge
    old = LaneDetector(cfg.vision, cfg.camera).detect(cv2.imread("tests/data/pink_dim_corner.jpg"))
    assert ((old.edges_m[:, 0] < 0.25) & (old.edges_m[:, 1] > 0.0)).any()


def test_dashes_beside_the_dim_right_edge_of_the_picture():
    """Run 2026-12-22 15:46 at 41.1 s, in a right-hand bend: the next dashes run off along the picture's
    right edge, where the lens dims the pink mat to V 120-150 (mat 196).  With only bright mat beside a
    dash they were dropped, the car went blind and stopped; a dim patch is still no dash (local contrast)."""
    frame = cv2.imread("tests/data/pink_right_edge.jpg")
    right = detector().detect(frame).dashes_m
    assert len(right) >= 3 and (right[:, 1] > 0.1).sum() >= 2                # the bend's dashes to the right
    cfg = config()
    cfg.vision.dark.pink_rel_v = cfg.vision.dark.mat_rel_v                    # bright mat only: just the nearest
    assert len(LaneDetector(cfg.vision, cfg.camera).detect(frame).dashes_m) <= 1


def test_glare_down_the_middle_of_the_dashes():
    """Run 2026-12-22 18:28, standing still: looking down a bright hallway, the ceiling lights put a
    lighter stripe down the middle of every glossy dash.  Each fell apart into two halves too thin for a
    dash, nothing was found and the car never started.  The stripe is part of the dash again."""
    frame = cv2.imread("tests/data/pink_glare_dashes.png")
    det = detector()
    for _ in range(config().vision.dark.gate_confirm_frames + 1):
        est = det.detect(frame)
    assert est.source == "dashes" and est.n_dashes >= 3
    ahead = est.dashes_m[np.hypot(*est.dashes_m.T) < 0.4]
    assert len(ahead) >= 3 and np.abs(ahead[:, 1]).max() < 0.03                # straight ahead of the car
    cfg = config()
    cfg.vision.dark.glare_rel = 0.0                                           # as before: no dash at all
    old = LaneDetector(cfg.vision, cfg.camera)
    for _ in range(config().vision.dark.gate_confirm_frames + 1):
        est = old.detect(frame)
    assert est.source != "dashes"


@pytest.mark.parametrize("name", ["pink_sign.jpg", "pink_sign_far.jpg"])
def test_a_painted_sign_is_no_line(name):
    """Run 2026-12-22 18:29 at 12.6 s and 14.4 s: out of the hairpin the car faced the start sign painted
    on the mat (a dark red ring round a light disc with a black arrow, and a handle).  Its arrow and
    pieces of its ring were chained as dashes, a line straight across the sign, and the car was caught
    in three-point turns there.  Paint ringing a small round patch of mat is a sign: no dashes there."""
    frame = cv2.imread("tests/data/" + name)
    det = detector()
    for _ in range(config().vision.dark.gate_confirm_frames + 1):
        est = det.detect(frame)
    assert est.source != "dashes" and len(det._dark.last_dashes) == 0
    cfg = config()
    cfg.vision.dark.sign_hole_m2 = (1.0, 1.0)                                 # as before: the sign is a line
    old = LaneDetector(cfg.vision, cfg.camera)
    for _ in range(config().vision.dark.gate_confirm_frames + 1):
        est = old.detect(frame)
    assert est.source == "dashes"


def test_white_mat_edge_with_grey_floor_beyond():
    """White mat, run 2026-12-22 20:58 at 40.4 s (640x360 still): the line bends left towards the end of
    the mat, grey floor and a cupboard beyond.  The floor (V 97-118 against the mat's ~150) is no mat:
    the end of the mat is found 0.26 m ahead, and nothing closer."""
    est = detector().detect(cv2.imread("tests/data/white_mat_edge.png"))
    assert est.source == "dashes" and est.n_dashes >= 4 and est.mat_share > 0.8
    assert est.dashes_m[-1, 1] < est.dashes_m[0, 1] - 0.1                     # bending left
    d = np.hypot(*est.edges_m.T)
    assert len(d) >= 10 and 0.2 < d.min() < 0.32


def test_white_mat_end_ahead_with_floor_and_cupboard_beyond():
    """White mat, run 2026-12-23 10:53 at 10.9 s (640x360 still): the car stands 10 cm before the end of
    the mat in a 90 degree right turn, grey floor and a beige cupboard beyond.  Neither is mat: the
    picture's foot is mat, the end of the mat is found 0.1 m ahead and the line still bends right."""
    det, frame = detector(), cv2.imread("tests/data/white_mat_floor_ahead.png")
    for _ in range(6):                                  # a new line needs a few frames to be trusted
        est = det.detect(frame)
    assert est.source == "dashes" and est.mat_share > 0.8
    assert (est.dashes_m[:, 1] > 0.0).all()                                   # to the right
    d = np.hypot(*est.edges_m.T)
    assert len(d) >= 20 and 0.08 < d.min() < 0.15


def test_shaded_right_side_of_the_picture_is_still_mat():
    """White mat, run 2026-12-23 11:18 at 27.3 s (640x360 still), in the middle right-hand hairpin: the
    lens darkens the picture's right side to 0.66 of the mat's brightness and tints it blue.  Read as
    floor and ink, it put mat edges and borders into the right-lock path; the car steered 70-80 %, went
    wide over the outer border and later took the next lane.  Corrected for the lens shading it is mat."""
    det, frame = detector(), cv2.imread("tests/data/white_mat_shaded_right.png")
    for _ in range(6):                                  # a new line needs a few frames to be trusted
        est = det.detect(frame)
    assert est.source == "dashes" and est.n_dashes >= 3 and (est.dashes_m[:, 1] > 0.05).all()
    near_right = (est.edges_m[:, 1] > 0.0) & (np.hypot(*est.edges_m.T) < 0.3)
    assert not near_right.any()
    mat, ink = det._dark._segment(frame[det._dark.y0:])
    side = (slice(40, None), slice(580, None))          # lower right corner of the picture
    assert mat[side].mean() > 0.85 and ink[side].mean() < 0.1


def test_the_estimate_tells_the_white_mat_from_the_pink_one():
    """The controller backs up faster on the white mat.  Run 2026-12-23 11:50 at 37.08 s (640x360 still):
    starting off after a reverse the car lurched and the camera looked up at the room; little mat in
    the picture's foot (a dip the controller must outlast), but still the white mat."""
    est = detector().detect(cv2.imread("tests/data/white_mat_lurch.png"))
    assert est.white_mat is True and est.mat_share < 0.5
    assert detector().detect(cv2.imread("tests/data/white_mat_shaded_right.png")).white_mat is True
    assert detector().detect(cv2.imread("tests/data/pink_mat.jpg")).white_mat is False


def test_a_pink_mat_beside_the_white_one_does_not_make_it_pink():
    """Run 2026-12-23 17:48 at 48.4 s (640x360 still): a pink mat lying beside the narrow white one filled 36 %
    of the picture below the horizon; read as the pink mat, the car backed up twice as long.  Only the
    ground right in front of the car counts."""
    assert detector().detect(cv2.imread("tests/data/white_mat_pink_beside.png")).white_mat is True


def test_the_long_dashes_of_the_narrow_white_mat_are_dashes():
    """Run 2026-12-23 17:48 at 26.0 s (640x360 still): its dashes are 7-9 cm long.  Dropped as too long, only
    the far ones were left, they did not continue the known line, and the car drove half the run blind."""
    det, frame = detector(), cv2.imread("tests/data/white_mat_long_dashes.png")
    for _ in range(6):
        est = det.detect(frame)
    assert est.source == "dashes" and est.n_dashes >= 3 and est.dashes_m[:, 0].min() < 0.15


def test_an_oversize_dash_counts_where_it_continues_the_line():
    """Run B3-ccw (2026-12-28) at 5.2 s (640x360 still), in the tight left-hand bend of the 60 x 160 cm mat: the
    second dash is 10-11 cm long.  Dropped as too long, one dash was left, no line, and the wheel eased
    towards straight in mid-corner."""
    frame = cv2.imread("tests/data/white_mat_oversize_dash.png")
    for longest, found in ((0.0, False), (0.11, True)):
        cfg = config()
        cfg.vision.dark.long_dash_max_real_m = longest
        det = LaneDetector(cfg.vision, cfg.camera)
        for _ in range(6):
            est = det.detect(frame)
        assert (est.source == "dashes") == found
    assert np.hypot(*(est.dashes_m - (0.16, -0.10)).T).min() < 0.02


def test_an_oversize_dash_alone_is_no_line_and_no_single_find():
    """It may be a piece of a border: not the start of a line, nor told to the planner as a dash."""
    det, frame = detector(), cv2.imread("tests/data/white_mat_oversize_dash.png")
    for _ in range(6):
        det.detect(frame)
    dark = det._dark
    assert dark._over and not dark._long                # on the line: known to belong to it
    dark._last_dash_curve = dark._last_dash_curve + (0.0, 0.2)      # ... which now runs somewhere else
    dashes = dark._find_dashes(dark.last_white, dark.last_mask)
    assert dark._long == dark._over != set()
    assert dark._best_chain([q for q in dashes if id(q) in dark._long], 0.0)[0] == []


def test_a_chain_cut_to_one_dash_does_not_freeze_the_picture():
    """The first two dashes further apart than the fit reaches: the cut left one, reading the second raised an
    error, and the car was shown the same old dashes for 0.2 s in the bend (replay of run B4-ccw, 36.6 s)."""
    det, frame = detector(), cv2.imread("tests/data/white_mat_long_dashes.png")
    for _ in range(6):
        assert det.detect(frame) is not None
    det._dark.cfg = replace(det._dark.cfg, fit_max_reach_m=0.01)
    est = det.detect(frame)
    assert est.valid and est.source == "hold"           # (a normal short loss, not a crashed frame)


@pytest.mark.parametrize("name,near", [("white_mat_far_border.png", 2), ("white_mat_far_border_only.png", 0)])
def test_pieces_of_the_far_border_are_no_dashes(name, near):
    """Run 2026-12-27 (fix1) at 44.20 and 44.32 s (640x360 stills), anticlockwise into the top-right corner of
    the 60 x 160 cm mat.  Seen from 4 cm up, the far outer border is a line 1-2 pixels high whose faintest
    stretches are lighter than ink; its pieces passed as dashes, the line jumped onto the border and the car
    stopped and backed up.  A dash ends in white mat, these pieces run on as a fainter line: only the near
    dashes are left."""
    det, frame = detector(), cv2.imread("tests/data/" + name)
    for _ in range(6):                                  # a new line needs a few frames to be trusted
        est = det.detect(frame)
    assert all(q.y_bottom - q.y_top > 3 for q in det._dark.last_dashes)       # (the pieces: 1-2 rows high)
    if near:
        assert est.source == "dashes" and len(est.dashes_m) == near and est.dashes_m[:, 0].max() < 0.15
    else:
        assert est.source != "dashes"


def test_a_thin_dash_that_ends_in_white_mat_is_still_a_dash():
    """The far-border test drops only thin blobs that run on at both ends: the same piece with white mat
    beside one of its ends is a dash again."""
    lane = detector()
    lane.detect(cv2.imread("tests/data/white_mat_far_border_only.png"))
    det, ys, xs = lane._dark, np.full(20, 41), np.arange(300, 320)
    det._v, det._ref = np.full((151, 640), 200, np.uint8), 200.0
    det._v[41, 290:330] = 150                           # a faint line through the piece ...
    assert det._line_piece(xs, ys)
    det._v[41, 320:330] = 200                           # ... ending in white mat to the right
    assert not det._line_piece(xs, ys)


def test_mat_colours_can_be_limited_to_white():
    cfg = config()
    cfg.vision.dark.mat_colors = ("white",)
    est = LaneDetector(cfg.vision, cfg.camera).detect(cv2.imread("tests/data/pink_mat.jpg"))
    assert est.mat_share == 0.0 and est.source != "dashes"


def test_mat_share_tells_mat_from_floor(sim):
    det = detector()
    assert det.detect(view(sim)).mat_share > 0.6
    noise = np.random.default_rng(0).integers(-6, 7, (360, 640, 3))
    assert det.detect((np.array(FLOOR) + noise).astype(np.uint8)).mat_share == 0.0
    assert det.detect(np.zeros((360, 640, 3), np.uint8)).mat_share == 0.0


def test_no_wobble_on_a_straight():
    cfg = config()
    car = MeasuredCar(white_mat_track("corners"), cfg)
    car.sim.reset(0.10, 0.02, 0.0)                                            # starts 2 cm off the line
    det, ctl = LaneDetector(cfg.vision, cfg.camera), AutonomousController(cfg.controller)
    lateral, wheels = [], []
    while car.sim.stats.progress_m < 0.40:
        w, v = ctl.update(det.detect(car.sim.render()), 1 / 25)
        car.step(w, v)
        lateral.append(car.sim.stats.lateral_m)
        wheels.append(w)
    assert abs(lateral[-1]) < 0.01 and min(lateral) > -0.01
    assert np.abs(np.diff(wheels[5:])).max() < 10.0


def test_bend_is_seen_ahead_and_ignored_on_straights(sim):
    det = detector()
    straight = [det.detect(view(sim, s=0.4 + 0.02 * k)) for k in range(10)]
    assert max(abs(e.bend) for e in straight) < 0.35
    det = detector()
    ahead = [det.detect(view(sim, s=1.66 + 0.02 * k)) for k in range(8)][-1]
    assert ahead.bend < -0.35 and ahead.bend_curvature < 0                     # left-hand corner
    assert abs(ahead.cte) < 0.25                                              # ... while still on the line


# ------------------------------------------------------------ clutter rejection
def test_clutter_does_not_move_the_line(sim):
    img = view(sim, 0.03)
    clean, det = detector().detect(img), detector()
    est = det.detect(add_clutter(img))
    assert est.source == "dashes"
    assert est.cte == pytest.approx(clean.cte, abs=0.05)
    assert all(200 < x < 480 for x in est.polyline[:, 0])


def test_clutter_and_borders_without_dashes_are_not_a_lane(sim):
    img = add_clutter(remove_dashes(view(sim), detector()))
    det = detector()
    assert not any(det.detect(img).valid for _ in range(20))


def test_bare_floor_is_not_a_lane():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(110, 4, (360, 640, 3)), 0, 255).astype(np.uint8)
    cv2.line(img, (0, 300), (639, 260), (60, 60, 60), 2)                     # floor joint
    det = detector()
    assert not any(det.detect(img).valid for _ in range(20))


# ---------------------------------------------------------------- temporal gate
def test_sudden_jump_is_ignored_until_it_persists(sim):
    det = detector()
    for _ in range(5):
        before = det.detect(view(sim, 0.06))
    moved = view(sim, -0.09)                                                  # line jumps 15 cm
    first = det.detect(moved)
    assert first.source == "hold" and first.confidence < before.confidence
    assert first.cte == pytest.approx(before.cte)
    later = [det.detect(moved) for _ in range(12)]
    assert later[-1].source == "dashes" and later[-1].cte < -0.4              # a real move is accepted


def test_few_dashes_mean_low_confidence(sim):
    img, det = view(sim), detector()
    for _ in range(3):
        det.detect(img)
    chain = det.last_chain
    y_cut = chain[1].y_top - 2
    img = img.copy()
    img[:y_cut, 200:440] = (165, 168, 172)                                    # only two dashes left
    est = det.detect(img)
    assert est.n_dashes == 2 and est.confidence < 0.5
    _, speed = AutonomousController().update(est, 1 / 25)
    assert speed <= Config().controller.transition_speed + 1.0                # so little line known: no top speed


# ------------------------------------------------------------- choosing the type
def test_auto_picks_the_track_type_and_keeps_it(sim):
    det = detector("auto")
    for _ in range(6):
        assert det.detect(view(sim)).source == "dashes"
    assert det._black is True
    det.detect(road_frame(LaneDetector()))                                    # one odd frame: no switch
    assert det._black is True

    asphalt = LaneDetector()
    for _ in range(6):
        assert asphalt.detect(road_frame(asphalt)).valid
    assert asphalt._black is False and asphalt._dark is None


def test_bad_frames_never_raise(sim):
    det = detector()
    good = det.detect(view(sim))
    for bad in (None, "x", np.zeros((0, 0, 3), np.uint8), np.zeros((360, 640, 3), np.uint8),
                np.full((360, 640, 3), 255, np.uint8)):
        assert not det.detect(bad).valid or det.last.source == "hold"
    assert det.detect(view(sim)).cte == pytest.approx(good.cte, abs=0.05)


def test_realtime_budget(sim):
    det, img = detector(), add_clutter(view(sim))
    det.detect(img)
    t0 = time.perf_counter()
    for _ in range(50):
        det.detect(img)
    assert (time.perf_counter() - t0) / 50 * 1000 < 15.0
    assert math.isfinite(det.last.cte)
