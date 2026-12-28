# Tuning Notes

The measurements, live runs and simulator batches behind the defaults in [`src/config.py`](../src/config.py), grouped by topic. The [README](../README.md#usage) gives the short version. Runs are cited by the date and time of their recording (`recordings/<date>_<time>_...`); parameter names are those of `src/config.py` (`controller.` = `ControllerConfig`, `planner.` = `PlannerConfig`, `vehicle.` = `VehicleConfig`, `car.` = `CarConfig`, `dark.` / `vision.dark.` = `DarkLineConfig`).

## Contents

1. [Vision & Surface Detection](#1-vision--surface-detection)
2. [Body-Aware Planning & Slip Model](#2-body-aware-planning--slip-model)
3. [Speed Control & Braking](#3-speed-control--braking)
4. [Three-Point Turn Recovery](#4-three-point-turn-recovery)
5. [Steering Calibration](#5-steering-calibration)
6. [Test Clearance Floors](#6-test-clearance-floors)

## 1. Vision & Surface Detection

### Track type, mat colours and dash sizes

`--line-color white` tracks white dashes on asphalt, `--line-color black` tracks black dashes on a white or bright pink mat (`vision.dark.mat_colors`; the darker grey floor is never mat). Dashes beside the car in a tight corner look too long and too far apart in the detector's simple ground model, so a dash may also pass on its true length (`dash_max_real_m`, 9 cm: the narrow white mat's dashes are 7-9 cm, and at 7 cm the near ones were dropped and the car drove half of run 2026-12-23 17:48 blind; border scraps measured 11.6 cm and more) and two dashes may link on their true distance (`link_max_real_m`, 10 cm), both measured with the calibrated lens. Pink in shade (down to `pink_rel_v`, 65 % of the mat's brightness: the lens dims the picture's edges and corners) still counts as mat, so it is no false mat edge and the dashes of a bend running off along the picture's edge are kept. There, ink must also be darker than 75 % of the brightest mat within 25 px (`ink_local_rel`, `ink_local_px`), so a dim patch of mat is no dash. The default, `auto`, decides from the surface in front of the car during the first frames. The white mat (and its faster backing up) is told from the pink one by the pink share of the ground right in front of the car only (`vision.dark.pink_patch`: the lower third of the picture below the horizon, its middle half; under `white_max_pink`, 8 %): a pink mat lying beside the narrow white one filled 36 % of the whole view in run 2026-12-23 17:48 and made the car back up twice as long, but at most 3 % of that patch; on the pink mat the patch is at least 22 % pink.

### Glare, lens shading and painted signs

The dark-mat detector also copes with glare: lights straight ahead put a lighter, greyer stripe down the middle of glossy dashes, and that stripe (with the locally dark pixels beside it) counts as part of the dash (`glare_rel`, `glare_px`, `glare_max_saturation`; run 18:28 found no dash at all and never started).

On the white mat the detector also undoes the lens shading: the picture's sides are up to a third darker and tinted blue (`dark.lens_shade`, per column, measured on three white-mat runs), so the mat beside the right edge passed for floor and even ink, and those false borders and mat edges kept the car off full lock in a hairpin until it ran wide over the outer border (run 2026-12-23 11:18). The correction is skipped while pink is in view (`dark.white_max_pink`): the pink mat keeps its own allowance. The mat tests' simulator renders the same shading (`sim.lens_shading`).

Painted signs are no line: paint (ink, or pink clearly darker than the mat nearby, `paint_rel`) that rings in a small round patch of mat (`sign_hole_m2`, `sign_hole_max_m`, `sign_hole_round`), with every piece within `sign_reach_px` of it, is a sign and gives no dashes (run 18:29 followed the start sign's arrow into repeated three-point turns).

### Far outer border along the horizon

Pieces of the far border are no dashes either: seen from 4 cm up, the far outer border is a line 1-2 pixels high along the horizon, and its faintest stretches are lighter than ink, so it fell into dash-sized pieces with mat above and below them. A blob at most 3 rows high (`dark.piece_max_rows`) whose ends both run on as a fainter dark line (no lighter than 0.88 of the mat within 8 pixels, `piece_rel_v`, `piece_reach_px`) is such a piece; a dash ends in white mat (run 2026-12-27 `fix1`, 43-46 s: the line jumped onto the far outer border of the 60 x 160 cm mat, and the car stopped and backed up).

## 2. Body-Aware Planning & Slip Model

### Car size, borders and dash scraps

On the mats (black dashes, both white and pink) `src/planner.py` steers the whole car body (4.2 x 6.8 cm, turning about its rear axle 4.8 cm behind the camera), not just the camera. It remembers the dashes, border lines and mat edge around the car, tries several hundred short paths after the response delay (0.44 s by default), and takes the one that keeps the body away from the borders. Border points within 2.5 cm of the dashes it has seen are scraps of thick dashes, not a border, unless a border runs on from them across the lane (`planner.border_off_line_m`): on the narrow white mat such scraps "touched" the body and the car crawled at 50 % on straights (run 2026-12-23 17:48). Dashes that lie further on along the known line's own continuation (two of them, within 2 cm) still continue it after a gap of unseen dashes; before, 14 cm unseen made them "another line" for 2 s. Three dashes in a row straight on along the known line's own direction also continue it, even where the bend of its last few centimetres would carry the continuation away (just out of a corner), and the one-dash-at-a-time detector mode may take such a row past a gap too: on the white mat the start/finish mark's smudge hid the nearest dash after the right-hand corner, the straight line beyond it was taken for another one, a scrap of the mark beyond the known line's end came out as a border and the car braked to 0 % and stood on the mark (run 2026-12-27, `white_conter_clock`, 21.6 s). Sizes and steering limits are in `VehicleConfig`, weights in `PlannerConfig`. If even the best path would leave the mat, the car stops.

### Slip model: how far the car really turns

How far the car really turns at a speed is measured from the dashes (yaw rate over speed, runs 12:24-14:29, `vehicle.left_grip` / `right_grip`): at full left lock ~0.95 of the curvature below 6 cm/s and ~0.75 from 12 cm/s on, on both mats; at full right lock ~0.95 up to 14 cm/s, and it slid wide at ~20 cm/s. The model takes the left lock as 1.0 up to 5 cm/s and 0.75 from 12 cm/s, the right as 1.0 up to 10 cm/s and 0.75 from 20 cm/s, linear in between. The planner's paths (at the fastest the car may be), the moves during the response delay and the blind dead reckoning all use it, so the end-of-mat and line checks see the wider arc. With that wide turn in the simulator's car, 24-run batches went from 18-21 laps with crossings down to -15 cm to 23-24 laps, worst -6 to -8 cm, about 3 s faster.

### Crossing a line or the end of the mat

Lines and the mat's edge are not to be crossed (run 2026-12-23 12:39 crawled 3 s at full lock with its best path 1.6-1.9 cm over the lane and ended up across the inner line, and ran its front wheels over the end of the mat in a fast corner): the planner checks the body on the way the car covers before a stop sent now would hold it, i.e. the response delay, then `planner.wall_reach_m` plus `wall_coast_s` of coasting. For that check the car is taken as fast as it may still be (`planner.safe_decel`: without dashes a measured speed fades at 0.1 m/s², it does not drop to the bench's full-lock speed at once; 0.3 let a fast simulated car cross 2 cm before its stop) and as far on as it may be (`planner.max_lag_m`: blind at full lock, the bench speed for the throttle in effect minus the speed the map uses, summed up). If even the best path then comes within `planner.wall_gap_m` of the mat's edge, or takes the body more than `controller.cross_m` (1.2 cm) beyond the lane (the planner's lane: half a lane from the dashes; 0.3 cm, `cross_blind_m`, without dashes in view, when the map may lag the car: run 12:39 planned only 0.4-0.9 cm over there, while with the dashes in view 0.5 cm over was still 4 cm inside the line in a simulated hairpin), the car stops, and turns in three points if the plan steers hard (`recover_wheel`), instead of crawling on at the border-warning throttle.

That needs two frames in a row (one is lane-model noise: a single frame 0.4 cm over spent a three-point turn of a simulated hairpin 4 cm inside the lines), and a turn still to come: with the 3 turns used up it drives on, so a corner never ends in a stop for good. A body already over the lane may drive out of it, and counts as crossing only if the best path takes it at least 5 mm further over (`controller.cross_worse_m`): with 2 mm, a car whose map had taken the real line, 3 cm beside the remembered one, for another counted as 1.1 cm over, blind, and turned in three points for a path 1-3 mm worse (run 2026-12-27 16:36, pink mat, 24.8 s); the real chicane saves of that run planned 4-4.5 cm worse.

Painted border points near the car are too noisy for such a hard rule on their own (1-4 cm in the simulator; as walls they stopped 20 of 24 simulated laps for good), so they only count through the planner's lane and costs. The plan starts where the car will be when a command sent now takes effect (0.44 s on); frames already sent as a stop do not carry it on, otherwise a braked car was planned 9 cm on, past the end of the mat, and stood for good (run 2026-12-23 10:53).

### Lost dashes, re-lock and blind driving

Dashes seen again after a blind stretch must lie on the remembered line (within 2 cm, `planner.match_m`), or be a chain shifted as a whole by up to 6 cm (`planner.rematch_m`: spinning at full lock the pose fell behind by 2-5 cm within two frames, the line was ignored as another one for 2 s and the car turned on past the end of a 90° corner, run 20:28).

Without visible dashes the car follows the remembered line, continued along its last bend (taken from the smoothed line: the remembered dashes lie ~6 cm apart, so on their raw centres the bend's middle fell on the last dash and the line went on along the map's x-axis whichever way the car faced; after a 30 cm gap in a simulated clockwise lap of the 60 x 160 cm mat it ran 18-24 cm off the real dashes, which were then refused as another line, and the car burnt its three-point turns blind; smoothed, 1-2 cm off), and keeps half a lane from any border line it still sees, for up to 15 cm of driving (at most 8 s); then it stops.

Blind and turning hard (`planner.blind_turn_curvature`) the car is taken to roll at most the bench's full-lock speed for the throttle sent (`planner.lock_speeds`: 2.2 cm/s at 50 %, 4.5 at 64 %, 16.5 at 82 %): a faster guess turned it too far on the map, so the line seemed to bend away, and used up the 15 cm too early (a needless three-point turn).

## 3. Speed Control & Braking

### Throttle levels and the corner exit

At most 78 % (`0x95`) on straights and, on the mat, 73 % (`0x94`) into corners (63 %, `0x92`, on asphalt); braking for a corner or a car faster than 20 cm/s goes down to 68 % (`0x93`, `mat_entry_speed`: at 73 % the car reached a 90° corner at ~30 cm/s and had to back up). Out of a corner the car keeps 68 % (`0x93`) until the dashes are known 22 cm ahead, straight there and lined up with the car; then it ramps up at 45 %/s. (84 % reached a simulated hairpin too fast to get round it.)

### Optional graded corner exit (`controller.exit_grade_hi`)

An option, off by default, lets a gentle bend ahead raise that cap part of the way (`controller.exit_grade_hi`, 0 = off: with 0.8, a bend ahead between `exit_bend` and 0.8 lets the cap rise in proportion towards the top speed). It was 2-3 % faster in the measured-car simulator, but live on the 60 x 160 cm mat (2026-12-28) it ramped to 74-77 % still at full left lock counter-clockwise, ran over the outer border and needed 3 three-point turns, so it stays off.

### Scrub push at full lock and border caution

With the wheels well towards full lock and the car really rolling slower than 8 cm/s (measured from the dashes), the throttle rises steadily to 82 % (`0x96`; at full lock the bench measured 4.5 cm/s at 64 %, 16.5 at 82 %, 22 at 86 % and 31 at 100 %, without losing grip); near the end of the mat (planned body closer than 8 cm) that push shrinks, and closer than 3 cm there is none, because tyres that break loose surge to ~20 cm/s within the 0.44 s delay. The push drops again if the car speeds up.

When the planned path touches a border line for 0.1 s, the throttle drops to 50 % (`0x8F`) and the push drains away. That strict cap is for a mat edge close by: at full lock beside a painted border the floor rises from 50 % with the planned body 2 cm from the end of the mat to 68 % (`0x93`, `lock_caution_speed`; 73 % crossed a line in a fast simulated lap) at 5 cm (`caution_edge_min_m` / `caution_edge_m`; run 17:51 spent 56 % of its lap at <= 64 %, 2-4 cm/s). A car that crawls there (under 5 cm/s, as in a U-turn tighter than the lane) may still push: up to 82 % (`0x96`, `lock_push_speed`) and quickly (`lock_push_rise`) with the mat edge 8 cm or more away, more slowly closer to it. Without dashes in view there is no push (the real speed is not measured then).

### Stops for a fast car near the mat edge

Near full lock, a car measured faster than 11 cm/s with the planned body closer than 5 cm to the end of the mat gets a stop (`controller.brake_edge_m`): the white mat scrubs far less than the pink one, 68 % at full lock rolled at 23-31 cm/s there, and after a 75 % push the tyres let go and 50 % still rolled 15-22 cm/s over the left edge of the mat (run 20:58). The same stop comes when such a fast car's best path, taken as wide as the car really turns at that speed, leaves the lane by more than 5 mm (`brake_over_m`; run 2026-12-23 14:29: on the new pink mat 68 % at full lock rolled ~20 cm/s, and the car slid over the outer line into the floor and later off the mat). Blind, it counts as fast while it may still be (`planner.safe_decel`).

### Other limits and options

On the mat the lane confidence of one frame no longer caps the speed (`controller.mat_min_confidence`, 0 = off): the map still follows the line when a frame chains only 2 dashes, which held 54 % on a straight for 2 s.

A stop at the end of the mat overrides everything. Above 20 cm/s the throttle eases off by itself. `--max-throttle` can only lower all that.

Two lookahead options exist, off by default (`ControllerConfig.lookahead_brake`, `straight_boost`): with the far dashes (45 cm, `planner.look_ahead_m`) bending, a car rolling faster than 15-20 cm/s eases off before the steering asks; with the line straight and lined up near and far for 0.25 s, the top speed rises to 82 % (`0x96`, never above `--max-throttle`). In the measured-car simulator neither gained lap time on the mats' short straights, the first left the body 2-5 mm closer to the lines in some laps and the second ended one test lap 1 cm over a line, so they wait for a live test.

### Lower video delay and the white-mat configs

OpenCV's default RTSP decoder uses one thread per core and held back 9 frames (0.35 s) of the 25 FPS stream on a 10-core Mac. With one thread (`car.decoder_threads` 1, or `--decoder-threads 1`) a stopwatch held in front of the camera showed 0.18 s of delay instead of 0.54 s, so the planner can plan for 0.20 s (`planner.response_delay_s`) instead of 0.44 s. The two belong together: one thread planned with 0.44 s made simulated cars turn late. The defaults are still 0 threads and 0.44 s; the configs change both.

| `--config` | For | On top of 1 thread and 0.20 s |
| :--- | :--- | :--- |
| `exp_cw.json` | 60 x 160 cm white mat, clockwise | 73 % out of corners (`controller.transition_speed`), 3 s dash memory |
| `exp_exit73.json` | the same mat, counter-clockwise | 73 % out of corners |
| `exp_delay.json`, `exp_fast.json` | earlier tests, not for racing | nothing; 73 % out of and into corners |

**Dash memory (`planner.keep_dashes_s`, 0 = off).** On the way into the tight clockwise corner the farthest dash went undetected for a frame, the map dropped it, and its ink counted as a border across the lane, so the wheel eased off and the car swung wide (run B3-cw, 53.4 s). With 3 s the planner remembers such dashes, for that border check only. In 108 simulated clockwise cars, border crossings fell from 19 to 8. In the overhead videos the body stayed at least 3.2 cm inside the outer line out of that corner (run B6-cw), against 1.2-2.5 cm in the two runs without it (B3-cw, B5-cw). It is for this mat clockwise only: counter-clockwise a simulated car went 8.6-11 cm over the line with it, and it cost clearance on the pink mat.

## 4. Three-Point Turn Recovery

### When it starts, and its phases (`controller.recover_hold_s`)

A corner tighter than the car can steer (the pink mat's top-left hairpin has a 6.5 cm radius; the car needs 15-17 cm) used to end in a stop at the mat's edge or at the end of a blind turn. Now, if the wheels are within 25 % of a lock when that stop comes (`controller.recover_wheel`: wheel at most 25 % or at least 75 %, with 0.01 to spare, as the smoothed wheel settles at 74.9996 for the planner's 75 % step; the planner's right-side steps are 79.9 % and 89.9 %, because the right lock is tighter than the left), the car first stands 0.2 s with the wheels kept where they are in effect (`controller.recover_hold_s`: swinging them at once while the stopped car still rolled carried it over the line in a simulated counter-clockwise lap of the 60 x 160 cm mat), then 0.2 s more while the wheels swing to the other lock (or straight, when backing at the other lock would swing the nose over the end of the mat it is already close to: run 20:58 gave up there and stood for good at 100 %; with no room either way it stops at once, the wheels left at the lock), backs up for about 2.4 s (5.5 cm at the measured 2.3 cm/s, at most 2.5 s, less if a mat edge it saw earlier is behind it; `reverse_border_gap_m` can make it keep off border lines too, unless that leaves no way back at all, but it is off: on noisy border points it cut the back-ups in a simulated hairpin short and finished 12 of 16 laps instead of 15), stands 0.2 s while the wheels swing back, and drives on at the turning lock until the dashes are back: 0.2 s of dashes matched to the remembered line, or of a dash in view within 2 cm of that line (`planner.match_m`) even if it misses the remembered dashes (backing up blind leaves the map a few cm off along the line; in run 2026-12-27 17:16, white mat, a lone centre-line dash 1-2 cm from the line kept the car 3.2 s at full lock, past the line, until the map gave the line up and took the far side of the track).

### Backing up on the white mat

The white mat backs faster, 3.4-5.8 cm/s (`controller.white_reverse_mps`, 4.5 cm/s, used while the detector reports the white mat, `LaneEstimate.white_mat`): timed for the pink mat the car backed 9 cm instead of 5.5, its rear to the mat edge, and every later turn was planned from a pose 3.5 cm off (run 2026-12-23 11:50). A frame with little mat in view ends the forward phase, or a blind drive, only after 0.2 s of such frames (`controller.share_hold_s`): starting off with its rear at the edge the car lurched, the camera looked up at the room for 3 frames, and that alone started a fourth back-up that went over the left edge of the mat.

### Limits, reverse throttle and bench checks

At most 3 per corner (`controller.recover_tries`), then it stops for good; a stop going straight on stays a stop. Backwards uses throttle bytes below `0x80`, from `car.reverse_min_moving` (`0x7A`) to `car.reverse_max` (`0x68`, never lower); it backs up at 66.7 % (`0x6E`), and `--max-throttle` limits both ways.

`python scripts/bench_test.py --section 7` checks, on the mat at full left lock, how fast `0x92`-`0x9A` really drive (1.5 s each). Measured with `python scripts/bench_test.py --section 6` on the pink mat at full lock: `0x76` did not move the car, `0x72`..`0x6C` rolled it back 1.7-2.3 cm per second (it plateaus like forward full-lock turns).

### Which way it turns

The turn goes towards the side the line lies on 15 cm along it from the car (`controller.recover_look_m`), if that is at least 2 cm to one side (`recover_side_m`); otherwise towards the wheel's side (or, walled in before the wheels reached a lock, where the plan steers). In run 2026-12-23 17:40 the car ran wide in a right-hand corner, the far dashes of another piece of line swung the wheel left for three frames just as the turn started, and it backed up for a left turn three times in a row, into the corner; the line 15 cm on lay 5-12 cm to the right all the while.

A line that far to one side (seen, or remembered while blind) also makes a stop worth a turn whatever the wheel: in run 2026-12-23 19:08 the car overshot a white-mat hairpin, looked out over the mat's edge with no dashes in view, gave up blind after 2 s with the wheel at 60 % (below the 75 % lock rule) and stood there for good, while the remembered line lay 9-10 cm to the right.

### Switching it off

Switch the turns off with `{"controller": {"reverse_recovery": false}}` in `--config`.

## 5. Steering Calibration

### Left steering limit

At `0x40` the car turned left only with ~21 cm radius, too wide for the U-turns of the lab mat. Step 5 of `scripts/bench_test.py` (motor off) showed that `0x30` turns further and `0x28`/`0x20` no further, so `car.steering_min` is now `0x30` (with `car.steer_trim` -5, straight ahead stays `0x78`). Measured from an overhead video on 2026-12-22, full left is now a 15-17 cm radius (`vehicle.left_lock_curvature` 5.9 1/m); the bottom-left U-turn of the mat needs about that, so the car rounds it with only ~1 cm to spare.

### Steering trim

If the car pulls to one side, change `car.steer_trim` in `src/config.py` (wheel %, negative = left). Only the UDP packet is corrected, so the overlay and `commands.csv` show 50 % for straight ahead, and full lock stays available.

## 6. Test Clearance Floors

The mat tests' simulated car (`tests/synthetic.py`, `MeasuredCar`) turns that much less too. So the fast mat-test laps run wider through the tightest corners than they did with a car that turned exactly as steered. Their clearance floors (`REAL_MAT_CLEAR`, `TIGHT_CORNERS_CLEAR` in `tests/test_vision_dark.py`) sit a few mm below what that car measures, down to -4.7 cm for a lap at 1.4 times the real pace, backwards, and -1.2 cm counter-clockwise on the 60 x 160 cm mat (one three-point turn); live, that build ran the mat counter-clockwise with no three-point turn and no border touch (2026-12-28). Elsewhere the floor stays at 5 mm inside the lines.

Floors in `tests/test_vision_dark.py`, and what the simulated car measures with the default settings (2026-12-29):

| Test | Lap | Floor | Measured |
| :--- | :--- | ---: | ---: |
| Lab mat (`REAL_MAT_CLEAR`) | 1.0x pace, backwards | 0 | +0.9 mm |
| Lab mat (`REAL_MAT_CLEAR`) | 1.4x pace, forwards | -5 mm | +2.7 mm |
| Lab mat (`REAL_MAT_CLEAR`) | 1.4x pace, backwards | -4.7 cm | -4.4 cm, slides over the outer line in a U-turn |
| Lab mat | other paces and directions | +5 mm | |
| Tight corners (`TIGHT_CORNERS_CLEAR`) | `corners`, forwards | -5 mm | +2.2 mm, weak 4.8 lock |
| Tight corners (`TIGHT_CORNERS_CLEAR`) | `square`, backwards | 0 | +4.6 mm, weak 4.8 lock |
| Tight corners (`TIGHT_CORNERS_CLEAR`) | `square`, forwards | 0 | +2.4 mm |
| 60 x 160 cm white mat | clockwise | -7 mm | +3.6 mm |
| 60 x 160 cm white mat | counter-clockwise | -1.2 cm | -6.4 mm, one three-point turn |

History: with the far-border filter, the smoothed re-lock and the wheel hold (`controller.recover_hold_s`) in place, three floors were set to the measured values with a few mm to spare (commit `c2e38d1`, 2026-12-28): lab mat 1.4x forwards 0 -> -5 mm, lab mat 1.4x backwards -4 cm -> -4.7 cm, 60 x 160 cm mat counter-clockwise +5 mm -> -1.2 cm. Live, that build ran the 60 x 160 cm mat counter-clockwise with no three-point turn and no border touch.
