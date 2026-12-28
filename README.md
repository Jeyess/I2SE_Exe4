# The Amazing Race: Autonomous Mini RC Car

An end-to-end, real-time autonomous driving system that steers a mini FPV (First-Person View) RC car around a racetrack—with **zero human intervention**.

<!-- TODO: add docs/assets/demo_overlay.gif (yellow lane-center line and Wheel/Speed overlay) and show it here -->

---

## The Challenge

Given only a live FPV video feed from a mini RC car, our computer must:
1. Detect the center of the lane in real time.
2. Compute steering (`Wheel`) and throttle (`Speed`) commands autonomously.
3. Complete as many full laps as possible in **1 minute** without leaving the track (minimum passing goal: **1 full lap in under 1 minute**).

Because the race track layout can change, the system relies on real-time computer vision rather than hardcoded routes.

---

## Project Scope

### In Scope
- **Real-Time Vision & Overlay:** Detect the lane center line (highlighted in yellow) and render live `Wheel` (0%–100%, where 50% is straight) and `Speed` (0%–100%) indicators on the FPV feed.
- **FPV Simulation:** A simulator closely matching the physical mini RC car's camera angle and controls, used to develop and test the control loop before touching hardware.
- **Autonomous Control Loop:** Closed-loop computer control sending real-time `Wheel` and `Speed` commands to the RC car with no human in the loop.
- **Data Logging & Benchmarking:** Automated recording of every race run, saving:
  - Original FPV video
  - Processed overlay video
  - Frame-rate-matched CSV log (`time, frame, wheel, speed`)

### Out of Scope
- Reverse driving as a way of racing: the car only backs up briefly, on its own, in a three-point turn on the mat (see "Three-point turns" below).
- Manual override or human-assisted steering during races.
- Hardware modifications to the mini RC car.

---

## How It Works (The Pipeline)

```text
FPV Video Feed ──▶ Lane Center Detection ──▶ Control Loop (Wheel & Speed) ──▶ RC Car / Simulator
                                                      │
                                                      ▼
                                        Overlay Video + CSV Logger
```

1. **Capture:** Reads frames from either the FPV simulator or the physical RC car camera.
2. **See:** Isolates the road surface and computes the center line ahead of the car.
3. **Decide:** Converts the offset between the car's heading and the center line into `Wheel` and `Speed` percentages.
4. **Act & Record:** Sends commands to the car (or simulator) and saves the original video, overlay video, and CSV log.

---

## Repository Structure

```text
├── assets/        # logo.png (web launcher header and favicon)
├── docs/          # SRS, simulation review, testing strategy, training & benchmarks, results
├── src/           # Vision (asphalt + mat detectors), path planner, control loop, car protocol, overlay, recorder,
│                  #   main.py (command line) and launcher.py (web launcher)
├── sim/           # FPV simulator and its tracks
├── scripts/       # bench_test.py (interactive car bench test), probe_rtsp.py (read-only camera probe)
├── starter/       # Read-only course starter reference (WiFi FPV car control & sample videos)
├── tests/         # pytest suite: 245 tests (202 for the car, 43 in test_launcher.py); test images and two mats seen from above (lab_mat, white_mat_60x160) in tests/data/
├── recordings/    # Created by --record (original video, overlay video, CSV log); not tracked by git
├── launch_mac.command    # one-click web launcher, macOS
├── launch_windows.bat    # one-click web launcher, Windows
├── launch_linux.sh       # one-click web launcher, Linux
├── requirements.txt
└── README.md

```

---

## Quick Start (3 Steps)

Designed so any student can run it in under 2 minutes:

You need Python 3.9 or newer.

```bash
# 1. Get the code: clone it, or download the ZIP from GitHub and unzip it
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Install dependencies into .venv (the one-click launchers use it automatically)
python3 -m venv .venv               # On Windows: py -m venv .venv
source .venv/bin/activate           # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Watch the car race itself in the FPV simulator
python src/main.py --mode sim --track primary --duration 60 --record
```

Or, after step 2, start the [Web Launcher](#web-launcher-no-terminal-needed) and click instead of typing.

---

## Web Launcher (no terminal needed)

A local page that builds and runs the same `src/main.py` commands. It adds no dependencies of its own, but it reads the car's settings from `src/config.py`, which needs numpy. So do step 2 of the Quick Start first: without it the launcher stops with `No module named 'numpy'`.

| System | Start it |
| :--- | :--- |
| macOS | double-click `launch_mac.command` (the first time: right-click, then **Open**) |
| Windows | double-click `launch_windows.bat` |
| Linux | `./launch_linux.sh`, or `sh launch_linux.sh` if the file lost its executable bit (e.g. from a ZIP) |
| Any | `python src/launcher.py` (`--port 9000` = first port to try, `--no-browser`) |

Each script uses `.venv`'s Python if it exists. Otherwise the macOS and Linux scripts use `python3`, then `python`; the Windows script uses `python`, then `python3`. The page opens at `http://127.0.0.1:8765`, or at the next free port of the 20 after it, or any free port. It only listens on this computer and every request needs the page's own token. It uses system fonts, inline icons and the logo from `assets/logo.png` (served by the launcher itself, also as the favicon) only, so it works on the car's Wi-Fi without internet.

- **Modes:** Live Race, Simulator (track `primary` / `unseen`, manual keyboard driving) and Video Replay (pick a video from `starter/video/` or `recordings/`, or type a path). Each tab has its own start button: **Start Live Race** (or **Start Dry Run**), **Run Simulator**, **Play Video**.
- **Live defaults:** Speed *Race — 77% (Recommended, `0x95`)*; the other presets are *Safe / Slow — 68% (`0x93`)*, *Fast — 82% (`0x96`)*, or a custom byte from `0x84` to `0x9A`. Black line color, 60 s, recording on, Dry run off. The Simulator also defaults to 60 s; Video Replay plays the whole video unless a duration is set.
- **Checks:** invalid values (a bad throttle byte, a duration not above 0 or over 3600 s, a missing video file, a bad run name) are shown above the buttons, and the run cannot start. **Show CLI command** opens the exact `src/main.py` command that will run. A live race that is not a dry run asks for confirmation first.
- **Runs:** one at a time. The status pill shows Idle / Running (with the elapsed and planned time) / Stopping, and the console streams the output live; while idle it shows three quick-start steps for the chosen tab.
- **EMERGENCY STOP** (or `Esc` on the page) interrupts the run like Ctrl+C, so `main.py` stops the car and saves its recordings. If the run is still going after 3 s, it is terminated. On Windows the run gets `CTRL_BREAK_EVENT` and is started through a one-line bootstrap that turns it into Ctrl+C. Closing the launcher (Ctrl+C in its window) stops a running race first.
- **Tests:** `tests/test_launcher.py` checks the commands it builds against `src/main.py`'s own argument parser, the input checks, and the HTTP API. It uses a stand-in script, never `main.py` or the car.
- **Recordings panel:** lists the 30 most recent runs, tagged Live / Dry run / Sim / Video and with the throttle byte where the folder name says so; **Open Folder** shows one in Finder / Explorer / the file manager.

---

## Usage

| What | Command |
| :--- | :--- |
| Simulator race (autonomous, window + minimap) | `python src/main.py --mode sim --track primary --duration 60 --record` |
| Unseen track (generalization) | `python src/main.py --mode sim --track unseen --duration 60 --record` |
| Simulator, manual keyboard driving (WASD / arrows) | `python src/main.py --mode sim --manual` |
| Headless sim benchmark (no window, fast) | `python src/main.py --mode sim --track unseen --headless` |
| Real FPV video overlay (Hardware Gate 2) | `python src/main.py --mode video --input starter/video/20260629103348.mp4 --record --show-overlay` |
| Live physical RC car (car WiFi: RTSP video + UDP drive) | `python src/main.py --mode live --record` |
| Live, dry run: video, vision, overlay and recording, but no commands sent | `python src/main.py --mode live --dry-run --record` |
| Live, gentle first laps (throttle byte capped; below `0x8C` the car may stall in corners) | `python src/main.py --mode live --max-throttle 0x8E --record` |
| Live mode with a local webcam instead of the car feed | `python src/main.py --mode live --camera 0` |
| Web launcher (browser page, no typing) | `python src/launcher.py` |
| Live, recording folder labelled (e.g. by mat) | `python src/main.py --mode live --max-throttle 0x95 --record --tag pink-v2` |
| Test suite (245 tests) | `pytest -v` |

**Kill switch:** `ESC`, `q` or `SPACE` sets `Speed = 0`, `Wheel = 50`, disconnects and flushes the recordings. In live mode the car is also stopped if the main loop sends no new command for 0.4 s (`car.command_timeout_s`), and the run ends if the video stream delivers no frame for 5 s.

**Car size and borders (live):** on the mats (black dashes, both white and pink) `src/planner.py` steers the whole car body (4.2 x 6.8 cm, turning about its rear axle 4.8 cm behind the camera), not just the camera. It remembers the dashes, border lines and mat edge around the car, tries several hundred short paths after the 0.44 s response delay, and takes the one that keeps the body away from the borders. Border points within 2.5 cm of the dashes it has seen are scraps of thick dashes, not a border, unless a border runs on from them across the lane (`planner.border_off_line_m`): on the narrow white mat such scraps "touched" the body and the car crawled at 50 % on straights (run 2026-12-23 17:48). Dashes that lie further on along the known line's own continuation (two of them, within 2 cm) still continue it after a gap of unseen dashes; before, 14 cm unseen made them "another line" for 2 s. Three dashes in a row straight on along the known line's own direction also continue it, even where the bend of its last few centimetres would carry the continuation away (just out of a corner), and the one-dash-at-a-time detector mode may take such a row past a gap too: on the white mat the start/finish mark's smudge hid the nearest dash after the right-hand corner, the straight line beyond it was taken for another one, a scrap of the mark beyond the known line's end came out as a border and the car braked to 0 % and stood on the mark (run 2026-12-27, `white_conter_clock`, 21.6 s). Sizes and steering limits are in `VehicleConfig`, weights in `PlannerConfig`. If even the best path would leave the mat, the car stops.

**Speed and lost dashes (live):** at most 78 % (`0x95`) on straights and, on the mat, 73 % (`0x94`) into corners (63 %, `0x92`, on asphalt); braking for a corner or a car faster than 20 cm/s goes down to 68 % (`0x93`, `mat_entry_speed`: at 73 % the car reached a 90° corner at ~30 cm/s and had to back up). Out of a corner the car keeps 68 % (`0x93`) until the dashes are known 22 cm ahead, straight there and lined up with the car; then it ramps up at 45 %/s. (84 % reached a simulated hairpin too fast to get round it.) An option, off by default, lets a gentle bend ahead raise that cap part of the way (`controller.exit_grade_hi`, 0 = off: with 0.8, a bend ahead between `exit_bend` and 0.8 lets the cap rise in proportion towards the top speed). It was 2-3 % faster in the measured-car simulator, but live on the 60 x 160 cm mat (2026-12-28) it ramped to 74-77 % still at full left lock counter-clockwise, ran over the outer border and needed 3 three-point turns, so it stays off. With the wheels well towards full lock and the car really rolling slower than 8 cm/s (measured from the dashes), the throttle rises steadily to 82 % (`0x96`; at full lock the bench measured 4.5 cm/s at 64 %, 16.5 at 82 %, 22 at 86 % and 31 at 100 %, without losing grip); near the end of the mat (planned body closer than 8 cm) that push shrinks, and closer than 3 cm there is none, because tyres that break loose surge to ~20 cm/s within the 0.44 s delay. The push drops again if the car speeds up. When the planned path touches a border line for 0.1 s, the throttle drops to 50 % (`0x8F`) and the push drains away. That strict cap is for a mat edge close by: at full lock beside a painted border the floor rises from 50 % with the planned body 2 cm from the end of the mat to 68 % (`0x93`, `lock_caution_speed`; 73 % crossed a line in a fast simulated lap) at 5 cm (`caution_edge_min_m` / `caution_edge_m`; run 17:51 spent 56 % of its lap at <= 64 %, 2-4 cm/s). A car that crawls there (under 5 cm/s, as in a U-turn tighter than the lane) may still push: up to 82 % (`0x96`, `lock_push_speed`) and quickly (`lock_push_rise`) with the mat edge 8 cm or more away, more slowly closer to it. Without dashes in view there is no push (the real speed is not measured then). Near full lock, a car measured faster than 11 cm/s with the planned body closer than 5 cm to the end of the mat gets a stop (`controller.brake_edge_m`): the white mat scrubs far less than the pink one, 68 % at full lock rolled at 23-31 cm/s there, and after a 75 % push the tyres let go and 50 % still rolled 15-22 cm/s over the left edge of the mat (run 20:58). The same stop comes when such a fast car's best path, taken as wide as the car really turns at that speed, leaves the lane by more than 5 mm (`brake_over_m`; run 2026-12-23 14:29: on the new pink mat 68 % at full lock rolled ~20 cm/s, and the car slid over the outer line into the floor and later off the mat). Blind, it counts as fast while it may still be (`planner.safe_decel`). How far the car really turns at a speed is measured from the dashes (yaw rate over speed, runs 12:24-14:29, `vehicle.left_grip` / `right_grip`): at full left lock ~0.95 of the curvature below 6 cm/s and ~0.75 from 12 cm/s on, on both mats; at full right lock ~0.95 up to 14 cm/s, and it slid wide at ~20 cm/s. The model takes the left lock as 1.0 up to 5 cm/s and 0.75 from 12 cm/s, the right as 1.0 up to 10 cm/s and 0.75 from 20 cm/s, linear in between. The planner's paths (at the fastest the car may be), the moves during the response delay and the blind dead reckoning all use it, so the end-of-mat and line checks see the wider arc. With that wide turn in the simulator's car, 24-run batches went from 18-21 laps with crossings down to -15 cm to 23-24 laps, worst -6 to -8 cm, about 3 s faster. The mat tests' simulated car (`tests/synthetic.py`, `MeasuredCar`) turns that much less too. So the fast mat-test laps run wider through the tightest corners than they did with a car that turned exactly as steered. Their clearance floors (`REAL_MAT_CLEAR`, `TIGHT_CORNERS_CLEAR` in `tests/test_vision_dark.py`) sit a few mm below what that car measures, down to -4.7 cm for a lap at 1.4 times the real pace, backwards, and -1.2 cm counter-clockwise on the 60 x 160 cm mat (one three-point turn); live, that build ran the mat counter-clockwise with no three-point turn and no border touch (2026-12-28). Elsewhere the floor stays at 5 mm inside the lines. Lines and the mat's edge are not to be crossed (run 2026-12-23 12:39 crawled 3 s at full lock with its best path 1.6-1.9 cm over the lane and ended up across the inner line, and ran its front wheels over the end of the mat in a fast corner): the planner checks the body on the way the car covers before a stop sent now would hold it, i.e. the response delay, then `planner.wall_reach_m` plus `wall_coast_s` of coasting. For that check the car is taken as fast as it may still be (`planner.safe_decel`: without dashes a measured speed fades at 0.1 m/s², it does not drop to the bench's full-lock speed at once; 0.3 let a fast simulated car cross 2 cm before its stop) and as far on as it may be (`planner.max_lag_m`: blind at full lock, the bench speed for the throttle in effect minus the speed the map uses, summed up). If even the best path then comes within `planner.wall_gap_m` of the mat's edge, or takes the body more than `controller.cross_m` (1.2 cm) beyond the lane (the planner's lane: half a lane from the dashes; 0.3 cm, `cross_blind_m`, without dashes in view, when the map may lag the car: run 12:39 planned only 0.4-0.9 cm over there, while with the dashes in view 0.5 cm over was still 4 cm inside the line in a simulated hairpin), the car stops, and turns in three points if the plan steers hard (`recover_wheel`), instead of crawling on at the border-warning throttle. That needs two frames in a row (one is lane-model noise: a single frame 0.4 cm over spent a three-point turn of a simulated hairpin 4 cm inside the lines), and a turn still to come: with the 3 turns used up it drives on, so a corner never ends in a stop for good. A body already over the lane may drive out of it, and counts as crossing only if the best path takes it at least 5 mm further over (`controller.cross_worse_m`): with 2 mm, a car whose map had taken the real line, 3 cm beside the remembered one, for another counted as 1.1 cm over, blind, and turned in three points for a path 1-3 mm worse (run 2026-12-27 16:36, pink mat, 24.8 s); the real chicane saves of that run planned 4-4.5 cm worse. Painted border points near the car are too noisy for such a hard rule on their own (1-4 cm in the simulator; as walls they stopped 20 of 24 simulated laps for good), so they only count through the planner's lane and costs. The plan starts where the car will be when a command sent now takes effect (0.44 s on); frames already sent as a stop do not carry it on, otherwise a braked car was planned 9 cm on, past the end of the mat, and stood for good (run 2026-12-23 10:53). On the mat the lane confidence of one frame no longer caps the speed (`controller.mat_min_confidence`, 0 = off): the map still follows the line when a frame chains only 2 dashes, which held 54 % on a straight for 2 s. The dark-mat detector also copes with glare: lights straight ahead put a lighter, greyer stripe down the middle of glossy dashes, and that stripe (with the locally dark pixels beside it) counts as part of the dash (`glare_rel`, `glare_px`, `glare_max_saturation`; run 18:28 found no dash at all and never started). On the white mat the detector also undoes the lens shading: the picture's sides are up to a third darker and tinted blue (`dark.lens_shade`, per column, measured on three white-mat runs), so the mat beside the right edge passed for floor and even ink, and those false borders and mat edges kept the car off full lock in a hairpin until it ran wide over the outer border (run 2026-12-23 11:18). The correction is skipped while pink is in view (`dark.white_max_pink`): the pink mat keeps its own allowance. The mat tests' simulator renders the same shading (`sim.lens_shading`). Painted signs are no line: paint (ink, or pink clearly darker than the mat nearby, `paint_rel`) that rings in a small round patch of mat (`sign_hole_m2`, `sign_hole_max_m`, `sign_hole_round`), with every piece within `sign_reach_px` of it, is a sign and gives no dashes (run 18:29 followed the start sign's arrow into repeated three-point turns). Pieces of the far border are no dashes either: seen from 4 cm up, the far outer border is a line 1-2 pixels high along the horizon, and its faintest stretches are lighter than ink, so it fell into dash-sized pieces with mat above and below them. A blob at most 3 rows high (`dark.piece_max_rows`) whose ends both run on as a fainter dark line (no lighter than 0.88 of the mat within 8 pixels, `piece_rel_v`, `piece_reach_px`) is such a piece; a dash ends in white mat (run 2026-12-27 `fix1`, 43-46 s: the line jumped onto the far outer border of the 60 x 160 cm mat, and the car stopped and backed up). A stop at the end of the mat overrides everything. Above 20 cm/s the throttle eases off by itself. `--max-throttle` can only lower all that. Two lookahead options exist, off by default (`ControllerConfig.lookahead_brake`, `straight_boost`): with the far dashes (45 cm, `planner.look_ahead_m`) bending, a car rolling faster than 15-20 cm/s eases off before the steering asks; with the line straight and lined up near and far for 0.25 s, the top speed rises to 82 % (`0x96`, never above `--max-throttle`). In the measured-car simulator neither gained lap time on the mats' short straights, the first left the body 2-5 mm closer to the lines in some laps and the second ended one test lap 1 cm over a line, so they wait for a live test. Dashes seen again after a blind stretch must lie on the remembered line (within 2 cm, `planner.match_m`), or be a chain shifted as a whole by up to 6 cm (`planner.rematch_m`: spinning at full lock the pose fell behind by 2-5 cm within two frames, the line was ignored as another one for 2 s and the car turned on past the end of a 90° corner, run 20:28). Without visible dashes the car follows the remembered line, continued along its last bend (taken from the smoothed line: the remembered dashes lie ~6 cm apart, so on their raw centres the bend's middle fell on the last dash and the line went on along the map's x-axis whichever way the car faced; after a 30 cm gap in a simulated clockwise lap of the 60 x 160 cm mat it ran 18-24 cm off the real dashes, which were then refused as another line, and the car burnt its three-point turns blind; smoothed, 1-2 cm off), and keeps half a lane from any border line it still sees, for up to 15 cm of driving (at most 8 s); then it stops. Blind and turning hard (`planner.blind_turn_curvature`) the car is taken to roll at most the bench's full-lock speed for the throttle sent (`planner.lock_speeds`: 2.2 cm/s at 50 %, 4.5 at 64 %, 16.5 at 82 %): a faster guess turned it too far on the map, so the line seemed to bend away, and used up the 15 cm too early (a needless three-point turn).

**Three-point turns (live, mat):** a corner tighter than the car can steer (the pink mat's top-left hairpin has a 6.5 cm radius; the car needs 15-17 cm) used to end in a stop at the mat's edge or at the end of a blind turn. Now, if the wheels are within 25 % of a lock when that stop comes (`controller.recover_wheel`: wheel at most 25 % or at least 75 %, with 0.01 to spare, as the smoothed wheel settles at 74.9996 for the planner's 75 % step; the planner's right-side steps are 79.9 % and 89.9 %, because the right lock is tighter than the left), the car first stands 0.2 s with the wheels kept where they are in effect (`controller.recover_hold_s`: swinging them at once while the stopped car still rolled carried it over the line in a simulated counter-clockwise lap of the 60 x 160 cm mat), then 0.2 s more while the wheels swing to the other lock (or straight, when backing at the other lock would swing the nose over the end of the mat it is already close to: run 20:58 gave up there and stood for good at 100 %; with no room either way it stops at once, the wheels left at the lock), backs up for about 2.4 s (5.5 cm at the measured 2.3 cm/s, at most 2.5 s, less if a mat edge it saw earlier is behind it; `reverse_border_gap_m` can make it keep off border lines too, unless that leaves no way back at all, but it is off: on noisy border points it cut the back-ups in a simulated hairpin short and finished 12 of 16 laps instead of 15), stands 0.2 s while the wheels swing back, and drives on at the turning lock until the dashes are back: 0.2 s of dashes matched to the remembered line, or of a dash in view within 2 cm of that line (`planner.match_m`) even if it misses the remembered dashes (backing up blind leaves the map a few cm off along the line; in run 2026-12-27 17:16, white mat, a lone centre-line dash 1-2 cm from the line kept the car 3.2 s at full lock, past the line, until the map gave the line up and took the far side of the track). The white mat backs faster, 3.4-5.8 cm/s (`controller.white_reverse_mps`, 4.5 cm/s, used while the detector reports the white mat, `LaneEstimate.white_mat`): timed for the pink mat the car backed 9 cm instead of 5.5, its rear to the mat edge, and every later turn was planned from a pose 3.5 cm off (run 2026-12-23 11:50). A frame with little mat in view ends the forward phase, or a blind drive, only after 0.2 s of such frames (`controller.share_hold_s`): starting off with its rear at the edge the car lurched, the camera looked up at the room for 3 frames, and that alone started a fourth back-up that went over the left edge of the mat. At most 3 per corner (`controller.recover_tries`), then it stops for good; a stop going straight on stays a stop. Backwards uses throttle bytes below `0x80`, from `car.reverse_min_moving` (`0x7A`) to `car.reverse_max` (`0x68`, never lower); it backs up at 66.7 % (`0x6E`), and `--max-throttle` limits both ways. `python scripts/bench_test.py --section 7` checks, on the mat at full left lock, how fast `0x92`-`0x9A` really drive (1.5 s each). Measured with `python scripts/bench_test.py --section 6` on the pink mat at full lock: `0x76` did not move the car, `0x72`..`0x6C` rolled it back 1.7-2.3 cm per second (it plateaus like forward full-lock turns). The turn goes towards the side the line lies on 15 cm along it from the car (`controller.recover_look_m`), if that is at least 2 cm to one side (`recover_side_m`); otherwise towards the wheel's side (or, walled in before the wheels reached a lock, where the plan steers). In run 2026-12-23 17:40 the car ran wide in a right-hand corner, the far dashes of another piece of line swung the wheel left for three frames just as the turn started, and it backed up for a left turn three times in a row, into the corner; the line 15 cm on lay 5-12 cm to the right all the while. A line that far to one side (seen, or remembered while blind) also makes a stop worth a turn whatever the wheel: in run 2026-12-23 19:08 the car overshot a white-mat hairpin, looked out over the mat's edge with no dashes in view, gave up blind after 2 s with the wheel at 60 % (below the 75 % lock rule) and stood there for good, while the remembered line lay 9-10 cm to the right. Switch the turns off with `{"controller": {"reverse_recovery": false}}` in `--config`.

**Left steering limit:** at `0x40` the car turned left only with ~21 cm radius, too wide for the U-turns of the lab mat. Step 5 of `scripts/bench_test.py` (motor off) showed that `0x30` turns further and `0x28`/`0x20` no further, so `car.steering_min` is now `0x30` (with `car.steer_trim` -5, straight ahead stays `0x78`). Measured from an overhead video on 2026-12-22, full left is now a 15-17 cm radius (`vehicle.left_lock_curvature` 5.9 1/m); the bottom-left U-turn of the mat needs about that, so the car rounds it with only ~1 cm to spare.

**Steering trim (live):** if the car pulls to one side, change `car.steer_trim` in `src/config.py` (wheel %, negative = left). Only the UDP packet is corrected, so the overlay and `commands.csv` show 50 % for straight ahead, and full lock stays available.

**Track type:** `--line-color white` tracks white dashes on asphalt, `--line-color black` tracks black dashes on a white or bright pink mat (`vision.dark.mat_colors`; the darker grey floor is never mat). Dashes beside the car in a tight corner look too long and too far apart in the detector's simple ground model, so a dash may also pass on its true length (`dash_max_real_m`, 9 cm: the narrow white mat's dashes are 7-9 cm, and at 7 cm the near ones were dropped and the car drove half of run 2026-12-23 17:48 blind; border scraps measured 11.6 cm and more) and two dashes may link on their true distance (`link_max_real_m`, 10 cm), both measured with the calibrated lens. Pink in shade (down to `pink_rel_v`, 65 % of the mat's brightness: the lens dims the picture's edges and corners) still counts as mat, so it is no false mat edge and the dashes of a bend running off along the picture's edge are kept. There, ink must also be darker than 75 % of the brightest mat within 25 px (`ink_local_rel`, `ink_local_px`), so a dim patch of mat is no dash. The default, `auto`, decides from the surface in front of the car during the first frames. The white mat (and its faster backing up) is told from the pink one by the pink share of the ground right in front of the car only (`vision.dark.pink_patch`: the lower third of the picture below the horizon, its middle half; under `white_max_pink`, 8 %): a pink mat lying beside the narrow white one filled 36 % of the whole view in run 2026-12-23 17:48 and made the car back up twice as long, but at most 3 % of that patch; on the pink mat the patch is at least 22 % pink.

**Recordings:** `--record` writes `recordings/<date>_<time>_<mode>[_<tag>][_<cap>]/original.mp4`, `overlay.mp4` and `commands.csv` (`time,frame,wheel,speed`), with one row per video frame at the source frame rate. For example `recordings/2026-12-23_12-39_live_pink-v2_0x96`: date and time (to the minute, `_2` added for a second run in the same minute), mode (`live`, `live_dryrun`, `sim_<track>`, `video`), the optional `--tag` label (letters, digits, `-` and `.`; anything else becomes `-`) and, live, the throttle cap as a byte (`--max-throttle`, else `0x9A`).

**Tuning:** all thresholds, PID gains, speeds, camera geometry and the car's IP/ports are in [`src/config.py`](src/config.py). To override them without editing code, pass a partial JSON file such as `{"vehicle": {"buffer_m": 0.025}, "car": {"ip": "192.168.1.1"}}` with `--config my.json`.

---

## Verified Live Results

Full autonomous laps on the physical mats, no interventions, all four wheels on the mat throughout.

**Current build** (9d505b1, all at `--max-throttle 0x95`, both directions on both mats, no boundary crossings and no off-mat excursions). The numbers come from the recordings' `commands_*.csv`. The forward throttle ran from 50 % to 77.3 % (the `0x95` cap), and every three-point turn backed up at 66.7 % (`0x6E`). Directions are as seen from the overhead camera:

| Mat | Direction | Recording | Lap time | Three-point turns | Notes |
|---|---|---|---|---|---|
| White | clockwise | 22.5 s | ~22 s | 0 | |
| White | counter-clockwise | 70.2 s, 2 laps | ~36 s, then ~34 s | 3: 1 in lap 1, 2 in lap 2 | reverses of 1.16-1.24 s each; the white-mat reverse timing held with the pink mat in view behind it (white mat detected on every frame) |
| Pink | clockwise | 70.9 s, 2 laps | ~35 s, then ~35 s | 3: 1 in lap 1, 2 in lap 2 | reverses of 2.24-2.32 s each |
| Pink | counter-clockwise | 43.4 s | ~43 s | 2 | reverses of 2.28-2.32 s; one turned right, one left, each towards the side the line lay on (`recover_look_m`) |

Lap splits are estimated from when the onboard view and the steering trace repeat (to about 1 s).

Every lap beats the goal of one full lap in under 1 minute.

Earlier build (8b2df85, lens shading, stopped-car planning, white-mat reverse timing):

| Mat | `--max-throttle` | Lap time | Notes |
|---|---|---|---|
| White | `0x95` | ~41-42 s per lap, 2.5+ consecutive laps in 114.4 s | ~1.2 s reverses, no back-to-back reverses, no freezes |
| Pink | `0x96` | ~53-54 s with 3 three-point turns (7f00faf), ~60-61 s with 4 (8b2df85) | 4 three-point turns of ~2.3 s each, no false brake stops, no freezes |

---

## Roadmap & Deliverables

- [x] Repository setup, problem definition, and scope (`README.md`)
- [x] Software Requirements Specification (`docs/SRS.md`)
- [x] Technical review of FPV simulations (`docs/simulation_review.md`)
- [x] Matching FPV simulation + autonomous control loop (**Hardware Gate 1**)
- [x] Real FPV video lane-center & control overlay (**Hardware Gate 2**)
- [x] Training, benchmarking, and testing strategy (`docs/testing_strategy.md`)
- [ ] Recorded race runs (Original video + Overlay video + CSV logs)
- [ ] Live class demo and final results summary (`docs/results.md`)

