# The Amazing Race: Autonomous Mini RC Car

An end-to-end, real-time autonomous driving system that steers a mini FPV (First-Person View) RC car around a racetrack—with **zero human intervention**.

---

## Demo

[![Final demo run on the 60 x 160 cm white mat: bird's-eye view, onboard FPV with the planner overlay, and live telemetry (click for the video)](Demo/demo_preview.png)](Demo/final_demo.mp4)

*Click the image for the 64 s presentation video (with music). The split screen shows the bird's-eye camera and the car's onboard FPV view with the planner overlay in sync, 10 decision points, live throttle and steering telemetry, and a Run Summary card at the end.*

**Run Summary**

| Metric | Result |
| :--- | :--- |
| Track & direction | `60 × 160 cm` white mat, clockwise |
| Laps completed | `~3.4 laps` in `60 s` (`~17.3 s` per lap on average) |
| Border crossings / Three-point turns (reverses) | `0` / `0` |
| Safety pauses (`0%` throttle) | `0.48 s` in total (`12` frames, `0.8%` of the run) |
| Configuration | `exp_cw.json`: 1-thread video, `0.20 s` delay, `3 s` dash memory |

**Command used:**

```bash
python src/main.py --mode live --max-throttle 0x95 --line-color black --duration 60 --record --config exp_cw.json
```

Counter-clockwise on the same mat, use `exp_exit73.json` instead: see [White-Mat Race Configs](#white-mat-race-configs).

**Files in [`Demo/`](Demo/):**

- `final_demo.mp4`: the 64 s presentation video (1920 × 1080, with music)
- `demo_preview.png`: the preview image above (the presentation video at 20 s)
- `Demo_commands.csv`: every command sent, one row per video frame (`time,frame,wheel,speed`)
- `sample_frames/`: 4 stills (hairpin micro-stop, border-guard pause, lap 3 S-curve, end summary)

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
- Reverse driving as a way of racing: the car only backs up briefly, on its own, in a three-point turn on the mat (see "Automatic three-point turns" [below](#how-live-driving-works-overview)).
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
3. **Decide:** Converts the offset between the car's heading and the center line into `Wheel` and `Speed` percentages; on the mats, a path planner steers the whole car body along the line.
4. **Act & Record:** Sends commands to the car (or simulator) and saves the original video, overlay video, and CSV log.

---

## Repository Structure

```text
├── assets/        # logo.png (web launcher header and favicon)
├── docs/          # SRS, simulation review, testing strategy, training & benchmarks, results
│                  #   TUNING_NOTES.md (measurements and live runs behind the defaults)
├── Demo/          # Final presentation video, preview image, Demo_commands.csv, sample stills
├── src/           # Vision (asphalt + mat detectors), path planner, control loop, car protocol, overlay, recorder,
│                  #   main.py (command line), launcher.py (web launcher) and stream.py (its Live View frames)
├── sim/           # FPV simulator and its tracks
├── scripts/       # bench_test.py (interactive car bench test), probe_rtsp.py (read-only camera probe),
│                  #   measure_delay.py (command-to-motion delay of a recorded run)
├── starter/       # Read-only course starter reference (WiFi FPV car control & sample video)
├── tests/         # pytest suite: 279 tests (223 for the car, 56 in test_launcher.py); test images and two mats seen from above (lab_mat, white_mat_60x160) in tests/data/
├── recordings/    # Created by --record (original video, overlay video, CSV log); not tracked by git
├── exp_cw.json           # --config for the 60 x 160 cm white mat, clockwise (the final demo run)
├── exp_exit73.json       # --config for the same mat, counter-clockwise
├── exp_delay.json, exp_fast.json   # earlier test configs, not for racing
├── launch_mac.command    # one-click web launcher, macOS
├── launch_windows.bat    # one-click web launcher, Windows
├── launch_linux.sh       # one-click web launcher, Linux
├── pytest.ini            # test settings
├── requirements.txt
└── README.md
```

---

## Quick Start (3 Steps)

Designed so any student can run it in under 2 minutes:

You need Python 3.9 or newer.

```bash
# 1. Get the code: clone it, or download the ZIP from GitHub and unzip it
git clone https://github.com/Jeyess/I2SE_Exe4.git
cd I2SE_Exe4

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

A browser control panel on this computer for **Live Race**, **Simulator** and **Video Replay**: click instead of typing commands. It works offline on the car's Wi-Fi and only needs step 2 of the [Quick Start](#quick-start-3-steps) (`pip install -r requirements.txt`) done first.

| System | Start it |
| :--- | :--- |
| macOS | double-click `launch_mac.command` (the first time: right-click, then **Open**) |
| Windows | double-click `launch_windows.bat` |
| Linux | `./launch_linux.sh`, or `sh launch_linux.sh` if the file lost its executable bit (e.g. from a ZIP) |
| Any | `python src/launcher.py` (`--port 9000` = first port to try, `--no-browser`) |

### What's Inside

- **Three modes:**
  - **Live Race:** defaults to *Race — 77%* (`0x95`), black line, 60 s and recording on. The other speed presets are *Safe / Slow — 68%* (`0x93`) and *Fast — 82%* (`0x96`), or type a custom byte from `0x84` to `0x9A`. (Straights stay at 78 % at most, so a cap above `0x95` only allows a stronger push at full lock.) The **Config** list picks the `--config` file:

    | Config | File |
    | :--- | :--- |
    | Default | none: the settings of `src/config.py` |
    | White mat, clockwise | `exp_cw.json` |
    | White mat, counter-clockwise | `exp_exit73.json` |

    It goes back to **Default** when the page is reloaded or the mode is switched.
  - **Simulator:** track `primary` or `unseen`, or manual keyboard driving.
  - **Video Replay:** plays the starter clip, the camera video of an earlier run, or any video file by its path.
- **Live View (default):** watch the car's camera with the vision/planner overlay right in the page, with live FPS and lane-detection stats. Switch to the **Console** tab any time for the logs; a red dot there flags warnings or errors.
- **One-click safety:** click **EMERGENCY STOP** or press `Esc` on the page to stop the car at once and save the recordings. A live race asks for confirmation first, naming the throttle cap and the chosen config, and invalid settings are flagged so the run cannot start.
- **Recordings panel:** the 30 most recent runs, tagged by mode and throttle, each with an **Open Folder** button.
- **Optional popup window:** off by default, since Live View is built into the page. Switch on *Also open a video window* (in Video Replay *Also open the overlay window*) to get the classic OpenCV / simulator window too, with its own `Esc` / `Q` / `Space`. Manual keyboard driving switches it on and locks it, as it reads the keys there.

<details>
<summary><b>Technical details (streaming, ports, security & tests)</b></summary>

- **Dependencies:** the launcher adds none of its own, but it reads the car's settings from `src/config.py`, which needs numpy. Without step 2 of the Quick Start it stops with `No module named 'numpy'`.
- **Python used by the launch scripts:** `.venv`'s Python if it exists. Otherwise the macOS and Linux scripts use `python3`, then `python`; the Windows script uses `python`, then `python3`.
- **Address and security:** the page opens at `http://127.0.0.1:8765`, or at the next free port of the 19 after it, or any free port. It only listens on this computer, and every API request (the Live View pictures included) needs the page's own per-session token.
- **Offline assets:** system fonts, inline icons and the logo from `assets/logo.png` (served by the launcher itself, also as the favicon) only, so the page needs no internet.
- **The panel in detail:**
  - **Start buttons:** each tab has its own, **Start Live Race** (or **Start Dry Run**), **Run Simulator** and **Play Video**. Video Replay offers the videos in `starter/video/` and each recording's `original.mp4`, or a typed path.
  - **Defaults:** the Simulator defaults to 60 s; Video Replay plays the whole video unless a duration is set. In Live Race, Dry run is off and Config is Default.
  - **Checks:** a bad throttle byte, a duration not above 0 or over 3600 s, a missing video file, a config other than the two offered or a bad run name is shown above the buttons, and the run cannot start. **Show CLI command** opens the exact `src/main.py` command that will run.
  - **Runs:** one at a time. The status pill shows Idle / Running (with the elapsed and planned time) / Stopping.
- **Live View streaming:**
  - **How frames get to the page:** `main.py` gets a folder from the launcher (`AMAZING_RACE_STREAM_DIR`) and keeps its latest overlay frame there (`src/stream.py`: encoded off the control loop's thread). Run from a terminal, it writes nothing.
  - **Endpoints:** the page shows the frames as MJPEG from `/api/stream` (at most 15 FPS, 640 px wide). `/api/frame` is the latest frame once, and `/api/status` carries the run's numbers.
  - **Badge:** Live / Dry run / Simulator / Replay, with the frame rate and lane-detection share.
  - **Pacing:** streamed to the page, the simulator and Video Replay run at real-time pace.
  - **Idle and after a run:** while idle the card shows three quick-start steps for the chosen tab. After a run it shows the last frame, dimmed, until the launcher is closed.
  - **Console tab:** `main.py`'s output, with **Clear**. The red dot marks an error or warning in the output, or a failed run.
- **Stopping and shutdown:**
  - **EMERGENCY STOP and `Esc`:** both interrupt the run like Ctrl+C, so `main.py` stops the car and saves its recordings. If the run is still going after 3 s, it is terminated.
  - **Windows:** the run gets `CTRL_BREAK_EVENT` and is started through a one-line bootstrap that turns it into Ctrl+C.
  - **Closing the launcher** (Ctrl+C in its window) stops a running race first.
- **Tests:** `tests/test_launcher.py` checks the commands the launcher builds against `src/main.py`'s own argument parser, the input checks, the HTTP API and the Live View stream. It uses a stand-in script, never `main.py` or the car. `tests/test_stream.py` checks `src/stream.py` and a short video replay with it.
- **Recordings panel:** the tags are Live / Dry run / Sim / Video, plus the throttle byte where the folder name gives it. **Open Folder** shows the run in Finder / Explorer / the file manager.

</details>

---

## Usage

### Quick Commands

**Simulator & Testing**

| What | Command |
| :--- | :--- |
| Simulator race (autonomous, window + minimap) | `python src/main.py --mode sim --track primary --duration 60 --record` |
| Unseen track (generalization) | `python src/main.py --mode sim --track unseen --duration 60 --record` |
| Manual keyboard driving (WASD / arrows) | `python src/main.py --mode sim --manual` |
| Headless sim benchmark (no window, fast) | `python src/main.py --mode sim --track unseen --headless` |
| Test suite (279 tests) | `pytest -v` |

**Live RC Car & Video**

| What | Command |
| :--- | :--- |
| Web launcher (browser page, no typing) | `python src/launcher.py` |
| Live physical RC car (car WiFi: RTSP video + UDP drive) | `python src/main.py --mode live --record` |
| **Race on the 60 x 160 cm white mat, clockwise** | `python src/main.py --mode live --max-throttle 0x95 --line-color black --duration 60 --record --config exp_cw.json` |
| **The same mat, counter-clockwise** | `python src/main.py --mode live --max-throttle 0x95 --line-color black --duration 60 --record --config exp_exit73.json` |
| Dry run: video, vision, overlay and recording, no commands sent | `python src/main.py --mode live --dry-run --record` |
| Gentle first laps (throttle byte capped; below `0x8C` the car may stall in corners) | `python src/main.py --mode live --max-throttle 0x8E --record` |
| Labelled recording folder (e.g. by mat) | `python src/main.py --mode live --max-throttle 0x95 --record --tag pink-v2` |
| Local webcam instead of the car feed | `python src/main.py --mode live --camera 0` |
| Real FPV video overlay (Hardware Gate 1) | `python src/main.py --mode video --input starter/video/20260629103348.mp4 --record --show-overlay` |

`python src/main.py --help` lists every option.

### White-Mat Race Configs

The fast laps on the 60 x 160 cm white mat need one of these files, passed with `--config` or picked in the web launcher's **Config** list. **Without one, the car drives with the slower-reacting defaults.**

| Setting | Default (no `--config`) | `exp_cw.json` (clockwise) | `exp_exit73.json` (counter-clockwise) |
| :--- | :---: | :---: | :---: |
| Video decoder threads (`car.decoder_threads`) | 0 (OpenCV's default) | 1 | 1 |
| Response delay planned for (`planner.response_delay_s`) | 0.44 s | 0.20 s | 0.20 s |
| Memory of dashes further on (`planner.keep_dashes_s`) | 0 (off) | 3 s | 0 (off) |
| Throttle out of a corner (`controller.transition_speed`) | 68 % | 73 % | 73 % |

Both files also set `controller.mat_entry_speed` to 68 %, which is the default. Everything else stays at the defaults.

- **Match the file to the direction.** The 3 s dash memory keeps the wheel steady into the tight corner clockwise. Counter-clockwise, a simulated car ran over the border with it.
- **Decoder threads and response delay belong together.** One decoder thread shows the car its camera picture sooner, so the planner looks less far ahead in time. Do not change just one of them (e.g. with `--decoder-threads 1` alone).
- The measurements are in [`docs/TUNING_NOTES.md`](docs/TUNING_NOTES.md#lower-video-delay-and-the-white-mat-configs).

### Safety & Kill Switch

- **`ESC`, `q` or `SPACE`** in the video / simulator window: sets `Speed = 0`, `Wheel = 50`, disconnects and flushes the recordings. Without a window (`--headless`, or the web launcher's default), Ctrl+C in the terminal, or **EMERGENCY STOP** / `Esc` on the launcher's page, does the same.
- **Command watchdog (live):** the car is stopped if the main loop sends no new command for 0.4 s (`car.command_timeout_s`).
- **Video watchdog (live):** the car is stopped after 0.5 s without a video frame, and the run ends if none comes for about 5 s more.

### How Live Driving Works (Overview)

- **Track & surface detection** (`--line-color`): `white` follows white dashes on asphalt, `black` follows black dashes on a white or bright pink mat (`vision.dark.mat_colors`), and the default `auto` decides from the surface in front of the car during the first frames. The dark-mat detector copes with glare and lens shading, ignores painted signs, and drops pieces of the far outer border along the horizon (`dark.piece_max_rows`, `piece_rel_v`, `piece_reach_px`).
- **Body-aware path planning** ([`src/planner.py`](src/planner.py)): steers the whole car body (4.2 x 6.8 cm, turning about its rear axle 4.8 cm behind the camera), not just the camera. It remembers the dashes, border lines and mat edge, tries several hundred short paths after the response delay (0.44 s by default, 0.20 s with the [white-mat configs](#white-mat-race-configs)) and takes the one that keeps the body away from the borders; if even the best path would cross a line or leave the mat, the car stops. Without dashes in view it follows the remembered line along its smoothed bend, so dashes seen again after a gap re-lock to the map. Sizes are in `VehicleConfig`, weights in `PlannerConfig`.
- **Speed control:** at most 78 % (`0x95`) on straights and 73 % (`0x94`) into corners on the mat, down to 68 % (`0x93`) braking for a corner and out of it (73 % with the white-mat configs) until the line is known straight 22 cm ahead. Crawling at full lock, the throttle may push up to 82 % (`0x96`), less near the end of the mat. `--max-throttle` can only lower all of it. The graded corner exit (`controller.exit_grade_hi`) is an option, off by default: in a live A/B on the 60 x 160 cm mat it ran wide counter-clockwise.
- **Automatic three-point turns** (mat): a corner too tight for the car ends in a stop; the car stands 0.2 s with its wheels held (`controller.recover_hold_s`), swings them to the other lock, backs up about 5.5 cm, swings back and drives on. At most 3 per corner (`controller.recover_tries`). Switch them off with `{"controller": {"reverse_recovery": false}}` in `--config`.
- **Steering limits & trim:** full left is `car.steering_min` (`0x30`, a 15-17 cm radius). If the car pulls to one side, change `car.steer_trim` (wheel %, negative = left); only the UDP packet is corrected, so straight ahead still shows as 50 %.

### Recordings

`--record` writes one folder per run:

```text
recordings/
└── 2026-12-23_12-39_live_pink-v2_0x96/   # <date>_<time>_<mode>[_<tag>][_<cap>]
    ├── original.mp4                      # the camera video
    ├── overlay.mp4                       # the same video with the overlay
    └── commands.csv                      # time,frame,wheel,speed: one row per video frame
```

- **Date and time** to the minute (`_2` added for a second run in the same minute).
- **Mode:** `live`, `live_dryrun`, `sim_<track>` or `video`.
- **Tag:** the optional `--tag` label (letters, digits, `-` and `.`; anything else becomes `-`).
- **Cap:** live only, the throttle cap as a byte (`--max-throttle`, else `0x9A`).
- `commands.csv` has one row per video frame at the source frame rate.

### Configuration & Calibration

All thresholds, PID gains, speeds, camera geometry and the car's IP/ports are in [`src/config.py`](src/config.py). To override them without editing code, pass a partial JSON file with `--config my.json`:

```json
{"vehicle": {"buffer_m": 0.025}, "car": {"ip": "192.168.1.1"}}
```

`python scripts/bench_test.py` runs the interactive bench test, step by step (wheels off the ground, except the steps it asks for on the mat); `--section N` runs one section only (e.g. 5: more left lock, servo only; 6: reverse; 7: throttle at full lock on the mat).

The measurements and live runs behind the defaults (run timestamps, thresholds, grip, clearance floors and the live A/B results) are in [`docs/TUNING_NOTES.md`](docs/TUNING_NOTES.md).

---

## Verified Live Results

Full autonomous laps on the physical mats, no interventions, all four wheels on the mat throughout.

**White-mat configs** (60 x 160 cm mat, 60 s runs at `--max-throttle 0x95`, 2026-12-28; no border crossings and no three-point turns):

| Direction | Config | Lap time |
|---|---|---|
| Clockwise ([final demo](#demo)) | `exp_cw.json` | ~17.3 s on average, ~3.4 laps in 60 s |
| Clockwise (run before it) | `exp_cw.json` | 15.7-16.2 s |
| Counter-clockwise (two runs) | `exp_exit73.json` | ~15.5 s and ~16.8 s |

**Default settings** (build 9d505b1, all at `--max-throttle 0x95`, both directions on both mats, no boundary crossings and no off-mat excursions). The numbers come from the recordings' `commands_*.csv`. The forward throttle ran from 50 % to 77.3 % (the `0x95` cap), and every three-point turn backed up at 66.7 % (`0x6E`). Directions are as seen from the overhead camera:

| Mat | Direction | Recording | Lap time | Three-point turns | Notes |
|---|---|---|---|---|---|
| White | clockwise | 22.5 s | ~22 s | 0 | |
| White | counter-clockwise | 70.2 s, 2 laps | ~36 s, then ~34 s | 3: 1 in lap 1, 2 in lap 2 | reverses of 1.16-1.24 s each; the white-mat reverse timing held with the pink mat in view behind it (white mat detected on every frame) |
| Pink | clockwise | 70.9 s, 2 laps | ~35 s, then ~35 s | 3: 1 in lap 1, 2 in lap 2 | reverses of 2.24-2.32 s each |
| Pink | counter-clockwise | 43.4 s | ~43 s | 2 | reverses of 2.28-2.32 s; one turned right, one left, each towards the side the line lay on (`recover_look_m`) |

Lap splits are estimated from when the onboard view and the steering trace repeat (to about 1 s).

Every lap in the two tables above beats the goal of one full lap in under 1 minute.

**Earlier build** (8b2df85, lens shading, stopped-car planning, white-mat reverse timing):

| Mat | `--max-throttle` | Lap time | Notes |
|---|---|---|---|
| White | `0x95` | ~41-42 s per lap, 2.5+ consecutive laps in 114.4 s | ~1.2 s reverses, no back-to-back reverses, no freezes |
| Pink | `0x96` | ~53-54 s with 3 three-point turns (7f00faf), ~60-61 s with 4 (8b2df85) | 4 three-point turns of ~2.3 s each, no false brake stops, no freezes |

---

## Roadmap & Deliverables

- [x] Repository setup, problem definition, and scope (`README.md`)
- [x] Software Requirements Specification (`docs/SRS.md`)
- [x] Technical review of FPV simulations (`docs/simulation_review.md`)
- [x] Matching FPV simulation + autonomous control loop (**Hardware Gate 2**)
- [x] Real FPV video lane-center & control overlay (**Hardware Gate 1**)
- [x] Training, benchmarking, and testing strategy (`docs/testing_strategy.md`)
- [x] Recorded race runs (`--record` saves the original video, overlay video and CSV log of every run in the gitignored `recordings/`; the presentation video and the final demo run's `Demo_commands.csv` are committed in [`Demo/`](Demo/))
- [x] Live class demo and final results summary ([`docs/results.md`](docs/results.md); demo video and run highlights in [Demo](#demo))

