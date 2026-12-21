# The Amazing Race: Autonomous Mini RC Car

An end-to-end, real-time autonomous driving system that steers a mini FPV (First-Person View) RC car around a racetrack—with **zero human intervention**.

![FPV Overlay Demo](docs/assets/demo_overlay.gif)
<!-- Replace with a screenshot or GIF showing the yellow lane-center line and Wheel/Speed overlay -->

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
- Reverse driving (forward motion only).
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
├── docs/          # SRS document, simulation review, testing strategy, final results
├── src/           # Vision pipeline, control loop, overlay renderer, CSV logger
├── sim/           # FPV simulation environment and controller bridge
├── starter/       # Read-only course starter reference (WiFi FPV car control & sample videos)
├── tests/         # Unit tests and benchmark scripts
├── recordings/    # Sample race outputs (original video, overlay video, CSV logs)
└── README.md

```

---

## Quick Start (3 Steps)

Designed so any student can run it in under 2 minutes:

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<repo-name>.git
cd <repo-name>

# 2. Install dependencies
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Watch the car race itself in the FPV simulator
python src/main.py --mode sim --track primary --duration 60 --record
```

---

## Usage

| What | Command |
| :--- | :--- |
| Simulator race (autonomous, window + minimap) | `python src/main.py --mode sim --track primary --duration 60 --record` |
| Unseen track (generalization) | `python src/main.py --mode sim --track unseen --duration 60 --record` |
| Simulator, manual keyboard driving (WASD / arrows) | `python src/main.py --mode sim --manual` |
| Headless sim benchmark (no window, fast) | `python src/main.py --mode sim --track unseen --headless` |
| Real FPV video overlay (Hardware Gate 1) | `python src/main.py --mode video --input starter/video/20260629103348.mp4 --record --show-overlay` |
| Live physical RC car (car WiFi: RTSP video + UDP drive) | `python src/main.py --mode live --record` |
| Live, dry run: video, vision, overlay and recording, but no commands sent | `python src/main.py --mode live --dry-run --record` |
| Live, gentle first laps (throttle byte capped; below `0x8C` the car may stall in corners) | `python src/main.py --mode live --max-throttle 0x8E --record` |
| Live mode with a local webcam instead of the car feed | `python src/main.py --mode live --camera 0` |
| Test suite | `pytest -v` |

**Kill switch:** `ESC`, `q` or `SPACE` sets `Speed = 0`, `Wheel = 50`, disconnects and flushes the recordings. In live mode the car is also stopped if the main loop sends no new command for 0.4 s.

**Car size and borders (live):** on the white mat `src/planner.py` steers the whole car body (4.2 x 6.8 cm, turning about its rear axle 4.8 cm behind the camera), not just the camera. It remembers the dashes, border lines and mat edge around the car, tries several hundred short paths after the 0.44 s response delay, and takes the one that keeps the body away from the borders. Sizes and steering limits are in `VehicleConfig`, weights in `PlannerConfig`. If even the best path would leave the mat, the car stops.

**Speed and lost dashes (live):** at most 64 % (`0x92`) on straights, 50 % (`0x8F`) in corners, 45 % (`0x8E`) when the body is about to touch a border. While the car crawls (< 4.5 cm/s, measured from the dashes) the throttle rises to at most 68 % (`0x93`) and drops again as soon as it moves. `--max-throttle` can only lower all that. Without visible dashes the car follows the remembered line for up to 3.5 s, then stops.

**Left steering limit:** measured at full lock, the car turns right with ~13 cm radius but left only with ~21 cm, which is too wide for the U-turns of the lab mat. Step 5 of `scripts/bench_test.py` tests bytes below `0x40` with the motor off. A value that helps goes into a JSON file for `--config`, e.g. `{"car": {"steering_min": 48}}`; set `vehicle.left_lock_curvature` (1/m) to the newly measured value.

**Steering trim (live):** if the car pulls to one side, change `car.steer_trim` in `src/config.py` (wheel %, negative = left). Only the UDP packet is corrected, so the overlay and `commands.csv` show 50 % for straight ahead, and full lock stays available.

**Track type:** `--line-color white` tracks white dashes on asphalt, `--line-color black` tracks black dashes on a white mat. The default, `auto`, decides from the surface in front of the car during the first frames.

**Recordings:** `--record` writes `recordings/<timestamp>_<mode>/original.mp4`, `overlay.mp4` and `commands.csv` (`time,frame,wheel,speed`), with one row per video frame at the source frame rate.

**Tuning:** all thresholds, PID gains, speeds, camera geometry and the car's IP/ports are in [`src/config.py`](src/config.py). To override them without editing code, pass a partial JSON file such as `{"vehicle": {"buffer_m": 0.025}, "car": {"ip": "192.168.1.1"}}` with `--config my.json`.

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

---

## Team
Ghost Crew

