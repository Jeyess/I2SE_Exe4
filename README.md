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

# 3. Run the overlay demo on a sample FPV video
python src/main.py --input recordings/sample_fpv.mp4 --show-overlay
```

---

## Roadmap & Deliverables

- [x] Repository setup, problem definition, and scope (`README.md`)
- [ ] Software Requirements Specification (`docs/SRS.md`)
- [ ] Technical review of FPV simulations (`docs/simulation_review.md`)
- [ ] Matching FPV simulation + autonomous control loop (**Hardware Gate 1**)
- [ ] Real FPV video lane-center & control overlay (**Hardware Gate 2**)
- [ ] Training, benchmarking, and testing strategy (`docs/testing_strategy.md`)
- [ ] Recorded race runs (Original video + Overlay video + CSV logs)
- [ ] Live class demo and final results summary (`docs/results.md`)

---

## Team
Ghost Crew

