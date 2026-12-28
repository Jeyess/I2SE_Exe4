# Training Mechanism & Benchmarks

## 1. Overview
To achieve reliable, real-time autonomous driving across changing track layouts while keeping the project simple and reproducible (**KISS**), we separate our system optimization into two phases:
1. **Simulation Tuning / Training:** Fast, repeatable iteration with zero hardware risk.
2. **Sim-to-Real Calibration:** Adapting vision thresholds, steering response, and speed profiles using real FPV videos from the mini RC car.

---

## 2. Training & Tuning Mechanism

### 2.1 Primary Approach: Computer Vision + Adaptive PID Control (KISS Baseline)
Instead of relying solely on a black-box neural network that can fail on a new track mat or under different classroom lighting, our baseline uses a tunable **Vision + PID** pipeline:

1. **Vision Calibration (Lane-Center Detection):**
   - Apply perspective transform / Region of Interest (ROI) cropping to focus on the road ahead of the car.
   - Tune color-space thresholds (HSV / adaptive grayscale) to isolate the lane markings (dashed center line and red/white track curbs) across different lighting conditions.
   - Fit the lane center curve and extract a lookahead target point to compute the **Cross-Track Error (CTE)** (horizontal offset from image center).

2. **Control Loop Tuning (Steering & Speed):**
   - **Steering (`Wheel: 0%–100%`, `50%` = straight):** Tuned via a PID controller (`Kp`, `Ki`, `Kd`) mapping CTE and heading error to steering angle.
     - Start with `Ki = 0, Kd = 0` and increase `Kp` until the car tracks turns smoothly.
     - Add `Kd` to dampen oscillation/weaving on straights.
     - Keep `Ki` at `0` (or minimal) to prevent integral windup on sharp turns.
   - **Throttle (`Speed: 0%–100%`, forward only):** Dynamically scaled inversely to steering magnitude / upcoming curvature—higher speed on straights, reduced speed on tight curves to prevent leaving the lane.

3. **Automated Parameter Search in Simulation:**
   - Run automated grid/random sweeps of `(Kp, Kd, lookahead_distance, base_speed, turn_slowdown)` in headless simulation mode to find parameter sets that maximize clean laps per minute without off-track violations.

### 2.2 Optional Extension: Behavioral Cloning (Supervised ML)
If desired as an experimental comparison against the PID baseline:
- **Data Collection:** Record clean laps in the simulator (and/or manually driven real FPV footage) using the standard CSV schema `<time, frame, wheel, speed>`.
- **Data Augmentation:** Apply random brightness/contrast shifts, slight horizontal flips (inverting `wheel = 100 - wheel`), and synthetic camera noise to improve sim-to-real transfer.
- **Model & Training:** Train a lightweight CNN (e.g., PilotNet-style architecture) minimizing Mean Squared Error (MSE) on `(wheel, speed)` predictions, ensuring inference stays under `15 ms` on CPU.

### 2.3 Sim-to-Real Transfer Calibration
Before running on the physical RC car:
- Match simulator camera pitch, height, and Field of View (FOV) to real FPV frames.
- Measure real RC car steering deadzone, latency, and minimum throttle needed to overcome static friction, then inject matching constraints into the simulator.

---

## 3. Simulation Benchmarks

Every controller version is evaluated across **at least two tracks** (the primary track mat and an unseen validation track) over a **60-second** window:

| Metric | Definition | Passing Target | Stretch Goal |
| :--- | :--- | :---: | :---: |
| **Clean Laps / Minute** | Full laps completed in 60s with 0 off-track events | `≥ 1.0 lap` | `≥ 3.0 laps` |
| **Fastest Lap Time** | Time (seconds) for the fastest valid single lap | `< 60 s` | `< 20 s` |
| **Lane-Keeping Accuracy** | % of frames where the car remains fully inside the lane | `100%` | `100%` |
| **Mean Cross-Track Error (CTE)** | Average absolute pixel/cm distance from lane center | `< 15%` lane width | `< 8%` lane width |
| **Steering Smoothness** | Mean absolute frame-to-frame change `|ΔWheel|` | `< 5% / frame` | `< 2% / frame` |
| **Loop Processing Latency** | Average time from frame capture to control output | `≤ 33 ms` (30 FPS) | `≤ 15 ms` (60+ FPS) |
| **Unseen Track Generalization** | Clean laps on a brand-new track without code changes | `≥ 1.0 lap` | `≥ 2.0 laps` |

---

## 4. Real FPV Video Benchmarks

### 4.1 Offline Replay Benchmark (Pre-Hardware Gate)
Evaluated by running the vision + overlay pipeline on recorded real FPV videos from the mini RC car:

| Metric | Definition | Target |
| :--- | :--- | :---: |
| **Detection Continuity** | % of video frames where the yellow lane center line is validly detected | `≥ 98%` |
| **Real-Time FPS** | Processing frame rate including overlay rendering and CSV export | `≥ Source FPS` (typically 30 FPS) |
| **Directional Agreement** | % of frames where computed `Wheel` direction matches true curve direction (left/straight/right) | `≥ 95%` |
| **Command Stability** | Absence of sudden erratic jumps (`|ΔWheel| > 25%` between adjacent frames) | `< 1%` of frames |
| **Artifact Sync** | Exact match between CSV row count and total video frame count | `100%` exact match |

### 4.2 Live Physical Race Benchmark
Evaluated during TA sessions and the live classroom demo:
- **Minimum Pass:** `≥ 1` full lap in `< 60 seconds`, zero off-track excursions, zero human intervention.
- **Competition Score:** Maximum number of clean laps in 60 seconds.
- **Recording Completeness:** Every race produces `(1) original_video.mp4`, `(2) overlay_video.mp4`, and `(3) commands.csv` with `<time, frame, wheel, speed>` at the native frame rate.

---

## 5. Benchmark Results Log

**Tuned Controller Baseline (PID v1.1):** `Kp = 0.45`, `Ki = 0.02`, `Kd = 0.02`, curvature feed-forward = `0`, image-space bottom-anchored dash tracker (`roi_top_frac = 0.55`, bottom `25%` anchor corridor, `5.1 ms` avg latency on 1080p).

| Run ID | Environment (Sim / Real) | Track | Controller Version | Laps in 60s | Off-Track Count | Avg Latency (ms) | Mean CTE / Accuracy | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `RUN-01` | Sim | `track_primary` | Vision + PID v1.1 | 8 (~7.5 s/lap) | 0 | ~1.3 ms | 2.2 cm | Baseline pass; 150/150 frame & CSV sync verified |
| `RUN-02` | Sim | `track_unseen` | Vision + PID v1.1 | 7 (~8.6 s/lap) | 0 | ~1.3 ms | 3.0 cm | Generalization pass (0 code changes) |
| `RUN-03` | Real (Offline Video) | Starter Lab Clip (`20260629103348.mp4`) | Vision + PID v1.0 | N/A | N/A | ~2.7 ms | N/A | 1505/1505 frames synced @ 25.02 FPS; no track mat in clip |
| `RUN-04` | Real (Offline Video) | Classroom Track Mat (`data/track_mat.mp4`) | Vision + PID v1.1 | N/A | N/A | ~5.1 ms (6.5 ms p95) | 100% valid frames (3.2 px median error) | Hardware Gate 1 pass; 736/736 frames synced @ 133 FPS throughput; bottom-anchor prevents parallel-lane jumps |
| `RUN-05` | Real (Live RC Car) | 60 x 160 cm white mat, clockwise | Mat detector + path planner, `exp_cw.json` | ~3.4 (~17.3 s/lap) | 0 | ~7.7 ms (8.5 ms p95) | Dashes found in 100% of frames | Final demo run, no three-point turns, 0.48 s of safety pauses ([video](../Demo/final_demo.mp4)) |
