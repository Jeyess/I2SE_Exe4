# Final Results & Conclusion

The car drives itself around the course's mats from the FPV camera alone, and beats the goal of one full lap in under a minute on every lap of the final builds. The final demo run did ~3.4 laps in 60 s (~17.3 s per lap) with no three-point turn and no border crossing. Details of every tuning step are in [`TUNING_NOTES.md`](TUNING_NOTES.md); how to run everything is in the [README](../README.md).

## 1. Framework Overview

- **Vision Pipeline:** two lane detectors, picked with `--line-color` (or `auto`, from the surface in front of the car in the first frames).
  - **Asphalt** (`src/vision.py`): white centre dashes.
  - **Mats** (`src/vision_dark.py`): black dashes on the white or pink mat. It copes with glare and the lens shading, ignores painted signs, and drops pieces of the far outer border along the horizon ([Vision & Surface Detection](TUNING_NOTES.md#1-vision--surface-detection)).
- **Control Loop** (`src/controller.py`, `src/planner.py`):
  - **On asphalt:** PID steering on the lane offset and heading (`kp` 0.45, `heading_gain` 0.3), with dynamic speed.
  - **On the mats: a body-aware planner.** It steers the whole 4.2 x 6.8 cm body, turning about its rear axle 4.8 cm behind the camera. It remembers the dashes, borders and mat edge, and tries several hundred short paths from where the car will be after the response delay (0.44 s by default, 0.20 s with the white-mat configs). It keeps the body inside the lines and stops if even the best path would cross one.
  - **Speed:** at most 78 % (`0x95`) on straights, 73 % (`0x94`) into corners on the mat, and 68 % (`0x93`) braking and out of a corner (73 % out of it with the white-mat configs). At full lock it pushes up to 82 % (`0x96`) while the car crawls.
  - **Three-point turns:** a corner too tight for the car ends in an automatic turn, at most 3 per corner.
  - **Safety:** a 0.4 s command watchdog and `--max-throttle` keep the car safe.
- **Simulation Used:** the project's own FPV simulator (`sim/fpv_sim.py`, tracks `primary` and `unseen` in `sim/tracks.py`).
  - **Camera:** a pinhole model matched to the starter videos: 640 x 360 processing, 110° field of view, 6 cm above the floor, tilted 4° up.
  - **Car response:** steering latency and servo lag, throttle lag and camera noise.
  - **Mats:** the tests drive overhead photos of the real mats (`tests/data/lab_mat`, `white_mat_60x160`), rendered with the real lens shading, using a car model built from measurements (`tests/synthetic.py`, `MeasuredCar`). It has the 0.44 s response delay, the bench's full-lock speeds, and the grip measured from live runs (full left lock turns ~0.75 of the curvature from 12 cm/s on).

## 2. Quantitative Results

| Environment | Track | Laps in 60 s | Fastest Lap (s) | Off-Track Events | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Simulation** | Primary Track | 8 (all clean) | 7.17 | 0 | 3.5 ms/frame (p95 4.3) |
| **Simulation** | Unseen Track | 7 (all clean) | 7.93 | 0 | 3.6 ms/frame (p95 4.2) |
| **Physical RC Car** | 60 x 160 cm white mat, clockwise (final demo) | ~3.4 | ~17.2 (average ~17.3) | 0 border crossings, 0 three-point turns | 7.7 ms/frame (p95 8.5), plus the command-to-motion delay (0.20 s in the config) |

How each row was measured:
- **Simulation rows:** `python src/main.py --mode sim --track primary|unseen --duration 60 --headless`, run 2026-12-29. Detection was 100 % on both tracks. The latency is vision, control and overlay per frame.
- **Physical row:**
  - Laps, average lap and counts are from the video's Run Summary card, the fastest lap from its decision points ([README Demo](../README.md#demo)).
  - The latency comes from replaying that run's onboard video (1280 x 720, 1446 frames) through the same pipeline with `exp_cw.json`, with the dashes found in 100 % of frames.

### Final demo run (60 x 160 cm white mat, clockwise)

Command:
```
python src/main.py --mode live --max-throttle 0x95 --line-color black --duration 60 --record --config exp_cw.json
```
[`exp_cw.json`](../exp_cw.json) is for this mat clockwise: 1-thread video decoding, a planned response delay of 0.20 s, 3 s dash memory and 73 % throttle out of corners. Counter-clockwise uses [`exp_exit73.json`](../exp_exit73.json), the same without the dash memory. Without `--config` the car drives with the defaults (`decoder_threads` 0, 0.44 s). See [Lower video delay and the white-mat configs](TUNING_NOTES.md#lower-video-delay-and-the-white-mat-configs).

| Metric | Result |
| :--- | :--- |
| Laps completed | ~3.4 laps in 60 s (~17.3 s per lap on average; laps 1-3 ~17.5, ~17.3 and ~17.2 s) |
| Border crossings / Three-point turns (reverses) | 0 / 0 |
| Safety pauses (0 % throttle) | 0.48 s in total (12 frames, 0.8 % of the run) |
| Full steering lock (≥95 %) | 3.1 % of the run |
| Max throttle (77.3 %) | 5.9 % of the run |

### Live laps with the white-mat configs (60 x 160 cm mat, `--max-throttle 0x95`, 2026-12-28)

No border crossings and no three-point turns.

| Direction | Config | Lap time |
| :--- | :--- | :--- |
| Clockwise (final demo) | `exp_cw.json` | ~17.3 s on average |
| Clockwise (run before it) | `exp_cw.json` | 15.7-16.2 s |
| Counter-clockwise (two runs) | `exp_exit73.json` | ~15.5 s and ~16.8 s |

### Verified live laps with the default settings (build `9d505b1`, `--max-throttle 0x95`, both directions on both mats)

No boundary crossings and no off-mat excursions. Lap splits are estimated from the videos (to about 1 s).

| Mat | Direction | Lap time | Three-point turns |
| :--- | :--- | :--- | :---: |
| White | clockwise | ~22 s | 0 |
| White | counter-clockwise | ~36 s, then ~34 s | 3 |
| Pink | clockwise | ~35 s, then ~35 s | 3 |
| Pink | counter-clockwise | ~43 s | 2 |

### Measured-car mat tests (pytest, current defaults)

The 279-test suite passes. The two 60 x 160 cm white-mat laps, with the default settings (no `--config`):

| Lap | Lap time | Three-point turns | Closest the body came to a line |
| :--- | :---: | :---: | :---: |
| Clockwise | 26.3 s | 0 | +3.6 mm (inside) |
| Counter-clockwise | 32.3 s | 1 | -6.4 mm |

Every clearance floor, with its history, is in [Test Clearance Floors](TUNING_NOTES.md#6-test-clearance-floors).

## 3. Recorded Race Artifacts

Every run with `--record` writes one folder in `recordings/`. The folder is gitignored and stays on the computer that ran it:

```text
recordings/<YYYY-mm-dd_HH-MM>_<mode>[_<tag>][_<cap>]/   e.g. recordings/2026-12-23_12-39_live_pink-v2_0x96/
├── original.mp4      # the camera video
├── overlay.mp4       # the same video with the lane line, plan and wheel / speed
└── commands.csv      # time,frame,wheel,speed: one row per video frame
```

The final demo is committed in [`Demo/`](../Demo/):

- **Live Class Demo Recording:** [`Demo/final_demo.mp4`](../Demo/final_demo.mp4). This is a 64 s split screen with music: the bird's-eye camera and the onboard FPV view with the planner overlay in sync, 10 decision points, live throttle and steering telemetry, and the Run Summary card.
- **Command Log CSV:** [`Demo/Demo_commands.csv`](../Demo/Demo_commands.csv) (`time,frame,wheel,speed`, 1446 rows).
- **Config:** [`exp_cw.json`](../exp_cw.json), the `--config` override of the run.
- **Stills:** [`Demo/demo_preview.png`](../Demo/demo_preview.png) and [`Demo/sample_frames/`](../Demo/sample_frames/).
- **Raw videos:** the run's raw `original.mp4` and `overlay.mp4` and the overhead video are kept locally in the gitignored `recordings/final_Demo/`, to keep the repository small (41-69 MB each).

## 4. Key Takeaways & Lessons Learned

- **What Worked Well:**
  - **Planning for the whole car.** Planning for the whole body rather than steering the camera along the dashes keeps the rear wheels off the inside line. Planning from where the car will be after the response delay keeps braked cars from planning past the end of the mat.
  - **Measuring the real car, then building it into the simulator.**
    - What was measured: grip at full lock, bench full-lock speeds, reverse speeds on each mat, and the 15-17 cm full-left radius.
    - What it gave: once the simulator's car turned as wide as the real one, 24-run batches went from 18-21 laps (crossings down to -15 cm) to 23-24 laps, about 3 s faster ([Slip model](TUNING_NOTES.md#slip-model-how-far-the-car-really-turns)).
  - **Recording every live run.** `original.mp4`, `overlay.mp4` and `commands.csv` turned every failure into a reproducible test case, such as the far-border bug caught on camera in run `fix1`.
- **Challenges & Fixes:**
  - **Late camera pictures:** OpenCV's default video decoder held frames back, so the car reacted late. Decoding with one thread, and planning for 0.20 s instead of 0.44 s, brought the white-mat laps down to ~15-18 s ([Lower video delay](TUNING_NOTES.md#lower-video-delay-and-the-white-mat-configs)).
  - **Wheel easing off in the tight clockwise corner:** a dash missed for one frame was taken for a border. Fixed with the 3 s dash memory in `exp_cw.json`.
  - **Glare:** lights put a lighter stripe down glossy dashes, and run 18:28 found no dash at all. Fixed with a glare allowance.
  - **Lens shading:** the white mat's picture is up to a third darker at the sides. False borders kept the car off full lock until it ran wide (run 2026-12-23 11:18). Fixed with a per-column shading correction ([Glare, lens shading and painted signs](TUNING_NOTES.md#glare-lens-shading-and-painted-signs)).
  - **Painted signs:** the car followed the start sign's arrow into repeated three-point turns (run 18:29). Fixed by ignoring paint that rings a small round patch of mat.
  - **Far outer border:** along the horizon it broke into dash-sized pieces, and the line jumped onto it (run 2026-12-27 `fix1`, 43-46 s). Fixed with the far-border filter ([Far outer border](TUNING_NOTES.md#far-outer-border-along-the-horizon)).
  - **Re-lock after a gap:** after a 30 cm gap the remembered line was continued from raw dash centres ~6 cm apart, so it went 18-24 cm off and the real dashes were refused. Continuing the smoothed line puts it 1-2 cm off ([Lost dashes, re-lock and blind driving](TUNING_NOTES.md#lost-dashes-re-lock-and-blind-driving)).
  - **Three-point turns:** swinging the wheels while the stopped car still rolled carried it over the line. Fixed by holding the wheels for 0.2 s first (`controller.recover_hold_s`).
- **Future Improvements:**
  - **Faster exits that hold both ways round.** The graded corner exit (`controller.exit_grade_hi`) was 2-3 % faster in the simulator and suited an earlier clockwise run. Counter-clockwise, live, it ran over the outer border and needed 3 three-point turns ([Optional graded corner exit](TUNING_NOTES.md#optional-graded-corner-exit-controllerexit_grade_hi)). A speed rule that reads the corner ahead before the exit speeds up could make it safe both ways.
  - **A simulator car close enough to reproduce that failure.** The measured-car simulator does not show it, so it cannot yet catch such a change before a live test.
  - **Automatic lap splits.** Live lap times are estimated from the videos to about 1 s; splitting laps from `commands.csv` and the overhead video automatically would make them exact.
