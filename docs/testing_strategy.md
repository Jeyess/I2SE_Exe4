# Testing Strategy

## 1. Testing Philosophy
Because this project is a **"need-to-work" live demo challenge**, testing is structured as a staged gate pipeline: every module is verified in isolation first, then integrated in simulation, then validated on recorded real FPV videos, and finally stress-tested on the physical mini RC car.

```text
Unit Tests ──▶ Offline Video Tests ──▶ Simulation Integration ──▶ Hardware-in-the-Loop (Live Track)
```

---

## 2. Test Levels & Scope

### 2.1 Unit Tests (`pytest`)
Fast, deterministic tests verifying core logic without needing a simulator or camera:
- **Vision Module:**
  - Synthetic lane images (straight, gentle left/right curve, sharp turn, missing dashed segment) produce expected lane-center coordinates.
  - Lighting robustness: brightness/contrast perturbations (`±30%`) still return valid lane-center estimates without crashing.
  - Fallback behavior: if a single frame is blank or occluded, the detector safely reuses the last valid estimate or triggers a safe slowdown rather than throwing an exception.
- **Control Loop (`Wheel` & `Speed`):**
  - Output clamping: `Wheel` is strictly within `[0, 100]` (`50%` = straight) and `Speed` is strictly within `[0, 100]` (no negative/reverse values).
  - Directional sanity: positive cross-track error (lane center to the right) outputs `Wheel > 50%`; negative error outputs `Wheel < 50%`.
  - Speed scaling: sharper steering angles automatically reduce `Speed`.
- **Overlay Renderer & CSV Logger:**
  - Overlay draws the yellow lane-center line and legible `Wheel` / `Speed` text without altering frame resolution.
  - CSV logger writes exact header `time,frame,wheel,speed` with monotonically increasing timestamps and frame indices.

### 2.2 Offline Real-Video Replay Tests (Hardware Gate 1 Verification)
Run the full vision + control + overlay pipeline on recorded real FPV videos from the mini RC car:
- **Visual Inspection:** Confirm the yellow center line tracks the lane accurately through straights and curves, and `Wheel` / `Speed` percentages react smoothly.
- **Real-Time Throughput:** Assert average frame processing time is `≤ 1 / Source_FPS` (e.g., `≤ 33.3 ms` at 30 FPS).
- **Artifact Integrity Check:** Verify that a single run generates all three required files (`original.mp4`, `overlay.mp4`, `commands.csv`) and that `CSV row count == original video frame count == overlay video frame count`.

### 2.3 Simulation Integration Tests (Hardware Gate 2 Verification)
Run the autonomous controller end-to-end inside the FPV simulator:
- **Minimum Pass Test:** Complete at least **1 full lap in under 60 seconds** with **0 off-track events**.
- **Endurance Test:** Run continuously for a full **60-second race** and verify zero crashes, zero memory leaks, and consistent lap times.
- **Track Generalization Test:** Swap in an unseen track layout (different turn radii and curvature order) and verify the car completes a clean lap without code modifications.
- **Perturbation / Recovery Test:** Spawn the car slightly off-center (`±25%` lane width) or at a slight heading angle (`±15°`) and verify it recovers cleanly back to the center line.

### 2.4 Hardware-in-the-Loop & Live Track Tests
Once the physical mini RC car is unlocked:
1. **Bench Test (Wheels Off Ground / Low Speed):** Verify computer-to-car command link, steering direction (left vs. right polarity), steering deadzone, and emergency stop (`Spacebar` / `ESC` kill switch).
2. **Low-Speed Single-Lap Validation:** Cap max speed (e.g., `40%`) to confirm full autonomous lane-keeping for 1 full lap under classroom lighting.
3. **Speed Escalation Trials:** Incrementally raise speed cap (`50% → 60% → 70%+`) while logging laps per minute, off-track events, and full recordings (original video, overlay video, CSV).
4. **Live Demo Dress Rehearsal:** Execute a full 60-second timed run from cold start (launch script → autonomous race → automatic stop & file save) with zero human intervention.

---

## 3. Edge Cases & Failure Modes Checklist

| Failure Mode | Expected System Behavior | How We Test It |
| :--- | :--- | :--- |
| **Sudden Lighting / Glare on Mat** | Adaptive thresholding maintains lane lock | Test on bright, dim, and shadowed video frames |
| **Dropped / Corrupted FPV Frame** | Skip bad frame gracefully; hold safe control briefly, stop if stream drops `> 0.5s` | Inject `None` / black frames in unit tests |
| **Sharp Hairpin Turn** | Speed drops automatically; max steering applied smoothly | Dedicated hairpin corner test in simulator |
| **Track Layout Changed on Race Day** | Only config/HSV calibration needed (no code changes) | Test on alternate unseen simulator track |
| **End of 60s Race / Emergency** | Immediate `Speed = 0%`, `Wheel = 50%`, clean flush & save of MP4 + CSV files | Automated kill-switch test before every live run |

---

## 4. Definition of Done (Pre-Demo Sign-Off)
- [ ] All `pytest` unit tests pass (`100%` green).
- [ ] Real FPV video overlay runs at native FPS with accurate yellow center line and `Wheel` / `Speed` display.
- [ ] Simulator completes `≥ 1` clean lap in `< 60s` on both the primary track and an unseen track.
- [ ] Automated recorder outputs synchronized `original.mp4`, `overlay.mp4`, and `commands.csv` on every run.
- [ ] Physical RC car completes `≥ 1` autonomous clean lap in `< 60s` during dry-run testing.