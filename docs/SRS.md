# Software Requirements Specification (SRS)
**Project:** The Amazing Race — Real-Time Autonomous Control of Mini RC Cars  
**Document Version:** 1.0  

---

## 1. Introduction

### 1.1 Purpose
This document defines the functional, non-functional, and interface requirements for an end-to-end autonomous driving framework for a mini FPV (First-Person View) RC car. The system is designed as a "need-to-work" solution capable of running reliably in a live classroom demonstration.

### 1.2 Scope
The system ingests a live or recorded FPV video stream, computes the lane center line in real time, and generates autonomous steering (`Wheel`) and throttle (`Speed`) commands to keep the car inside the lane. The software must operate in both:
1. A matching FPV simulation environment (for development and preliminary validation).
2. A physical mini RC car environment (for live races and demos).

### 1.3 Definitions & Conventions
- **FPV (First-Person View):** Live video feed captured from a camera mounted on the mini RC car.
- **Wheel (`0%`–`100%`):** Steering control output, where `50%` represents straight ahead, `< 50%` steers left, and `> 50%` steers right (e.g., `55%` is slightly right of center).
- **Speed (`0%`–`100%`):** Forward throttle output (`0%` = stop, `100%` = full forward throttle; no reverse gear required).
- **Hardware Gate:** The two preliminary demonstrations required before receiving a physical RC car (real-time overlay on real FPV video + working autonomous control in a matching FPV simulation).

---

## 2. Overall Description

### 2.1 System Architecture
```text
[FPV Video Source] ──▶ [Vision Module] ──▶ [Control Loop] ──▶ [Actuator / Sim Bridge]
   (Sim / RC Car)       (Lane Center)      (Wheel & Speed)       (RC Car / Simulator)
                              │                   │
                              ▼                   ▼
                      [Overlay Renderer]    [CSV Logger]
                              │                   │
                              ▼                   ▼
                  (Original & Overlay MP4)  (Commands CSV)
```

### 2.2 User Classes
- **Project Developers:** CS/Engineering students tuning vision parameters, control algorithms, and hardware bindings.
- **General Students (Non-CS):** Any student who wants to clone the repository, run the demo, or test the simulation with minimal technical setup (**KISS & Fun** principle).
- **Evaluators (Instructors / TAs):** Grading the hardware-gate deliverables, recorded race artifacts, and live 1-minute race performance.

### 2.3 Constraints & Assumptions
- **No Human in the Loop:** Once a race starts, all steering and speed decisions must be executed autonomously by the computer.
- **Dynamic Track Layouts:** The physical track layout may change between testing and live races; hardcoded path replay is strictly prohibited.
- **Forward-Only Motion:** Reverse driving is out of scope.
- **Hardware Availability:** Physical RC car testing begins only after passing the two preliminary hardware-gate requirements.

---

## 3. Functional Requirements

| ID | Requirement | Description |
| :--- | :--- | :--- |
| **FR-1** | **Video Feed Ingestion** | The system shall capture frames in real time from (a) a pre-recorded FPV video file, (b) the FPV simulator stream, and (c) the live physical RC car FPV feed. |
| **FR-2** | **Real-Time Lane-Center Detection** | For each incoming frame, the vision module shall detect the drivable lane boundaries and compute the lane center line ahead of the car. |
| **FR-3** | **Real-Time Control Loop** | Based on the detected lane center and curvature, the controller shall compute continuous `Wheel` (`0%`–`100%`) and `Speed` (`0%`–`100%`) commands without human input. |
| **FR-4** | **Visual Overlay Rendering** | The system shall render an overlay onto the video feed displaying: (1) the computed lane center line (e.g., in yellow), and (2) the live `Wheel` and `Speed` percentages. |
| **FR-5** | **Simulation Integration** | The system shall interface with an FPV car simulator whose camera perspective and control dynamics closely resemble the physical mini RC car, allowing full autonomous laps inside the simulator. |
| **FR-6** | **Physical RC Car Control** | The system shall transmit computed `Wheel` and `Speed` commands autonomously to the physical mini RC car via the provided control interface. |
| **FR-7** | **Complete Race Recording** | For every test and race run, the system shall automatically save three synchronized outputs: (1) the original unmodified video, (2) the overlay video, and (3) a CSV file containing `<time, frame, wheel, speed>` logged at the original video's frame rate. |

---

## 4. Non-Functional Requirements

| ID | Category | Requirement |
| :--- | :--- | :--- |
| **NFR-1** | **Real-Time Latency** | End-to-end processing (frame capture → vision → control command) must run fast enough to maintain stable steering at the source video's native frame rate (target: ≤ 33 ms per frame for 30 FPS). |
| **NFR-2** | **Minimum Passing Performance** | The car must complete at least **1 full lap in under 1 minute** without leaving the lane. |
| **NFR-3** | **Optimization Goal** | The control loop should dynamically adjust speed (faster on straights, slower on sharp turns) to maximize the number of clean laps completed within 1 minute. |
| **NFR-4** | **Track Generalization** | The vision and control pipeline must adapt to unseen track layouts and moderate lighting variations without code rewrites (configurable parameters only). |
| **NFR-5** | **Usability (KISS)** | Installation and demo execution must require minimal setup steps and be clearly documented so non-CS students can run the project effortlessly. |
| **NFR-6** | **Live Demo Reliability** | The system must start cleanly, recover gracefully from momentary frame drops, and include a safe stop command (e.g., keyboard kill switch) to halt the car immediately after a run ends. |

---

## 5. External Interface Requirements

### 5.1 Video Input Interface
- Supports standard video files (`.mp4`, `.avi`), local webcam/FPV receiver streams (via OpenCV), and simulator frame buffers.

### 5.2 Command Output Interface
- Standardized internal control message: `{ "wheel": float [0..100], "speed": float [0..100] }`.
- Translated by modular adapter classes (`SimController` and `RealCarController`) so the core vision and control loop remain identical between simulation and reality.

### 5.3 CSV Data Log Schema
Every recorded run produces a `.csv` file with one row per video frame at the original frame rate:

```csv
time,frame,wheel,speed
0.000,0,50.0,60.0
0.033,1,55.0,60.0
0.067,2,58.2,55.0
```

---

## 6. Verification & Acceptance Criteria

1. **Hardware Gate 1 (Real Video Overlay):** Given a real FPV video from the RC car, the system outputs a real-time overlay accurately marking the yellow center line and sensible `Wheel`/`Speed` commands.
2. **Hardware Gate 2 (Simulation Demo):** The autonomous controller completes multiple consecutive laps inside the matching FPV simulator without leaving the track.
3. **Race Data Integrity:** Every recorded run outputs a valid original video, overlay video, and CSV file whose row count matches the video frame count.
4. **Live Race Pass:** The physical RC car autonomously completes at least 1 full lap in under 1 minute during the TA/class demo without going off-track.