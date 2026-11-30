# Software Requirements Specification (SRS)
## Ex4: The Amazing Race — Real-Time Autonomous Control of Mini RC Cars

| Attribute | Details |
| :--- | :--- |
| **Project Name** | The Amazing Race (Autonomous FPV RC Car) |
| **Course / Assignment** | I2SE – Exercise 4 |
| **Document Version** | 1.0 |
| **Status** | Draft |

---

## 1. Introduction

### 1.1 Purpose
This document defines the software requirements for an end-to-end real-time autonomous driving system designed for a mini First-Person View (FPV) RC car. It serves as the baseline technical specification for system development, simulation validation, physical testing, and the final live in-class demonstration.

### 1.2 Scope
The software system ingests a live FPV video feed sourced from either an FPV car simulator or a physical mini RC car. The pipeline detects the track centerline in real time, calculates autonomous steering and throttle control outputs without human intervention, actuates the vehicle, renders a visual live telemetry overlay, and logs synchronized video feeds alongside CSV telemetry.

Additionally, the system provides a lightweight, web-based smartphone interface constructed according to the Keep It Simple, Stupid (KISS) principle to remain accessible and intuitive for non-computer-science users. The primary success criterion is completing at least one valid track lap in under 1 minute without leaving the designated lane. The optimization objective focuses on maximizing the total number of valid laps completed within a continuous 1-minute window.

### 1.3 Definitions and Acronyms
* **FPV:** First-Person View (the onboard video feed captured from the perspective of the RC car).
* **KISS:** Keep It Simple, Stupid (a design paradigm prioritizing simplicity and minimal interface complexity).
* **Lane / Track:** The bounded driving area marked with a defined centerline that the autonomous vehicle must navigate without boundary violations.
* **Wheel:** The directional steering control signal output by the host system (expressed on a percentage scale, e.g., $50\%$ for straight, $>50\%$ for right steer, $<50\%$ for left steer).
* **Speed:** The forward throttle control signal output by the host system (expressed on a percentage scale; reverse drive is unrequired).
* **SRS:** Software Requirements Specification.

---

## 2. Overall Description

### 2.1 Product Perspective
The architecture follows a modular, real-time closed-loop control pattern where input video sources and output actuation interfaces are abstracted behind unified APIs. This structural separation allows the computer vision and autonomous control engine to execute without modification across three operating environments:

1. **Offline FPV Video Files:** Used for early computer vision algorithm design and overlay rendering verification.
2. **Physics/Visual FPV Simulator:** Used for closed-loop control system validation and latency tuning prior to physical hardware deployment.
3. **Physical Mini RC Car:** Used for live track calibration, operational benchmarking, and competitive racing.

### 2.2 User Classes and Characteristics
* **General / Non-CS Students:** End users who interact strictly with the mobile web interface to initiate runs, monitor operational status/telemetry, trigger emergency stops, and view live video feeds without requiring access to a command-line interface.
* **Developers / TA Evaluators:** Technical users responsible for adjusting visual/control hyper-parameters, executing hardware calibration procedures, validating simulator benchmarks, analyzing logged telemetry (CSV and MP4 artifacts), and scoring live race runs.

### 2.3 Operating Environment
* **Control Host:** A local workstation or laptop responsible for running the computer vision pipeline, closed-loop control algorithms, telemetry loggers, and local web host.
* **Vehicle Hardware:** A mini FPV RC car equipped with a wireless camera module and an onboard receiver interface to accept control commands from the host system.
* **Simulation Environment:** A dedicated computer vision/physics simulation platform capable of capturing vehicle kinematics and reproducing the exact visual parameters of the physical FPV camera feed.
* **Client Interface:** Standard mobile web browsers operating on modern smartphones connected to the host PC via a local wireless network.

### 2.4 Design and Implementation Constraints
* **Full Autonomy:** Manual human steering or throttle overrides during an official evaluation run are strictly prohibited. The control host must operate fully autonomously once initiated.
* **Hardware Milestone Gating:** Access to physical RC hardware requires successful sign-off on two sequential preliminary milestones:
  1. Real-time centerline detection and control visual overlay on pre-recorded FPV video.
  2. Closed-loop autonomous driving completion within a designated simulation environment.
* **Forward-Only Control Space:** The control actuation domain is constrained strictly to positive forward Speed and bidirectional Wheel parameters (no reverse driving).
* **Track Layout Variability:** System logic cannot rely on hardcoded track geometry, as track configurations may change between testing sessions and final evaluation.

### 2.5 Assumptions and Dependencies
* **Track Visual Characteristics:** The driving surface consists of a dark matte background (e.g., black) featuring a high-contrast white dashed or solid centerline, occasionally accompanied by minor ambient surface markings.
* **Lighting and Glare Conditions:** Indoor illumination is assumed to be stable, though the vision pipeline must demonstrate resilience against localized overhead light reflections and floor glare.
* **Camera Mounting Geometry:** The onboard FPV camera maintains a static position, fixed tilt angle, and uniform field-of-view (FOV) relative to the vehicle chassis.
* **Network Connectivity:** A low-latency Wi-Fi communication link is available to connect the physical car, host PC, and smartphone client.

---

## 3. Functional Requirements

### 3.1 Computer Vision & Real-Time Overlay
* **FR-1.1 Real-Time Centerline Detection:** Given a continuous FPV video input, the system shall process frames and compute the mathematical trajectory of the track centerline in real time.
* **FR-1.2 Visual Overlay Rendering:** The system shall generate a real-time visual graphical overlay onto the video stream containing:
  * The detected centerline trajectory highlighted visually (e.g., rendered in yellow).
  * Graphical visual indicators representing calculated control outputs, specifically steering direction/magnitude (**Wheel**) and forward power (**Speed**).
* **FR-1.3 Offline Video Processing:** The system shall process offline pre-recorded FPV video files, running full perception and overlay logic for verification, visual debugging, and benchmarking.

### 3.2 Autonomous Control Loop
* **FR-2.1 Closed-Loop Autonomous Driving:** Utilizing the detected centerline position relative to the vehicle's perspective, the system shall continuously calculate and transmit Wheel and Speed adjustments to keep the car within lane boundaries without human intervention.
* **FR-2.2 Minimum Lap Completion:** The autonomous control algorithm shall successfully complete at least one full lap of a designated track layout in under 60 seconds without crossing outer lane boundaries.
* **FR-2.3 Lap Maximization:** The control loop shall dynamically adjust speed relative to curvature (e.g., lowering speed entering tight turns based on lookahead distance) to maximize total valid laps completed within a 60-second window.
* **FR-2.4 Track Adaptability:** The perception and control logic shall adapt automatically to unannounced modifications in track layout without requiring manual track geometry re-configurations.

### 3.3 Simulation Environment
* **FR-3.1 Technical Review:** The project documentation shall incorporate a technical evaluation comparing candidate open-source or custom FPV simulation platforms based on visual accuracy, API latency, and physics fidelity.
* **FR-3.2 Realistic Simulation Setup:** The project shall configure a virtual driving environment that replicates the target RC car's camera perspective, field of view, lighting dynamics, and steering responsiveness.
* **FR-3.3 Simulation Control Demonstration:** The control loop shall achieve continuous lap completion in the simulator environment as a prerequisite gate before hardware deployment.

### 3.4 Vehicle Calibration Module
* **FR-4.1 Actuator Characterization:** The system shall provide an interactive calibration tool to quantify and adjust physical vehicle response characteristics, accounting for mechanical steering bias (trim), motor deadzones, and dynamic turning radii under varying power levels.
* **FR-4.2 Calibration Profiles:** The system shall support saving and loading hardware calibration profiles to maintain consistent performance across varying battery charge levels or different physical vehicle units.

### 3.5 Data & Video Recording
* **FR-5.1 Synchronized Race Logging:** For each active driving session, the system shall automatically generate three synchronized output artifacts:
  1. The raw, unmodified FPV video stream (`.mp4`/`.avi`).
  2. The processed FPV video stream featuring rendered centerline and telemetry overlays (`.mp4`/`.avi`).
  3. A structured telemetry data file (`.csv`) containing columns `<timestamp, frame_index, wheel, speed>` captured at the native camera frame rate.

### 3.6 Web-Based Smartphone Application (KISS Interface)
* **FR-6.1 Simple Web UI:** The host system shall execute a responsive, lightweight web application accessible via mobile browsers without requiring native application installation.
* **FR-6.2 Core Controls:** The user interface shall provide non-technical users with clear controls to start/stop autonomous runs, trigger an immediate emergency stop, view the live video overlay, monitor current lap metrics, and adjust basic calibration settings.

### 3.7 Training, Benchmarking & Testing Framework
* **FR-7.1 Training & Benchmarking Mechanism:** The system shall establish automated metrics (including cross-track error, frame-processing frequency in FPS, and boundary violation counts) to evaluate system performance identically across simulation and physical video data.
* **FR-7.2 Testing Strategy:** The codebase shall include an automated testing suite comprising unit tests for core vision and control modules, simulation integration tests, and structured procedures for physical track deployment.

---

## 4. Non-Functional Requirements
* **NFR-1 Real-Time Performance:** Total end-to-end processing latency—from video frame capture to control command receipt by the vehicle—shall not exceed the duration of a single video frame (maintaining processing throughput equal to or greater than the native camera FPS) to prevent control instability.
* **NFR-2 Live Demo Reliability:** The autonomous execution engine must gracefully tolerate temporary camera noise, single-frame drops, or transient line occlusions without causing erratic steering behavior, and must provide an instantaneous single-tap manual emergency stop mechanism.
* **NFR-3 Usability & Accessibility (KISS):** Software user interfaces, configuration files, and repository setup instructions must remain clear and usable for non-computer-science operators.
* **NFR-4 Modularity:** The software pipeline must allow swapping execution modes (Offline Video processing, Simulation control, or Physical Vehicle driving) purely through configuration flag updates without modifying core vision or control code modules.

---

## 5. Stretch Goals / Optional Enhancements
* **SG-1 Track Layout Recording & Drift-Corrected Optimization:** Construct an internal map of the track layout during initial laps and leverage the stored geometry in subsequent laps to optimize racing lines, while maintaining active computer vision validation to prevent drift.
* **SG-2 Historical Layout Estimation:** Analyze previous race telemetry and visual logs to pre-estimate track layout profiles, enabling aggressive throttle mapping on the initial lap.
* **SG-3 Surface Anomaly / Obstacle Heatmap:** Detect track anomalies (e.g., surface bumps or physical obstacles) via visual processing and log their spatial coordinates to construct a visual surface heatmap.

---

## 6. Project Deliverables & Verification Milestones

| Milestone | Gate / Deliverable | Verification Criteria |
| :--- | :--- | :--- |
| **M1** | **Repository, README & SRS** | Public repository published containing system architectural design, project scope, comprehensive SRS documentation, and simulator evaluation review. |
| **M2** | **Preliminary Gate 1 (Vision & Overlay)** | Verified execution of real-time centerline identification (yellow graphic) alongside visual Wheel/Speed indicator overlays on pre-recorded physical FPV video. |
| **M3** | **Preliminary Gate 2 (Simulation)** | Autonomous closed-loop control algorithm successfully completes continuous laps within the simulated environment. Unlocks physical vehicle access. |
| **M4** | **Calibration, Web App & Logging** | Physical vehicle response calibrated; mobile web app operational; automated generation of synchronized raw video, overlay video, and CSV telemetry verified. |
| **M5** | **Final Races, Demo & Conclusion** | Execution of recorded race runs, live demonstration achieving $\ge 1$ valid lap under 60 seconds (maximizing total laps), and submission of the final analytical report. |