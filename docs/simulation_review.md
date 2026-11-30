# Technical Review: FPV Autonomous Driving Simulations

## 1. Objective & Evaluation Criteria

Before testing on the physical mini RC car, we need an FPV (First-Person View) simulation environment to develop, tune, and validate our real-time lane-center detection and control loop.

To match the physical setup and project goals, each simulation candidate is evaluated against five criteria:
1. **Visual Fidelity to Mini RC FPV:** Does it support a low-mounted, wide-angle FPV camera looking at a flat printed track mat (dashed white/yellow lines, red-and-white curbs)?
2. **Control Compatibility:** Does it accept continuous steering (`Wheel: 0%–100%`) and forward throttle (`Speed: 0%–100%`) commands in real time from Python?
3. **Track Customizability:** Can we easily swap or modify track layouts to test generalization?
4. **Setup Simplicity (KISS):** Can a non-CS student install and run it in a few minutes without complex dependencies?
5. **Hardware Footprint:** Does it run smoothly at 30+ FPS on a standard laptop (Windows/macOS) without a dedicated GPU?

---

## 2. Candidate Simulations Reviewed

### 2.1 Donkey Car Simulator (`gym-donkeycar` / Unity)
- **Overview:** An open-source Unity-based simulator built specifically for 1/16-scale autonomous RC cars, with a Python Gymnasium wrapper.
- **Strengths:** Native low-angle FPV camera, realistic miniature RC steering/throttle physics, built-in road tracks with lane markings, and an active autonomous RC community.
- **Limitations:** Requires downloading a large pre-compiled Unity binary; occasional OS/port configuration quirks and higher CPU/GPU usage on older laptops.

### 2.2 CARLA / AirSim (Unreal Engine)
- **Overview:** High-fidelity, photorealistic urban driving simulators used in full-scale autonomous vehicle research.
- **Strengths:** Rich sensor suites, accurate physics, and comprehensive Python APIs.
- **Limitations:** Massive download size (10+ GB), requires a dedicated high-end GPU, and simulates full-scale city streets rather than a mini RC car on a tabletop track mat. Fails the KISS requirement.

### 2.3 Gazebo / Webots (ROS-Based Robotics Simulators)
- **Overview:** Standard 3D robotics simulators widely used in university robotics courses.
- **Strengths:** Accurate rigid-body physics, customizable URDF car models, and realistic camera plugins.
- **Limitations:** Heavy installation footprint (especially with ROS/ROS2), steep learning curve for non-CS students, and significant overhead to build custom track mats.

### 2.4 OpenAI Gymnasium (`CarRacing-v3`) & PyBullet
- **Overview:** Lightweight Python-native simulation libraries.
- **Strengths:** Pure `pip install`, fast execution, zero heavy external binaries.
- **Limitations:** `CarRacing-v3` only provides a top-down bird's-eye view (not FPV), making it unsuitable for our FPV vision pipeline. PyBullet supports 3D FPV cameras but requires manual 3D scene/texture setup and extra work to match realistic camera distortion.

### 2.5 Custom Lightweight 3D FPV Simulator (Python / OpenGL or Browser WebGL)
- **Overview:** A purpose-built lightweight 3D simulator (e.g., using Python with `Ursina`/`Panda3D`/`Pygame+OpenGL` or a lightweight WebGL scene) that projects the actual racing mat image onto a 3D ground plane with a virtual FPV camera positioned at the exact height and pitch of the mini RC car.
- **Strengths:**
  - **Closest visual match:** Can use the *exact* track mat layout, lane colors, and red/white curbs seen in real FPV footage.
  - **Exact control interface:** Natively accepts `Wheel (0%–100%)` and `Speed (0%–100%)` with tunable turning radius, latency, and inertia to mirror the physical car.
  - **KISS & Cross-Platform:** Minimal dependencies, runs smoothly at 30–60 FPS on any laptop, and allows swapping track textures in seconds.
- **Limitations:** Simplified 2D-plane bicycle-model physics (no suspension or complex tire slip), though this is sufficient for a flat indoor track mat.

---

## 3. Comparison Matrix

| Simulator | FPV Match to Mini RC | Python Control API | Track Customization | Setup Simplicity (KISS) | Laptop Friendly |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Donkey Car Sim (Unity)** | High | High | Medium | Medium | Medium |
| **CARLA / AirSim** | Low (Full-size roads) | High | Low | Low | Low (Needs GPU) |
| **Gazebo / Webots** | Medium | Medium (ROS) | Medium | Low | Medium |
| **Gymnasium `CarRacing`** | None (Top-down) | High | Low | High | High |
| **Custom 3D FPV Sim** | **Very High** | **Very High** | **Very High** | **High** | **High** |

---

## 4. Conclusion & Recommendation

- **Primary Recommendation — Custom Lightweight 3D FPV Simulator:** Constructing a lightweight 3D FPV simulator textured with our actual track mat (and interchangeable alternate track layouts) offers the closest visual and control match to the physical mini RC car while keeping installation effortless for any student (**KISS and fun**).
- **Strongest Off-the-Shelf Alternative — Donkey Car Simulator (`gym-donkeycar`):** If an off-the-shelf 3D engine with built-in physics is preferred, Donkey Car Simulator is the best pre-built option because it was specifically designed for small-scale FPV RC racing.

In **Step 4**, we will implement our chosen simulation environment and calibrate its camera height, field of view (FOV), and steering response against real FPV video from the RC car.