# Final Results & Conclusion

## 1. Framework Overview
- **Vision Pipeline:** [Briefly describe final lane-center detection method used]
- **Control Loop:** [Briefly describe final PID / controller parameters and speed-scaling logic]
- **Simulation Used:** [Name of simulator and how it was calibrated to the physical RC car]

## 2. Quantitative Results

| Environment | Track | Best Laps in 60s | Fastest Lap (s) | Off-Track Events | Avg Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Simulation** | Primary Track | — | — | — | — |
| **Simulation** | Unseen Track | — | — | — | — |
| **Physical RC Car** | TA / Class Track | — | — | — | — |

## 3. Recorded Race Artifacts
- **Original Video:** `recordings/[run_id]_original.mp4`
- **Overlay Video:** `recordings/[run_id]_overlay.mp4`
- **Command Log CSV:** `recordings/[run_id]_commands.csv` (`<time, frame, wheel, speed>`)
- **Live Class Demo Recording:** [Link or path to class demo video]

## 4. Key Takeaways & Lessons Learned
- **What Worked Well:** [e.g., Sim-to-real camera calibration, dynamic speed reduction on tight curves, real-time overlay debugging]
- **Challenges & Fixes:** [e.g., Lighting glare on the track mat, RC steering latency, tuning PID damping]
- **Future Improvements:** [e.g., Lookahead curvature prediction, adaptive auto-exposure, lightweight ML steering]