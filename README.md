# Ex4: The Amazing Race — Real-Time Autonomous Control of FPV RC Cars

**Course:** Introduction to Software Engineering (`130158`) — Ariel University  
**Author:** Mahasin Hamood (`@MahasinHa`)  
**Live Smartphone & Simulator Web App (GitHub Pages):** https://mahasinha.github.io/AmazingRace-Ex4/ (or open `web/index.html` locally in any phone/laptop browser)

## Live Classroom Multi-Angle Demo (To-Do #10 — 5 Laps in 60s)

[![Watch 60s Multi-Angle Autonomous Demo (Top-Down + Onboard FPV AI + Hands-Free Laptop)](docs/demo_multi_angle_preview.jpg)](results/demo_class_multi_angle_60s.mp4)

> **Watch Full Synchronized 60s Demo (`1280x720`, `30 FPS`, `9.8 MB`):** [results/demo_class_multi_angle_60s.mp4](results/demo_class_multi_angle_60s.mp4)  
> Synchronized 3-angle proof on Classroom Track `#1`: **Top-Down Track View** (car stays cleanly inside the lane for **5 full laps in 60 seconds**), **Onboard FPV AI Overlay** (`PyAV ~32 FPS`, `5–12 ms` PC lag, yellow middle line + green `Wheel`/`Speed` HUD), and **Hands-Free Laptop Live Control** (zero human-in-the-loop).

## 1. Problem Statement & Project Scope (To-Do #1)

Given a live First-Person View (FPV) video feed (`848x478` / `640x480` @ `25-30 FPS`) streamed either from the physical **Tech FPV WiFi Car (`WLtoys 6405`, RTSP `rtsp://172.16.11.1/live/ch00_1` + 16-byte UDP `172.16.11.1:23458` + PyAV zero-lag decoding)** or from recorded classroom FPV videos, this project delivers an **end-to-end, zero-human-in-the-loop autonomous racing framework** designed to maximize completed laps in **1 minute (60 seconds)** without leaving the track lane.

### Core Capabilities & KISS Design
1. **Dual-Polarity Real-Time Lane Center Detection (`88-120 FPS` on CPU, zero GPU/deep-learning bloat):**
   - **Track A (Printed Dark Asphalt Hairpin Mat):** Extracts white dashed middle-line strokes via morphological Top-Hat filtering while suppressing red/white outer curbs.
   - **Track B (Classroom White Poster/Foam Circuit `#1`):** Separates continuous solid black lane boundaries from discrete black center-line dashes via morphological Black-Hat + connected-component ray-casting, preventing horizon bleed into adjacent loop corridors or dark wooden classroom floors.
2. **Curvature-Adaptive Lookahead PID Controller:**
   - Outputs standardized commands: **`Wheel: 0..100%`** (`50%` = straight ahead, `>50%` = right, `<50%` = left; e.g., `55%` = slight right) and **`Speed: 0..100%`** (forward throttle only, dynamically braking into tight hairpins and accelerating on straights, plus a 4-frame track-loss emergency stop fail-safe).
3. **Closed-Loop 3D-Perspective FPV Simulator (`src/simulator.py` + `web/index.html`):**
   - Replicates both classroom tracks (`dark_mat` and `white_poster`) from the exact 4.5 cm camera height and `-14°` pitch using projective ground-plane homography and 1:76 Ackermann bicycle kinematics. The autonomous agent reads **only** raw rendered FPV pixels (`no ground-truth state cheating`).
4. **KISS Smartphone & Desktop Web Application (`web/index.html`):**
   - Single-file zero-install web application providing the live FPV simulator, 60-second Amazing Race mode, touch-friendly smartphone manual/AI cockpit, live `.mp4` / USB FPV camera overlay processor, PID auto-trainer, and 1-click `<time, frame, wheel, speed>` CSV exporter.
5. **V20 Real-Car Autonomous Racing Pilot (`drive_white_black_track.py`):**
   - Drives the physical Tech FPV WiFi Car directly with **PyAV (`av`) zero-lag H.264 RTSP decoding** (OpenCV fallback via `--cv2`), Pure-Pursuit dash chaining, symmetric Outside-In turn widening (`WIDE-L` / `WIDE-R`), fast center-unwinding anti-zigzag control, closed-loop optical corner-speed assist, and asynchronous synchronized recording (`original.mp4`, `overlay.mp4`, `commands.csv`), achieving **4.5 laps/min** on physical Classroom Track #1.

## 2. Repository Structure

```text
AmazingRace-Ex4/
├── README.md                              # Problem definition, scope, quickstart & framework results
├── index.html                             # GitHub Pages root redirect to web/index.html
├── requirements.txt                       # Minimal KISS dependencies (opencv-python, numpy, av)
├── main.py                                # Unified CLI (video, sim, train, live Wi-Fi car, web server)
├── drive_white_black_track.py             # V20 zero-lag PyAV RTSP + UDP autonomous racing pilot
├── car_calibration_v20_race.json          # Saved V20 race calibration (Kp, trim, throttle bytes)
├── docs/
│   ├── SRS.md                             # Software Requirements Specification (To-Do #2)
│   ├── Technical_Review_Simulations.md    # Technical review of related FPV simulators (To-Do #3)
│   ├── Training_Testing_and_Results.md    # Training mechanism, testing strategy & conclusions (To-Do #7-#11)
│   └── demo_multi_angle_preview.jpg       # Preview frame of the 60s multi-angle classroom demo
├── reference/
│   └── beginner_car_control.py            # Reference Tech FPV WiFi Car 16-byte UDP protocol
├── src/
│   ├── lane_detector.py                   # Dual-polarity ray-cast corridor & yellow middle-line overlay
│   ├── pid_controller.py                  # Lookahead curvature-adaptive PID + dead-man fail-safe
│   ├── simulator.py                       # 3D-perspective FPV camera & 1:76 RC bicycle physics engine
│   ├── video_pipeline.py                  # MP4 overlay renderer + <time,frame,wheel,speed> CSV logger
│   ├── trainer_benchmark.py               # Closed-loop hyperparameter optimizer & 60s race evaluator
│   └── hardware_bridge.py                 # Tech FPV WiFi Car 16-byte UDP (172.16.11.1:23458) + Zero-Lag RTSP
├── web/
│   └── index.html                         # Standalone Smartphone & Desktop Web App / FPV Simulator
├── tests/
│   └── test_framework.py                  # Automated unit & 60s closed-loop integration tests
└── results/
    ├── demo_class_multi_angle_60s.mp4     # Synchronized 3-angle 60s classroom demo (5 laps/min, To-Do #10)
    ├── races/                             # Curated clean physical-car races (original/overlay/csv each)
    │   ├── race_20261225_082135/          # Verified 4.5 laps/min physical Track #1 run
    │   ├── race_20261225_083230/          # V20 anti-zigzag continuous run (92.3s, 70.5% mean speed)
    │   └── race_20261227_183716/          # Extended endurance autonomous run (135.0s, 3,373 frames)
    ├── race_real_4_overlay.mp4            # Processed classroom FPV video with yellow line & HUD
    ├── race_real_4_commands.csv           # Recorded <time,frame,wheel,speed> on classroom 4.mp4
    ├── race_sim_dark_60s_commands.csv     # 60s autonomous race telemetry on Dark Asphalt Mat
    ├── race_sim_white_60s_commands.csv    # 60s autonomous race telemetry on White Poster Track
    ├── training_history.csv               # Hyperparameter calibration sweep metrics
    └── benchmark_summary.json             # Complete verified benchmark report
```

## 3. Quickstart (Windows / PyCharm / macOS / Linux)

```bash
# 1. Install minimal dependencies (OpenCV + NumPy + optional PyAV for zero-lag RTSP)
pip install -r requirements.txt

# 2. Process any real RC car FPV video -> Overlay MP4 + CSV (<time, frame, wheel, speed>)
python main.py --mode video --input 4.mp4 --out-video results/overlay.mp4 --out-csv results/commands.csv

# 3. Run a 60-second autonomous FPV simulation race
python main.py --mode sim --track dark_mat --duration 60

# 4. Run closed-loop hyperparameter training sweep
python main.py --mode train

# 5. Launch the Smartphone / Browser Web App locally on http://localhost:8080
python main.py --mode web --web-port 8080

# 6. Live autonomous driving on the Tech FPV WiFi Car (connect Wi-Fi to car AP -> 172.16.11.1:23458 + RTSP)
python main.py --mode live
# (or directly: python drive_white_black_track.py)

# 7. Run all automated unit & 60s lap integration tests
python -m unittest discover -s tests -p "test_*.py" -v
```

## 4. Summary of Verified Framework Results (To-Do #9 & #11)

| Benchmark Scenario | Track Polarity | Frames | Source FPS | Throughput | Laps / Confidence | Off-Track | Mean Speed |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| **60s Sim Race (Track A Dark Mat)** | `dark_road` | 1,500 | 25.00 | Real-time+ | **3.13 Laps** (`19.2s/lap`) | **0 frames** | 78.9% |
| **60s Sim Race (Track B White Poster)** | `light_road` | 1,500 | 25.00 | Real-time+ | **3.23 Laps** (`18.6s/lap`) | **0 frames** | 76.5% |
| **Real Classroom FPV `4.mp4`** | `light_road` | 818 | 25.04 | **88.7 FPS** | **98.1% Conf** | N/A (Recorded) | 73.7% |
| **Real Classroom FPV `5.mp4`** | `light_road` | 1,501 | 25.02 | **119.8 FPS** | **96.7% Conf** | N/A (Recorded) | 69.7% |
| **Real Classroom FPV `6.mp4`** | `light_road` | 595 | 25.07 | **120.7 FPS** | **98.4% Conf** | N/A (Recorded) | 69.4% |
| **Real Classroom FPV `7.mp4`** | `light_road` | 899 | 25.06 | **117.4 FPS** | **99.4% Conf** | N/A (Recorded) | 70.5% |
| **Real Classroom FPV `8.mp4`** | `light_road` | 1,455 | 24.98 | **120.5 FPS** | **99.2% Conf** | N/A (Recorded) | 66.1% |

### Real Physical Car Autonomous Runs (Classroom White Track #1 — V20 Zero-Lag Pilot)

| Recorded Race Folder (`results/races/`) | Frames | Duration | Effective FPS | Moving | Mean Speed | Steering Flips | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`demo_class_multi_angle_60s.mp4`** | 1,800 | 60.0s | 30.0 | **100%** | Live HUD | N/A | **5 Laps / 60s** — Synchronized Top-Down + Onboard AI + Hands-Free Laptop Demo |
| **`race_20261225_082135`** | 1,787 | 71.5s | 25.0 | **100%** | 66.0% | 50 | **4.5 Laps / 60s** (verified physical run) |
| **`race_20261225_083230`** | 2,306 | 92.3s | 25.0 | **100%** | **70.5%** | **25** | V20 Anti-Zigzag continuous run (50% fewer flips) |
| **`race_20261227_183716`** | 3,373 | 135.0s | 25.0 | 99% | 69.0% | 74 | Extended 2m+ endurance autonomous run |
