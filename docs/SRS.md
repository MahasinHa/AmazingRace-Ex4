# Software Requirements Specification (SRS)
**Project:** Ex4 — The Amazing Race: Real-Time Autonomous Control of FPV RC Cars  
**Course:** Introduction to Software Engineering (`130158`), Ariel University  

## 1. Introduction & Purpose
This SRS defines the functional, non-functional, interface, and safety requirements for an end-to-end autonomous driving system controlling a 1:76 scale FPV mini RC car around indoor racing tracks without human intervention. The minimal passing criterion is completing at least **1 full loop in under 60 seconds** without leaving the lane; the optimization goal is maximizing total completed loops in 60 seconds while maintaining a KISS setup usable by any student via CLI or a web-based smartphone application.

## 2. System Overview & Architecture
The framework follows a clean 4-stage real-time pipeline:
1. **Perception Stage (`DualPolarityLaneDetector`):** Crops the lower road ROI (`54%–97%` image height), automatically classifies road surface polarity (`dark_road` asphalt mat vs. `light_road` white lecture-hall poster track), separates solid lane walls from dashed center-line markers, and fits a temporally smoothed quadratic trajectory `x(y) = a*y^2 + b*y + c`.
2. **Control Stage (`LookaheadPIDController`):** Computes weighted multi-point lookahead lateral error and heading slope error, converting them via an anti-windup PID law + curvature speed scheduler into `[Wheel %, Speed %]`.
3. **Actuation / Simulation Stage (`RCCarHardwareBridge` / `drive_white_black_track.py` / `FPVTrackSimulator`):** Dispatches standardized `[Wheel 0..100%, Speed 0..100%]` commands either to the physical **Tech FPV WiFi Car (`WLtoys 6405`)** via its 16-byte XOR-checksum UDP protocol (`172.16.11.1:23458`, 20 Hz heartbeat) paired with a **PyAV zero-lag H.264 RTSP reader** (`rtsp://172.16.11.1/live/ch00_1`, `LOW_DELAY` decoding with OpenCV fallback), or to the projective 3D-perspective FPV simulator.
4. **Telemetry & Presentation Stage (`video_pipeline.py` / `web/index.html`):** Renders the yellow middle-line curve and green `Wheel: XX%` / `Speed: XX%` HUD onto the video stream and logs `<time, frame, wheel, speed>` CSV records.

## 3. Functional Requirements (FR)

| ID | Requirement Title | Specification & Acceptance Criterion |
| :--- | :--- | :--- |
| **FR-01** | **FPV Video Ingestion** | Ingest frames from recorded `.mp4` files, Tech FPV WiFi Car RTSP streams (`PyAV` zero-lag / OpenCV fallback), USB UVC cameras (`cv2.VideoCapture`), or browser `<video>` / `getUserMedia` streams. |
| **FR-02** | **Track Polarity Adaptation** | Automatically adapt between dark-asphalt mats (white dashed center line + red/white curbs) and white foam/poster tracks (black dashed center line + black solid walls) with zero manual threshold editing. |
| **FR-03** | **Middle-Line Overlay** | Compute and draw a continuous yellow polyline (`BGR (0,255,255)`) marking the detected lane middle line in real time on every frame. |
| **FR-04** | **Wheel & Speed Control Convention** | Compute integer `Wheel` in `[0, 100]%` (`50%` = straight forward, `>50%` = right, `<50%` = left) and `Speed` in `[0, 100]%` (`0%` = stop, no reverse needed) and render both in green HUD text. |
| **FR-05** | **Synchronized Race Recording** | Record (a) Original Video, (b) Yellow-Overlay Video, and (c) CSV file with exact columns `time,frame,wheel,speed` at the source video frame rate. |
| **FR-06** | **Closed-Loop FPV Simulation** | Provide an FPV track simulator matching physical camera perspective and 0–100% control dynamics where the autonomous loop drives using rendered pixels only. |
| **FR-07** | **Autonomous Hardware Bridge** | Transmit real-time 16-byte XOR-checksum UDP packets (`172.16.11.1:23458`) to the Tech FPV WiFi Car without human-in-the-loop intervention, including an automatic neutral/stop fail-safe (`0x80, 0x80` = `Wheel: 50%, Speed: 0%`) upon track loss or exit. |
| **FR-08** | **KISS Smartphone Web App** | Provide a zero-install mobile-friendly web application allowing students to run the simulator, inspect real FPV videos, monitor telemetry, and trigger Emergency Stop from a phone browser. |

## 4. Non-Functional Requirements (NFR)

| ID | Category | Target Metric | Verified Achievement |
| :--- | :--- | :--- | :--- |
| **NFR-01** | **Real-Time Latency** | `>= 25 FPS` (`<= 40 ms` per frame) on standard laptop CPU | **`88.7 - 120.7 FPS`** offline (`8.3 - 11.3 ms/frame`); **`25 - 36 FPS`** live PyAV RTSP (`5 - 16 ms` PC lag) |
| **NFR-02** | **Lap Completion Speed** | `>= 1` full loop in `< 60 seconds` with `0` off-track violations | **`3.13 - 3.23` loops in `60.0s`** (simulator, `0` off-track) & **`4.5 - 5.0` loops in `60.0s`** on physical Classroom Track #1 (`race_20261225_082135` & `demo_class_multi_angle_60s.mp4`) |
| **NFR-03** | **KISS Portability** | Minimal pip packages, no CUDA/Docker/Unity installation required | Only `opencv-python`, `numpy`, and optional `av` (`PyAV` zero-lag RTSP) + zero-install HTML5 web app |
| **NFR-04** | **Safety & Watchdog** | Cut throttle to `0%` within `< 200 ms` of lost video or zero confidence | 4-frame confidence watchdog + hardware `close()` auto-zero |
| **NFR-05** | **Modularity & Testability** | Decoupled OOP classes with automated `unittest` suite | **7 automated unit & 60s closed-loop tests passing (`100%`)** |
