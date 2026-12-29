# Training Mechanism, Testing Strategy, Demo Guide & Framework Results

## 1. Training Mechanism & Benchmark Definition (To-Do #7)

Rather than training a black-box neural network that overfits to one room's lighting and fails when the track changes (Guideline #1), our framework uses **Physics-Grounded Closed-Loop Coordinate-Ascent Calibration** (`src/trainer_benchmark.py`):

### Benchmark Objective Function
Each candidate parameter vector $\theta = (K_p, K_d, V_{\text{base}}, V_{\text{corner}})$ is evaluated over a full **60-second closed-loop pixel-only race** (`1,500 frames @ 25 FPS`) using the composite racing score:

$$\text{Score}(\theta) = 100 \cdot L_{\text{progress}} - 1.1 \cdot \overline{\text{CTE}}_{\text{px}} - 2.5 \cdot \max(0, \text{CTE}_{\max} - 65) - 25 \cdot N_{\text{off-track}} - 4.5 \cdot \overline{|\Delta \text{Wheel}|}$$

### Verified 60-Second Training Sweep Results (`results/training_history.csv`)

| Candidate Profile | $K_p$ | $K_d$ | Base Speed | Corner Min | Completed Laps (60s) | Mean CTE (px) | Off-Track Frames | Wheel Jitter | Benchmark Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline Conservative | 0.65 | 0.15 | 54% | 32% | 1 (`1.75`) | 31.62 | 0 | 1.66% | 99.05 |
| High-Speed No-Braking | 0.55 | 0.08 | 92% | 86% | 3 (`3.22`) | 33.61 | **47** (Fail) | 1.74% | -987.15 |
| Balanced PID v1 | 0.78 | 0.20 | 72% | 36% | 2 (`2.33`) | 21.40 | 0 | 2.40% | 167.97 |
| Curvature-Adaptive v2 | 0.96 | 0.22 | 84% | 42% | 2 (`2.87`) | 16.06 | 0 | 3.44% | 253.69 |
| **High-Gain Racing Optimal (Selected)** | **1.45** | **0.04** | **88%** | **52%** | **3 (`3.13`)** | **16.70** | **0** | **4.37%** | **262.22** |

**Key Finding:** Removing curvature-based corner braking (`High-Speed No-Braking`) causes 47 off-track frames on hairpin apexes despite high top speed, whereas pairing high proportional steering responsiveness (`Kp = 1.45`) with automatic corner throttling (`88% -> 52%`) completes **3+ full loops per minute** with **zero lane violations**.

## 2. Multi-Layer Testing Strategy (To-Do #8)

Implemented in `tests/test_framework.py` (`python -m unittest discover -s tests -v`):
1. **Unit Test — Dual-Polarity Surface Classification:** Verifies automatic recognition of `dark_road` (Track A mat) and `light_road` (Track B white poster) with `>50%` confidence on initial frames.
2. **Unit Test — Steering Sign & Ex4 Scale Convention:** Confirms positive right-hand lane offset yields `Wheel > 50%` (matching the PDF specification where `55%` is slightly right of straight `50%`) and `Speed in (0, 100]%`.
3. **Unit Test — Track-Loss Fail-Safe Watchdog:** Feeds blank/occluded frames (`confidence = 0`) and verifies `Speed` drops automatically to `0%` within 4 frames.
4. **Unit Test — Overlay Visual Integrity:** Confirms `draw_fpv_overlay()` preserves exact frame resolution while rendering the yellow trajectory and HUD.
5. **Unit Test — Hardware Actuator Clamping & Emergency Stop:** Validates out-of-range clamping (`130 -> 100`, `-15 -> 0`) and `W:50,S:0` kill-switch output.
6. **Closed-Loop System Integration Test (60s Endurance Race):** Runs 1,500 frames of pixel-only autonomous driving and asserts `laps_completed >= 1`, `off_track_frames == 0`, and valid 1,501-row CSV generation (`time,frame,wheel,speed`).
7. **Unit Test — Tech FPV Car 16-Byte UDP Protocol & XOR Checksum:** Validates byte-for-byte compatibility with `naomital/my-car-control` (idle packet `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99` and dynamic `packet[14] = packet[9] ^ packet[10] ^ packet[11]`).

## 3. Live In-Class Demo Playbook (To-Do #10)

1. **Smartphone / Web Demo (30 seconds):** Open `web/index.html` (or GitHub Pages link) on phone and projector -> tap **Start 60s Amazing Race** -> switch live between Track A (Dark Mat) and Track B (White Poster) -> demonstrate **Emergency Stop** and **1-Click CSV Export**.
2. **Real FPV Video Proof (30 seconds):** Open Tab 2 (*Real Video Overlay*) or run `python main.py --mode video --input 4.mp4` -> play `results/race_real_4_overlay.mp4` alongside `results/race_real_4_commands.csv`.
3. **Physical Tech FPV WiFi Car Autonomous Run (60 seconds):**
   - Connect laptop Wi-Fi to the car's AP (`172.16.11.1`) and place the car on physical Classroom Track #1.
   - Run `python main.py --mode live` (or `python drive_white_black_track.py`), which automatically loads `car_calibration_v20_race.json` and opens the **PyAV zero-lag RTSP feed** (`rtsp://172.16.11.1/live/ch00_1`).
   - Live demo hotkeys: `SPACE` / `X` (Arm / Emergency Stop), `R` (Start/Stop async recording of `original.mp4`, `overlay.mp4`, and `commands.csv`), `1` / `2` / `3` (Race / Turbo / Safe gears), `+` / `-` (straight/hairpin speed byte), `[` / `]` (steering trim), `T` (cycle RTSP transport), `Z` (flush stream), `Q` / `ESC` (quit & stop motors).
4. **Recorded Multi-Angle Classroom Demo Proof:** See `results/demo_class_multi_angle_60s.mp4` (`60.0s`, `1280x720 @ 30 FPS`, `9.8 MB`), synchronizing the Top-Down Track #1 view, Onboard FPV AI overlay (`~32 FPS`, `5–12 ms` PC lag), and Hands-Free Laptop Live Control completing **5 full laps in 1 minute** with zero human intervention.

## 4. Conclusions & Framework Results (To-Do #11)

- **Generalization Across Changing Tracks:** Testing on 5 real classroom FPV videos (`5,268` frames across `4.mp4`–`8.mp4`) revealed that classroom tracks can switch between dark printed mats and large white poster sheets where naive brightness thresholding crosses inner loop walls. Separating continuous boundary walls from discrete center-line dashes via bottom-up corridor ray-casting achieved **96.7%–99.4% detection confidence** across all 5 real videos.
- **Real-Time Headroom:** Pure NumPy/OpenCV morphological ray-casting runs at **88.7–120.7 FPS** on CPU (`~4.5x` faster than the 25 FPS camera rate), leaving ample latency margin for wireless RC actuation while keeping installation simple (`KISS`) for any student.
- **Real-Car Autonomous Performance:** Completed **5 full laps in 60 seconds** in the synchronized multi-angle classroom demo (`results/demo_class_multi_angle_60s.mp4`, `1,800` frames @ `30 FPS`, `~32 FPS` onboard PyAV AI, `5–12 ms` PC lag, hands-free laptop control) and **4.5 laps/min** in the earlier recorded run (`results/races/race_20261225_082135/`, `1,787` frames, `100%` moving), alongside smoother V20 anti-zigzag (`results/races/race_20261225_083230/`, `92.3s`, `70.5%` mean speed, steering flips reduced from `50` to `25`) and extended endurance (`results/races/race_20261227_183716/`, `135.0s`, `3,373` frames) runs — each saved cleanly with synchronized `original.mp4`, `overlay.mp4`, and `commands.csv`.
- **Key Latency & Control Engineering Lessons:** Replacing buffered OpenCV FFmpeg RTSP capture with single-threaded slice-decoded **PyAV (`LOW_DELAY | OUTPUT_CORRUPT`)** plus the Windows 1 ms multimedia timer (`timeBeginPeriod(1)`) eliminated H.264 stream lag (`5–16 ms` PC processing lag); combining **Pure-Pursuit dash chaining**, symmetric **Outside-In turn widening (`WIDE-L` / `WIDE-R`)**, **fast center-unwinding** (anti-zigzag), and **closed-loop optical corner-speed assist** solved tight hairpin apex clipping and straight-line oscillation without deep learning.
