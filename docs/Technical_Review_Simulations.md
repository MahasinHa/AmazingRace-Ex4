# Technical Review of Related FPV Autonomous Car Simulations (To-Do #3 & #4)

## 1. Evaluation Criteria for Ex4
To satisfy Guideline 2b and To-Do #3–#4, an optimal simulation for this assignment must:
1. **Match the Physical FPV Visual Domain:** Replicate a low-mounted (`~4.5 cm` height), downward-pitched (`~-14°`), wide-FOV analog camera driving over indoor tabletop/floor mats (`Dark Asphalt S-Hairpin Mat` and `White Lecture-Hall Poster Track #1`), including background classroom clutter above the horizon.
2. **Match the RC Mini-Car Control Space:** Accept normalized steering (`Wheel: 0..100%`, `50%` center) and forward-only throttle (`Speed: 0..100%`) governing compact 1:76 Ackermann steering kinematics.
3. **Honor the KISS & Smartphone Principle:** Run smoothly on any student laptop and smartphone browser without multi-gigabyte game engines, dedicated GPUs, or complex ROS/Docker setups.

## 2. Comparative Technical Review of Existing Platforms

| Simulation Framework | Rendering & Physics Engine | Visual & Kinematic Match to 1:76 Classroom RC Car | Setup Complexity (KISS & Web Suitability) | Verdict for Ex4 |
| :--- | :--- | :--- | :--- | :--- |
| **1. DonkeyCar Simulator (`gym-donkeycar`)** | Unity 3D binary + OpenAI Gymnasium TCP bridge (`120x160x3` RGB) | Medium: models 1:16 scale outdoor/warehouse tracks; lacks dual-polarity white poster board tracks with solid black inner/outer walls. | Low KISS: requires downloading 225–288 MB platform binaries + conda/Gymnasium wrappers; cannot run on smartphones. | Strong inspiration for `steer/throttle` gym loop, too heavy for browser/class KISS demo. |
| **2. Duckietown (`gym-duckietown`)** | Pure-Python/OpenGL tile road simulator + ROS2 / Docker | Medium-Low: models differential-drive 2-wheel robots (`Duckiebots`) rather than Ackermann front-wheel-steered RC cars. | Low KISS: heavy Docker/OpenGL/pyglet dependencies that frequently break on Windows laptops. | Useful benchmark concepts (Cross-Track Error & survival time), mismatched kinematics. |
| **3. Udacity Self-Driving Car Simulator** | Unity 3D desktop highway simulator (3 front cameras, `160x320`) | Low: full-scale outdoor highway/lake scenery with high camera elevation; poor transfer to 4.5 cm indoor mat perspective. | Medium: standalone desktop binary + SocketIO Python server; no mobile web app support. | Designed for CNN behavioral cloning on highways, not indoor RC mats. |
| **4. Webots Robotics (`e-puck` / `automobile`)** | ODE physics + full 3D robotics IDE & browser lessons | Medium: accurate physics, but authoring custom printed classroom S-curve mats requires custom PROTO/VRML world modeling. | Medium-Low: full robotics workbench is excessive for non-CS students. | Over-engineered for a fast plug-and-play classroom race tool. |
| **5. Custom Projective 3D-Perspective FPV Simulator (Constructed Solution)** | Homography ground-plane 3D projection (`OpenCV` in Python + `HTML5 Canvas` in Web App) + 1:76 Ackermann bicycle model | **Exact Match:** Directly models both physical classroom tracks (`dark_mat` & `white_poster`), classroom horizon furniture, 4.5 cm camera frustum, and `[Wheel %, Speed %]` response. | **Maximum KISS:** Runs natively in Python (`opencv-python` + `numpy`) **and** instantly in any smartphone/desktop browser (`web/index.html`). | **Optimal Choice** — zero-gap sim-to-real code sharing. |

## 3. Sim-to-Real Architecture Equivalence
Because our constructed simulator outputs standard `BGR`/`RGBA` pixel frames (`640x360` / `848x478`) with classroom horizon clutter and perspective foreshortening, **the exact same `DualPolarityLaneDetector` and `LookaheadPIDController` code** drives both the simulated car and the physical classroom FPV video streams (`4.mp4`–`8.mp4`) without changing a single line of perception logic.
