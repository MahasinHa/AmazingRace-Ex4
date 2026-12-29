"""
End-to-End Video Overlay & CSV Command Recorder (Ex4 To-Do #6 & #9).

Processes any FPV RC car video (file or live USB 5.8GHz FPV capture index),
renders the yellow lane center and Wheel/Speed HUD overlay, and writes a
synchronized CSV file `<time, frame, wheel, speed>` at the exact source FPS.
"""
import csv
import time
from dataclasses import dataclass
from typing import Optional
import cv2
from .lane_detector import DualPolarityLaneDetector, draw_fpv_overlay
from .pid_controller import ControlConfig, LookaheadPIDController


@dataclass
class VideoRunMetrics:
    video_name: str
    frames: int
    source_fps: float
    processing_fps: float
    mean_confidence: float
    mean_wheel: float
    mean_speed: float
    mean_wheel_jitter: float
    polarity_detected: str


def process_fpv_video(
    input_path: str,
    output_video_path: Optional[str],
    output_csv_path: str,
    config: ControlConfig = ControlConfig(),
) -> VideoRunMetrics:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = 25.0
    dt = 1.0 / fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_video_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

    detector = DualPolarityLaneDetector()
    controller = LookaheadPIDController(config=config)

    frame_idx = 0
    confs, wheels, speeds, jitters = [], [], [], []
    last_pol = "unknown"

    t_start = time.perf_counter()
    with open(output_csv_path, "w", newline="") as csv_f:
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["time", "frame", "wheel", "speed"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            det = detector.detect(frame)
            wheel_pct, speed_pct = controller.compute_controls(det, dt=dt)
            timestamp_s = round(frame_idx / fps, 4)

            csv_writer.writerow([f"{timestamp_s:.4f}", frame_idx, wheel_pct, speed_pct])

            if writer is not None:
                overlay = draw_fpv_overlay(frame, det, wheel_pct, speed_pct)
                writer.write(overlay)

            if wheels:
                jitters.append(abs(wheel_pct - wheels[-1]))
            confs.append(det.confidence)
            wheels.append(wheel_pct)
            speeds.append(speed_pct)
            last_pol = det.polarity
            frame_idx += 1

    elapsed = max(1e-6, time.perf_counter() - t_start)
    cap.release()
    if writer is not None:
        writer.release()

    n = max(1, frame_idx)
    return VideoRunMetrics(
        video_name=input_path.split("/")[-1],
        frames=frame_idx,
        source_fps=round(fps, 2),
        processing_fps=round(frame_idx / elapsed, 1),
        mean_confidence=round(sum(confs) / n, 3),
        mean_wheel=round(sum(wheels) / n, 1),
        mean_speed=round(sum(speeds) / n, 1),
        mean_wheel_jitter=round(sum(jitters) / max(1, len(jitters)), 2),
        polarity_detected=last_pol,
    )
