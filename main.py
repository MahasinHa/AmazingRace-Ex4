"""
Ex4: The Amazing Race - Unified CLI Entry Point (KISS & Plug-and-Play).

Usage examples:
  1. Process a real RC car FPV video (creates Overlay MP4 + <time,frame,wheel,speed> CSV):
       python main.py --mode video --input sample_fpv.mp4 --out-video overlay.mp4 --out-csv commands.csv
  2. Run a 60-second autonomous FPV simulation race:
       python main.py --mode sim --track dark_mat --duration 60
  3. Train / calibrate optimal PID & corner-speed parameters:
       python main.py --mode train
  4. Launch live autonomous RC car control loop (Tech FPV WiFi Car, 172.16.11.1:23458 + Zero-Lag PyAV RTSP):
       python main.py --mode live
  5. Launch the local Smartphone / Web App server:
       python main.py --mode web --web-port 8080
"""
import argparse
import http.server
import os
import socketserver
import sys
import time
from typing import Optional
import cv2

from src.hardware_bridge import (
    DEFAULT_CAR_IP,
    DEFAULT_CONTROL_PORT,
    DEFAULT_RTSP_URL,
    RCCarHardwareBridge,
)
from src.lane_detector import DualPolarityLaneDetector, draw_fpv_overlay
from src.pid_controller import ControlConfig, LookaheadPIDController
from src.trainer_benchmark import run_simulated_race, train_controller_parameters
from src.video_pipeline import process_fpv_video


def run_live_autonomous(
    camera_idx: Optional[int],
    hw_mode: str,
    car_ip: str,
    control_port: int,
    rtsp_url: str = "",
    video_path: str = "",
    force_cv2: bool = False,
) -> None:
    # Default path: launch the verified V20 Wi-Fi FPV autonomous pilot (drive_white_black_track.py)
    if camera_idx is None and (hw_mode in ("wifi_udp", "udp") or video_path):
        import drive_white_black_track

        fwd_argv = [
            "drive_white_black_track.py",
            "--ip",
            car_ip,
            "--port",
            str(control_port),
        ]
        if rtsp_url:
            fwd_argv.extend(["--rtsp", rtsp_url])
        if video_path:
            fwd_argv.extend(["--video", video_path])
        if force_cv2:
            fwd_argv.append("--cv2")

        prev_argv = sys.argv
        try:
            sys.argv = fwd_argv
            drive_white_black_track.main()
        finally:
            sys.argv = prev_argv
        return

    # Fallback path: explicit USB camera index or dry_run live loop
    source = camera_idx if camera_idx is not None else (rtsp_url or DEFAULT_RTSP_URL.replace(DEFAULT_CAR_IP, car_ip))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open FPV video source: {source}")

    detector = DualPolarityLaneDetector()
    controller = LookaheadPIDController()
    bridge = RCCarHardwareBridge(mode=hw_mode, car_ip=car_ip, control_port=control_port)
    print(f"[AmazingRace] Autonomous loop started (source={source}, hw={hw_mode}). Press 'q' for Emergency Stop.")

    prev_t = time.perf_counter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.perf_counter()
            dt = max(1e-3, now - prev_t)
            prev_t = now

            det = detector.detect(frame)
            wheel, speed = controller.compute_controls(det, dt=dt)
            bridge.send_command(wheel, speed)

            vis = draw_fpv_overlay(frame, det, wheel, speed, extra_hud=f"LIVE {1.0/dt:.1f} FPS | {det.polarity}")
            cv2.imshow("AmazingRace Autonomous FPV", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        bridge.close()
        cap.release()
        cv2.destroyAllWindows()


def serve_web_app(port: int) -> None:
    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
    os.chdir(web_dir)
    handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", port), handler) as httpd:
        print(f"[AmazingRace] Smartphone & Desktop Web App running at http://localhost:{port}")
        httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ex4: The Amazing Race Autonomous RC Framework")
    parser.add_argument("--mode", choices=["video", "sim", "train", "live", "web"], default="sim")
    parser.add_argument("--input", default="4.mp4", help="Input FPV MP4 video path")
    parser.add_argument("--out-video", default="results/overlay_output.mp4", help="Output overlay MP4 path")
    parser.add_argument("--out-csv", default="results/commands.csv", help="Output CSV telemetry path")
    parser.add_argument("--track", choices=["dark_mat", "white_poster"], default="white_poster")
    parser.add_argument("--duration", type=float, default=60.0, help="Simulation duration in seconds")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Optional USB FPV camera index (omit for Tech FPV WiFi Car RTSP/UDP)",
    )
    parser.add_argument(
        "--hw",
        choices=["wifi_udp", "udp", "dry_run"],
        default="wifi_udp",
        help="Hardware control mode",
    )
    parser.add_argument("--ip", default=DEFAULT_CAR_IP, help="Tech FPV WiFi Car IP address")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_CONTROL_PORT,
        help="Tech FPV WiFi Car UDP control port",
    )
    parser.add_argument(
        "--rtsp",
        default="",
        help="Optional custom RTSP stream URL (defaults to rtsp://<ip>/live/ch00_1)",
    )
    parser.add_argument(
        "--video",
        default="",
        help="Optional MP4 file to replay through the live V20 autonomous pilot",
    )
    parser.add_argument(
        "--cv2",
        action="store_true",
        help="Force legacy OpenCV RTSP reader instead of PyAV zero-lag backend",
    )
    parser.add_argument("--web-port", type=int, default=8080, help="HTTP port for Smartphone Web App")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    if args.mode == "video":
        metrics = process_fpv_video(args.input, args.out_video, args.out_csv)
        print("[Video Completed]", metrics)
    elif args.mode == "sim":
        res = run_simulated_race(
            track_type=args.track,
            duration_s=args.duration,
            output_csv_path=args.out_csv,
            output_video_path=args.out_video,
        )
        print("[60s Simulation Completed]", res)
    elif args.mode == "train":
        best_cfg, rows = train_controller_parameters("results/training_history.csv")
        for r in rows:
            print(" ", r)
        print("[Optimal Config Selected]", best_cfg)
    elif args.mode == "live":
        run_live_autonomous(args.camera, args.hw, args.ip, args.port, args.rtsp, args.video, args.cv2)
    elif args.mode == "web":
        serve_web_app(args.web_port)


if __name__ == "__main__":
    main()
