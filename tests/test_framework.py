"""Automated Unit & Integration Testing Suite (Ex4 To-Do #8)."""
import csv
import os
import tempfile
import unittest
import cv2
import numpy as np

from src.hardware_bridge import RCCarHardwareBridge
from src.lane_detector import DualPolarityLaneDetector, draw_fpv_overlay
from src.pid_controller import ControlConfig, LookaheadPIDController
from src.simulator import FPVTrackSimulator
from src.trainer_benchmark import run_simulated_race


class TestAmazingRaceFramework(unittest.TestCase):
    def test_dark_and_light_track_polarity_detection(self):
        detector = DualPolarityLaneDetector()
        sim_dark = FPVTrackSimulator(track_type="dark_mat")
        det_dark = detector.detect(sim_dark.render_fpv_frame())
        self.assertEqual(det_dark.polarity, "dark_road")
        self.assertGreater(det_dark.confidence, 0.5)

        detector.reset()
        sim_light = FPVTrackSimulator(track_type="white_poster")
        det_light = detector.detect(sim_light.render_fpv_frame())
        self.assertEqual(det_light.polarity, "light_road")
        self.assertGreater(det_light.confidence, 0.5)

    def test_steering_direction_convention_55_is_right(self):
        """Guideline 2a: 50% is straight, >50% (e.g., 55%) steers right when lane shifts right."""
        ctrl = LookaheadPIDController()
        sim = FPVTrackSimulator(track_type="dark_mat")
        det = DualPolarityLaneDetector().detect(sim.render_fpv_frame())
        det.lateral_error = 0.25
        det.heading_error = 0.20
        wheel, speed = ctrl.compute_controls(det, dt=0.04)
        self.assertGreater(wheel, 50)
        self.assertLessEqual(wheel, 100)
        self.assertGreater(speed, 0)
        self.assertLessEqual(speed, 100)

    def test_failsafe_emergency_stop_on_track_loss(self):
        ctrl = LookaheadPIDController()
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        det = DualPolarityLaneDetector().detect(blank)
        det.confidence = 0.0
        for _ in range(8):
            wheel, speed = ctrl.compute_controls(det, dt=0.04)
        self.assertEqual(speed, 0)

    def test_overlay_rendering_preserves_dimensions(self):
        sim = FPVTrackSimulator(track_type="dark_mat", frame_w=640, frame_h=360)
        frame = sim.render_fpv_frame()
        det = DualPolarityLaneDetector().detect(frame)
        ov = draw_fpv_overlay(frame, det, 55, 60)
        self.assertEqual(ov.shape, frame.shape)
        self.assertFalse(np.array_equal(ov, frame))

    def test_hardware_bridge_bounds_and_emergency_stop(self):
        bridge = RCCarHardwareBridge(mode="dry_run")
        cmd = bridge.send_command(130, -15)
        self.assertEqual(cmd, "W:100,S:0")
        stop_cmd = bridge.emergency_stop()
        self.assertEqual(stop_cmd, "W:50,S:0")

    def test_closed_loop_simulation_completes_lap_under_60s_in_lane(self):
        """Guideline 1 & To-Do #9: Complete >=1 full loop under 1 minute without leaving the lane, logging valid CSV."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "sim_race.csv")
            res = run_simulated_race(
                track_type="dark_mat",
                duration_s=60.0,
                fps=25.0,
                config=ControlConfig(),
                output_csv_path=csv_path,
            )
            self.assertGreaterEqual(res.laps_completed, 1, f"Expected >=1 lap in 60s, got {res}")
            self.assertEqual(res.off_track_frames, 0, f"Car left the lane: {res}")

            with open(csv_path, "r") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["time", "frame", "wheel", "speed"])
            self.assertEqual(len(rows), 1 + 1500)



    def test_tech_fpv_car_16byte_udp_packet_and_xor_checksum(self):
        """Verifies byte-for-byte compatibility with naomital/my-car-control beginner_car_control.py."""
        from src.hardware_bridge import build_tech_fpv_packet
        # Center + Stop -> exact BASE_PACKET ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99
        pkt_idle = build_tech_fpv_packet(0x80, 0x80)
        self.assertEqual(len(pkt_idle), 16)
        self.assertEqual(pkt_idle.hex(" "), "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")

        # Steer slightly right (0x90) + gentle forward (0x8A): checksum = 0x90 ^ 0x8A ^ 0x80 = 0x9A
        pkt_drive = build_tech_fpv_packet(0x90, 0x8A)
        self.assertEqual(pkt_drive[9], 0x90)
        self.assertEqual(pkt_drive[10], 0x8A)
        self.assertEqual(pkt_drive[14], 0x90 ^ 0x8A ^ 0x80)


if __name__ == "__main__":
    unittest.main()
