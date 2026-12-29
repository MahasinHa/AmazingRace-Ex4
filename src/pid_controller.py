"""
Curvature-Adaptive Lookahead PID Controller for Autonomous RC Car Racing.

Control Convention (Ex4 Specification):
  - Wheel: 0..100% (50% = straight forward, >50% = steer right, <50% = steer left)
  - Speed: 0..100% (0% = stop, no reverse needed; dynamically throttled in corners)
"""
from dataclasses import dataclass
import numpy as np
from .lane_detector import LaneDetectionResult


@dataclass
class ControlConfig:
    kp: float = 0.78
    kd: float = 0.20
    ki: float = 0.015
    lateral_weight: float = 0.52
    heading_weight: float = 0.48
    base_speed: float = 72.0
    min_corner_speed: float = 36.0
    smoothing_alpha: float = 0.75
    failsafe_conf_threshold: float = 0.15


class LookaheadPIDController:
    """Closed-loop steering and speed controller with anti-windup and track-loss fail-safe."""

    def __init__(self, config: ControlConfig = ControlConfig()):
        self.cfg = config
        self.prev_error: float = 0.0
        self.integral: float = 0.0
        self.smooth_wheel: float = 50.0
        self.smooth_speed: float = 0.0
        self.initialized: bool = False
        self.lost_frames: int = 0

    def reset(self) -> None:
        self.prev_error = 0.0
        self.integral = 0.0
        self.smooth_wheel = 50.0
        self.smooth_speed = 0.0
        self.initialized = False
        self.lost_frames = 0

    def compute_controls(self, det: LaneDetectionResult, dt: float = 0.04) -> tuple[int, int]:
        dt = max(dt, 1e-3)

        if det.confidence < self.cfg.failsafe_conf_threshold:
            self.lost_frames += 1
            if self.lost_frames >= 4:
                # Fail-safe stop if lane disappears completely
                self.smooth_speed = 0.5 * self.smooth_speed
                return int(round(self.smooth_wheel)), int(round(self.smooth_speed if self.smooth_speed > 5 else 0))
        else:
            self.lost_frames = 0

        combined_err = (
            self.cfg.lateral_weight * det.lateral_error
            + self.cfg.heading_weight * det.heading_error
        )

        deriv = ((combined_err - self.prev_error) / dt) if self.initialized else 0.0
        self.integral = float(np.clip(self.integral + combined_err * dt, -0.6, 0.6))
        self.prev_error = combined_err
        self.initialized = True

        steer_delta = (self.cfg.kp * combined_err + self.cfg.kd * deriv * 0.08 + self.cfg.ki * self.integral) * 50.0
        raw_wheel = float(np.clip(50.0 + steer_delta, 4.0, 96.0))

        a = self.cfg.smoothing_alpha
        self.smooth_wheel = a * raw_wheel + (1.0 - a) * self.smooth_wheel

        # Slow down smoothly on high-curvature turns, accelerate on straightaways
        turn_severity = float(np.clip(max(det.curvature, abs(steer_delta) / 38.0), 0.0, 1.0))
        raw_speed = self.cfg.base_speed - (self.cfg.base_speed - self.cfg.min_corner_speed) * turn_severity
        self.smooth_speed = a * raw_speed + (1.0 - a) * self.smooth_speed

        wheel_pct = int(round(np.clip(self.smooth_wheel, 0.0, 100.0)))
        speed_pct = int(round(np.clip(self.smooth_speed, 0.0, 100.0)))
        return wheel_pct, speed_pct
