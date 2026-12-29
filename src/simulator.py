"""
3D-Perspective FPV Mini RC Car Simulator (Track A Dark Mat & Track B White Lecture-Hall Track).

Synthesizes a realistic first-person camera feed matching the physical 1:76 FPV RC car
(camera height = 4.5 cm, pitch = -14 deg, 848x478 / 640x360 resolution) via perspective
homography warping of high-resolution top-down procedural track textures, coupled with a
bicycle kinematic model driven purely by (wheel_pct, speed_pct) commands.
"""
from dataclasses import dataclass
from typing import List, Tuple
import math
import cv2
import numpy as np


@dataclass
class SimState:
    x: float
    y: float
    yaw: float          # radians, 0 = +x, pi/2 = +y
    speed_px_s: float = 0.0
    laps: int = 0
    progress_idx: int = 0
    max_progress_idx: int = 0
    off_track_frames: int = 0
    cte_px: float = 0.0
    time_s: float = 0.0


class FPVTrackSimulator:
    """Closed-loop FPV simulator closely matching the classroom physical RC mini car."""

    def __init__(self, track_type: str = "dark_mat", frame_w: int = 640, frame_h: int = 360):
        self.track_type = track_type
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.map_size = 1600
        self.lane_half_width = 74.0  # 148 px full lane width on 1600x1600 world (~1.6m x 1.6m mat)
        self.waypoints = self._build_closed_loop_waypoints(track_type)
        self.world_map = self._render_world_texture(track_type)
        self.state = self.reset()

    def _build_closed_loop_waypoints(self, track_type: str) -> np.ndarray:
        """Constructs smooth closed spline waypoints matching the classroom tracks."""
        if track_type == "dark_mat":
            # S-curve circuit inspired by the printed classroom racing mat
            ctrl = np.array([
                [260, 1280], [260, 800], [260, 320], [520, 220],
                [1120, 220], [1320, 340], [1260, 520], [740, 540],
                [640, 700], [760, 860], [1260, 880], [1340, 1080],
                [1220, 1320], [720, 1340], [380, 1360]
            ], dtype=np.float64)
        else:
            # White poster board U-chicane circuit (Track #1 from classroom demo2 / 4.mp4..8.mp4)
            ctrl = np.array([
                [260, 1260], [260, 760], [260, 300], [640, 260],
                [1220, 260], [1320, 520], [1320, 1180], [1080, 1260],
                [960, 880], [780, 760], [620, 880], [560, 1260]
            ], dtype=np.float64)

        # Periodic Catmull-Rom spline upsampling to ~600 uniform waypoints
        n = len(ctrl)
        dense = []
        for i in range(n):
            p0 = ctrl[(i - 1) % n]
            p1 = ctrl[i]
            p2 = ctrl[(i + 1) % n]
            p3 = ctrl[(i + 2) % n]
            for t in np.linspace(0, 1, 45, endpoint=False):
                t2, t3 = t * t, t * t * t
                pt = 0.5 * (
                    (2 * p1)
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
                dense.append(pt)
        return np.array(dense, dtype=np.float64)

    def _render_world_texture(self, track_type: str) -> np.ndarray:
        S = self.map_size
        pts_i32 = np.round(self.waypoints).astype(np.int32).reshape((-1, 1, 2))
        lw = int(round(self.lane_half_width * 2))

        if track_type == "dark_mat":
            # Classroom floor + dark mat background
            img = np.full((S, S, 3), (85, 115, 95), dtype=np.uint8)
            # Red/white outer curb band
            cv2.polylines(img, [pts_i32], True, (235, 235, 235), thickness=lw + 22, lineType=cv2.LINE_AA)
            for k in range(0, len(self.waypoints), 10):
                seg = np.round(self.waypoints[k:k + 6]).astype(np.int32).reshape((-1, 1, 2))
                if len(seg) >= 2:
                    cv2.polylines(img, [seg], False, (45, 55, 220), thickness=lw + 22, lineType=cv2.LINE_AA)
            # Dark charcoal asphalt road
            cv2.polylines(img, [pts_i32], True, (68, 64, 58), thickness=lw, lineType=cv2.LINE_AA)
            # White dashed middle line
            for k in range(0, len(self.waypoints), 12):
                seg = np.round(self.waypoints[k:k + 6]).astype(np.int32).reshape((-1, 1, 2))
                if len(seg) >= 2:
                    cv2.polylines(img, [seg], False, (242, 242, 242), thickness=9, lineType=cv2.LINE_AA)
        else:
            # Wooden lecture-hall floor outside a large white poster board
            img = np.full((S, S, 3), (82, 96, 112), dtype=np.uint8)
            cv2.rectangle(img, (110, 110), (S - 110, S - 110), (232, 234, 235), -1)
            # Black solid outer & inner borders (drawn by black wide band + inner white road fill)
            cv2.polylines(img, [pts_i32], True, (22, 22, 22), thickness=lw + 22, lineType=cv2.LINE_AA)
            cv2.polylines(img, [pts_i32], True, (234, 236, 236), thickness=lw, lineType=cv2.LINE_AA)
            # Black dashed middle line
            for k in range(0, len(self.waypoints), 12):
                seg = np.round(self.waypoints[k:k + 6]).astype(np.int32).reshape((-1, 1, 2))
                if len(seg) >= 2:
                    cv2.polylines(img, [seg], False, (20, 20, 20), thickness=9, lineType=cv2.LINE_AA)

        # Start/finish checkered bar across waypoint 0
        p0 = self.waypoints[0]
        p1 = self.waypoints[3]
        tang = p1 - p0
        tang /= (np.linalg.norm(tang) + 1e-6)
        norm = np.array([-tang[1], tang[0]])
        for s in range(-3, 4):
            c = p0 + norm * (s * (self.lane_half_width / 3.5))
            col = (240, 240, 240) if s % 2 == 0 else (30, 30, 30)
            cv2.circle(img, (int(c[0]), int(c[1])), 8, col, -1)
        return img

    def reset(self) -> SimState:
        p0 = self.waypoints[0]
        p1 = self.waypoints[4]
        yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        self.state = SimState(x=float(p0[0]), y=float(p0[1]), yaw=yaw)
        return self.state

    def render_fpv_frame(self) -> np.ndarray:
        """Projects the ground plane ahead of the RC car into an FPV camera image."""
        W, H = self.frame_w, self.frame_h
        horizon_y = int(H * 0.50)
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        # Classroom background above horizon (walls, desks, warm ceiling lights)
        for y in range(horizon_y):
            t = y / max(1, horizon_y)
            col = (int(130 - 35 * t), int(142 - 32 * t), int(152 - 28 * t))
            frame[y, :] = col
        # Subtle classroom furniture silhouettes above horizon for realistic CV distraction testing
        pan = int((self.state.yaw / (2 * math.pi)) * W * 2) % W
        for k in range(5):
            bx = (pan + k * (W // 4)) % (W + 80) - 40
            cv2.rectangle(frame, (bx, int(horizon_y * 0.35)), (bx + 55, horizon_y), (62, 72, 85), -1)

        # Ground plane homography: trapezoid ahead of car -> bottom half [horizon_y..H]
        cx, cy, yaw = self.state.x, self.state.y, self.state.yaw
        fx, fy = math.cos(yaw), math.sin(yaw)
        rx, ry = -math.sin(yaw), math.cos(yaw)  # right vector in image space

        d_near, w_near = 18.0, 82.0
        d_far, w_far = 210.0, 225.0

        src_quad = np.array([
            [cx + fx * d_far - rx * w_far, cy + fy * d_far - ry * w_far],
            [cx + fx * d_far + rx * w_far, cy + fy * d_far + ry * w_far],
            [cx + fx * d_near + rx * w_near, cy + fy * d_near + ry * w_near],
            [cx + fx * d_near - rx * w_near, cy + fy * d_near - ry * w_near],
        ], dtype=np.float32)

        dst_quad = np.array([
            [0, horizon_y],
            [W - 1, horizon_y],
            [W - 1, H - 1],
            [0, H - 1],
        ], dtype=np.float32)

        H_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped = cv2.warpPerspective(
            self.world_map,
            H_mat,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(78, 88, 98),
        )
        frame[horizon_y:, :] = warped[horizon_y:, :]
        return frame

    def step(self, wheel_pct: float, speed_pct: float, dt: float = 0.04) -> Tuple[np.ndarray, SimState]:
        """Advances bicycle kinematics using (wheel_pct in [0,100], speed_pct in [0,100])."""
        steer_norm = (np.clip(wheel_pct, 0.0, 100.0) - 50.0) / 50.0  # [-1, +1], +1 = right
        throttle_norm = np.clip(speed_pct, 0.0, 100.0) / 100.0

        max_steer_rad = math.radians(40.0)
        delta = steer_norm * max_steer_rad
        wheelbase_px = 28.0
        max_speed_px_s = 340.0  # ~3.6 laps/min at cruise speed

        target_v = throttle_norm * max_speed_px_s
        self.state.speed_px_s += (target_v - self.state.speed_px_s) * min(1.0, dt * 7.5)

        v = self.state.speed_px_s
        self.state.x += v * math.cos(self.state.yaw) * dt
        self.state.y += v * math.sin(self.state.yaw) * dt
        self.state.yaw += (v / wheelbase_px) * math.tan(delta) * dt
        self.state.time_s += dt

        # Compute Cross-Track Error (CTE) and lap counter against waypoints
        pos = np.array([self.state.x, self.state.y])
        dists = np.linalg.norm(self.waypoints - pos, axis=1)
        idx = int(np.argmin(dists))
        self.state.cte_px = float(dists[idx])

        if self.state.cte_px > self.lane_half_width * 1.12:
            self.state.off_track_frames += 1

        n_wp = len(self.waypoints)
        prev_idx = self.state.progress_idx
        # Detect forward wrap-around past finish line after completing >75% of track
        if prev_idx > int(n_wp * 0.78) and idx < int(n_wp * 0.18) and self.state.max_progress_idx > int(n_wp * 0.75):
            self.state.laps += 1
            self.state.max_progress_idx = idx
        else:
            if idx > self.state.max_progress_idx and (idx - prev_idx) < n_wp // 2:
                self.state.max_progress_idx = idx
        self.state.progress_idx = idx

        return self.render_fpv_frame(), self.state
