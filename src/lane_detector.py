"""
Dual-Polarity Real-Time FPV Lane Center Detector (v3 — WLtoys 6405 Hardware-Calibrated).

Handles:
  1. White Poster/Foam Track (#1): black dashed middle line bounded by continuous solid black
     inner/outer walls, immune to WLtoys 6405 blue LED underglow and inter-dash white gaps.
  2. Dark Asphalt Mat: white dashed middle line with red/white outer curbs.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class LaneDetectionResult:
    centerline_pts: List[Tuple[int, int]]
    curve_array: np.ndarray
    lateral_error: float
    heading_error: float
    curvature: float
    confidence: float
    polarity: str


class DualPolarityLaneDetector:
    """Bottom-up ray-cast corridor & dash-priority fusion detector."""

    def __init__(self, roi_top_ratio: float = 0.58, roi_bot_ratio: float = 0.98, num_slices: int = 16):
        self.roi_top_ratio = roi_top_ratio
        self.roi_bot_ratio = roi_bot_ratio
        self.num_slices = num_slices
        self.prev_pts: Optional[np.ndarray] = None
        self.prev_bottom_x: Optional[float] = None

    def reset(self) -> None:
        self.prev_pts = None
        self.prev_bottom_x = None

    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        h, w = frame.shape[:2]
        roi_top = int(h * self.roi_top_ratio)
        roi_bot = int(h * self.roi_bot_ratio)
        roi = frame[roi_top:roi_bot, :]
        rh, rw = roi.shape[:2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        patch = blur[int(rh * 0.45):int(rh * 0.96), int(rw * 0.22):int(rw * 0.78)]
        med_lum = float(np.median(patch)) if patch.size > 0 else 128.0
        is_light_road = med_lum > 120.0
        polarity = "light_road" if is_light_road else "dark_road"

        kw = max(17, int(rw * 0.075) | 1)
        kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 9))

        if is_light_road:
            # Immune to WLtoys 6405 blue chassis LED underglow (S up to 135 on bright paper)
            bright_thresh = max(100.0, min(168.0, med_lum * 0.68))
            board_raw = ((blur > bright_thresh) & (hsv[:, :, 1] < 138)).astype(np.uint8) * 255
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(31, int(rw * 0.10)), 19))
            board_mask = cv2.morphologyEx(board_raw, cv2.MORPH_CLOSE, k_close)
            off_board_wall = cv2.bitwise_not(board_mask)

            blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel_line)
            dark_abs = (blur < max(85.0, med_lum * 0.54)).astype(np.uint8) * 255
            strokes = cv2.bitwise_and(
                cv2.bitwise_or((blackhat > 24).astype(np.uint8) * 255, dark_abs),
                board_mask,
            )
            strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(strokes)
            solid_wall = off_board_wall.copy()
            dash_mask = np.zeros_like(strokes)
            for lbl in range(1, num_l):
                x0 = stats[lbl, cv2.CC_STAT_LEFT]
                ww = stats[lbl, cv2.CC_STAT_WIDTH]
                hh = stats[lbl, cv2.CC_STAT_HEIGHT]
                area = stats[lbl, cv2.CC_STAT_AREA]
                diag = float(np.hypot(ww, hh))
                touches_side = (x0 <= 4) or (x0 + ww >= rw - 4)
                if (
                    diag > rh * 0.34
                    or hh > rh * 0.28
                    or (touches_side and diag > rh * 0.16)
                    or area > (rh * rw * 0.022)
                ):
                    solid_wall[labels == lbl] = 255
                elif area >= 14:
                    dash_mask[labels == lbl] = 255
            solid_wall = cv2.dilate(solid_wall, np.ones((5, 7), np.uint8))
        else:
            road_raw = ((blur < min(150.0, med_lum * 1.6 + 28.0)) & (hsv[:, :, 1] < 115)).astype(np.uint8) * 255
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(31, int(rw * 0.10)), 19))
            road_mask = cv2.morphologyEx(road_raw, cv2.MORPH_CLOSE, k_close)

            red_curb = (((hsv[:, :, 0] < 16) | (hsv[:, :, 0] > 164)) & (hsv[:, :, 1] > 85)).astype(np.uint8) * 255
            yellow_curb = ((hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 95)).astype(np.uint8) * 255
            curbs = cv2.dilate(cv2.bitwise_or(red_curb, yellow_curb), np.ones((7, 15), np.uint8))

            tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, kernel_line)
            white_strokes = (
                (tophat > 20) & (blur > max(125.0, med_lum + 28.0)) & (hsv[:, :, 1] < 90)
            ).astype(np.uint8) * 255
            white_strokes = cv2.bitwise_and(white_strokes, cv2.bitwise_not(curbs))

            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(white_strokes)
            solid_wall = cv2.bitwise_or(cv2.bitwise_not(road_mask), curbs)
            dash_mask = np.zeros_like(white_strokes)
            for lbl in range(1, num_l):
                ww = stats[lbl, cv2.CC_STAT_WIDTH]
                hh = stats[lbl, cv2.CC_STAT_HEIGHT]
                area = stats[lbl, cv2.CC_STAT_AREA]
                diag = float(np.hypot(ww, hh))
                if diag > rh * 0.42:
                    solid_wall[labels == lbl] = 255
                elif area >= 15:
                    dash_mask[labels == lbl] = 255
            solid_wall = cv2.dilate(solid_wall, np.ones((5, 7), np.uint8))

        ys_roi = np.linspace(rh - 5, int(rh * 0.05), self.num_slices).astype(int)

        seed_x = self.prev_bottom_x if self.prev_bottom_x is not None else (rw * 0.5)
        bot_wall = np.mean(solid_wall[max(0, rh - 24):rh - 2, :], axis=0) > 90
        free_xs = np.where(~bot_wall)[0]
        if len(free_xs) > int(rw * 0.08):
            gaps = np.where(np.diff(free_xs) > 12)[0]
            segs = [s for s in np.split(free_xs, gaps + 1) if len(s) >= int(rw * 0.06)]
            if segs:
                best_s = min(
                    segs,
                    key=lambda s: 0 if (s[0] <= seed_x <= s[-1]) else min(abs(s[0] - seed_x), abs(s[-1] - seed_x)),
                )
                bot_dash = np.where(
                    np.mean(dash_mask[max(0, rh - 42):rh - 2, best_s[0]:best_s[-1] + 1], axis=0) > 20
                )[0]
                if len(bot_dash) > 0:
                    seed_x = float(best_s[0] + np.mean(bot_dash))
                else:
                    seed_x = 0.5 * float(best_s[0] + best_s[-1])

        curr_x = float(np.clip(seed_x, rw * 0.10, rw * 0.90))
        corridor_pts: List[Tuple[float, float, float, float]] = []  # (corridor_x, y_full, left_w, right_w)
        dash_pts: List[Tuple[float, float]] = []                    # (dash_x, y_full)
        prev_dx = 0.0

        for yr in ys_roi:
            y_full = float(roi_top + yr)
            y_lo = max(0, yr - 6)
            y_hi = min(rh, yr + 7)
            wall_row = np.mean(solid_wall[y_lo:y_hi, :], axis=0) > 100
            dash_row = np.mean(dash_mask[y_lo:y_hi, :], axis=0)

            frac = yr / float(rh)
            expected_lane_w = rw * (0.20 + 0.54 * frac)

            cx_int = int(np.clip(round(curr_x + 0.5 * prev_dx), 4, rw - 5))
            if wall_row[cx_int]:
                free_near = np.where(~wall_row)[0]
                if len(free_near) > 0:
                    nearest = free_near[np.argmin(np.abs(free_near - cx_int))]
                    if abs(nearest - cx_int) < rw * 0.18:
                        cx_int = int(nearest)
                    else:
                        break
                else:
                    break

            left_hits = np.where(wall_row[:cx_int])[0]
            left_w = int(left_hits[-1]) if len(left_hits) > 0 else 0
            hit_left = len(left_hits) > 0 and left_w > 2

            right_hits = np.where(wall_row[cx_int + 1:])[0]
            right_w = int(cx_int + 1 + right_hits[0]) if len(right_hits) > 0 else (rw - 1)
            hit_right = len(right_hits) > 0 and right_w < rw - 3

            span = right_w - left_w
            if span < rw * 0.04:
                break

            if hit_left and hit_right:
                corridor_x = 0.5 * (left_w + right_w)
            elif hit_left and not hit_right:
                corridor_x = min(rw - 8, left_w + 0.52 * max(expected_lane_w, span * 0.72))
            elif hit_right and not hit_left:
                corridor_x = max(8, right_w - 0.52 * max(expected_lane_w, span * 0.72))
            else:
                corridor_x = curr_x

            margin = max(5, int(span * 0.08))
            d_lo = min(rw - 2, left_w + margin)
            d_hi = max(d_lo + 1, right_w - margin)
            dash_xs = np.where(dash_row[d_lo:d_hi] > 18)[0]

            if len(dash_xs) > 0:
                splits = np.where(np.diff(dash_xs) > 8)[0]
                cands = [float(d_lo + np.mean(c)) for c in np.split(dash_xs, splits + 1)]
                ref_x = curr_x if len(dash_pts) >= 1 else corridor_x
                best_dash = min(cands, key=lambda x: abs(x - ref_x))
                dash_pts.append((best_dash, y_full))
                # Keep corridor tracker anchored to real dashes when dashes exist!
                step_x = 0.88 * best_dash + 0.12 * corridor_x
            else:
                # In a white gap between dashes: if we already locked onto dashes, don't yank sideways to asymmetric paper edges!
                if len(dash_pts) >= 1 and not (hit_left and hit_right and span < rw * 0.75):
                    step_x = float(np.clip(curr_x + 0.5 * prev_dx, left_w + margin, right_w - margin))
                else:
                    step_x = corridor_x

            prev_dx = step_x - curr_x
            curr_x = step_x
            corridor_pts.append((step_x, y_full, float(left_w + margin), float(right_w - margin)))

        # Fit trajectory: if >=3 clear dashes exist inside the corridor, weight dash points 4x so gaps interpolate straight through!
        if len(corridor_pts) >= 3:
            c_arr = np.array(corridor_pts)
            if len(dash_pts) >= 3:
                d_arr = np.array(dash_pts)
                ys_f = np.concatenate([c_arr[:, 1], np.repeat(d_arr[:, 1], 4)])
                xs_f = np.concatenate([c_arr[:, 0], np.repeat(d_arr[:, 0], 4)])
            else:
                ys_f = c_arr[:, 1]
                xs_f = c_arr[:, 0]

            deg = 2 if len(np.unique(ys_f)) >= 5 else 1
            poly = np.polyfit(ys_f, xs_f, deg)
            y_min, y_max = float(np.min(c_arr[:, 1])), float(np.max(c_arr[:, 1]))
            plot_ys = np.linspace(y_max, y_min, 16)
            plot_xs = np.polyval(poly, plot_ys)

            # Clamp fitted curve strictly inside [left_wall, right_wall] interpolated bounds so it NEVER crosses a black border!
            l_bounds = np.interp(plot_ys, c_arr[::-1, 1], c_arr[::-1, 2])
            r_bounds = np.interp(plot_ys, c_arr[::-1, 1], c_arr[::-1, 3])
            plot_xs = np.clip(plot_xs, np.minimum(l_bounds, r_bounds), np.maximum(l_bounds, r_bounds))
            plot_xs = np.clip(plot_xs, 4, w - 5)
            cur_pts = np.column_stack([plot_xs, plot_ys])

            if self.prev_pts is not None and len(self.prev_pts) == len(cur_pts):
                cur_pts = 0.72 * cur_pts + 0.28 * self.prev_pts
            self.prev_pts = cur_pts
            self.prev_bottom_x = float(cur_pts[0, 0])
            confidence = min(1.0, max(len(corridor_pts) / 10.0, len(dash_pts) / 4.0))
        elif self.prev_pts is not None:
            cur_pts = self.prev_pts
            confidence = 0.35
        else:
            plot_ys = np.linspace(roi_bot - 6, roi_top + 20, 16)
            cur_pts = np.column_stack([np.full_like(plot_ys, w * 0.5), plot_ys])
            confidence = 0.0

        centerline_pts = [(int(round(x)), int(round(y))) for x, y in cur_pts]
        x_near = float(cur_pts[2, 0])
        x_mid = float(cur_pts[len(cur_pts) // 2, 0])
        x_far = float(cur_pts[-2, 0])

        target_x = 0.32 * x_near + 0.48 * x_mid + 0.20 * x_far
        lateral_err = float(np.clip((target_x - (w * 0.5)) / (w * 0.5), -1.2, 1.2))
        heading_err = float(np.clip((x_far - x_near) / (w * 0.40), -1.2, 1.2))
        curvature = float(np.clip(abs(0.45 * lateral_err + 0.55 * heading_err) * 1.25, 0.0, 1.0))

        return LaneDetectionResult(
            centerline_pts=centerline_pts,
            curve_array=cur_pts,
            lateral_error=lateral_err,
            heading_error=heading_err,
            curvature=curvature,
            confidence=confidence,
            polarity=polarity,
        )


def draw_fpv_overlay(
    frame: np.ndarray,
    detection: LaneDetectionResult,
    wheel_pct: int,
    speed_pct: int,
    extra_hud: Optional[str] = None,
) -> np.ndarray:
    """Draws the yellow middle line and green Wheel/Speed HUD per Ex4 specification."""
    out = frame.copy()
    h, w = out.shape[:2]

    if len(detection.centerline_pts) >= 2:
        pts = np.array(detection.centerline_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], False, (0, 195, 225), thickness=max(9, int(w * 0.015)), lineType=cv2.LINE_AA)
        cv2.polylines(out, [pts], False, (0, 255, 255), thickness=max(5, int(w * 0.009)), lineType=cv2.LINE_AA)

    tx = int(w * 0.58)
    ty = int(h * 0.72)
    fs = max(0.72, w / 940.0)
    th = max(2, int(round(fs * 2.3)))

    for idx, line in enumerate([f"Wheel: {wheel_pct}%", f"Speed: {speed_pct}%"]):
        yy = ty + idx * int(36 * fs)
        cv2.putText(out, line, (tx + 2, yy + 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(out, line, (tx, yy), cv2.FONT_HERSHEY_SIMPLEX, fs, (60, 235, 60), th, cv2.LINE_AA)

    if extra_hud:
        cv2.putText(out, extra_hud, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, extra_hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)

    return out