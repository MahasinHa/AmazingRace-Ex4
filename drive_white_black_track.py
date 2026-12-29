"""
===============================================================================
 TRACK-CALIBRATED V20 (SMOOTH PURE-PURSUIT + CURVE DASHES + OPTICAL ANTI-STALL): WLtoys 6405
===============================================================================
 Upgraded from V19 telemetry & frame-by-frame analysis of real Track #1 runs:
   1. ZERO BANG-BANG OSCILLATION (CONTINUOUS PROGRESSIVE PURE-PURSUIT STEERING):
      - Replaced V19's 7x straight-to-corner gain cliff with a continuous
        progressive Pure-Pursuit control curve + 4x stronger derivative damping
        to cancel RTSP camera-lag overshoot. Uses smooth intermediate steering
        (20%..80%) instead of slamming 0%/100% full lock on straights.
   2. BOUNDED, TURN-AWARE GUARDRAIL (NO WRONG-WAY CORNER SNAPS!):
      - Clamped per-row and total border guardrail cleanly to [-0.60, +0.60]
        (fixing V19's unclamped -6.62 blowup) and suppressed inner-corner wall
        pushback so the car never steers AWAY from an approaching curve.
   3. HORIZONTAL & TIGHT-HAIRPIN DASH CHAINING:
      - Unlocked sideways/curved dash chaining (up to ~100 deg on first link)
        and relaxed far-dash contrast filtering so horizontal dashes across
        tight hairpins are tracked continuously instead of dropping to D:1.
   4. NOISE-IMMUNE OPTICAL STALL DETECTOR + LATEST-FRAME RTSP:
      - Replaced raw single-frame p95 pixel diff (fooled by RTSP compression
        noise) with 6-frame blurred phase-correlation optical shift so true
        full-lock corner stalls trigger immediate anti-stall torque boost.
      - Enabled `reorder_queue_size=0` and `discardcorrupt` for lowest latency.

 CONTROLS (Click video window first, English keyboard EN):
   SPACE     : START / EMERGENCY STOP (`STOPPED` <-> `RACING`)
   1 / 2 / 3 : Gears (1=Balanced Race 0x93/0x91/0x90 [Default], 2=Turbo 0x94/0x92/0x91, 3=Safe 0x92/0x90/0x8F)
   +  /  -   : Fine-tune Straightaway Speed up / down by 1 byte (auto-saved!)
   [  /  ]   : Fine-tune Mechanical Steering Trim Left / Right (default -8%!)
   Z         : Instant Stream Flush / Re-Sync
   R         : Start / Stop Async Race Recording (`original` + `overlay` + `csv`)
   Q / ESC   : Safe Stop, Save Calibration, and Quit
===============================================================================
"""
import os

# CRITICAL (MUST BE SET BEFORE `import cv2`!):
# Exact V18 proven lowest-delay FFmpeg capture options for WLtoys 6405 RTSP:
os.environ["OPENCV_FFMPEG_THREADS"] = "1"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "8"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;16|"
    "analyzeduration;350000|probesize;262144"
)

import argparse
import csv
import ctypes
import json
import queue
import sys
import threading
import time
import cv2
import numpy as np

try:
    import av
    av.logging.set_level(av.logging.FATAL)
    HAS_PYAV = True
except ImportError:
    av = None
    HAS_PYAV = False

cv2.setNumThreads(1)

from src.hardware_bridge import (
    BYTE_CENTER,
    DEFAULT_CAR_IP,
    DEFAULT_CONTROL_PORT,
    RCCarHardwareBridge,
)
from src.lane_detector import LaneDetectionResult
from src.pid_controller import ControlConfig

CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_calibration_v20_race.json")
LEGACY_CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_calibration_v19_race.json")
DISP_W, DISP_H = 640, 360
WORK_W, WORK_H = 480, 270


class UltraLowLatencyRTSPStream:
    """
    Latest-Frame-Only RTSP reader:
      - Default (when PyAV is installed): Direct FFmpeg H.264 `LOW_DELAY` + `SLICE`
        decoder via PyAV (0-frame decoder reorder lag, `[T]` cycles UDP-0 / UDP-4 / TCP).
      - Automatic / `--cv2` fallback: V18 proven OpenCV FFmpeg reader
        (`DRAIN_THRESHOLD_MS = 15.0`, aggressive `< 15ms` backlog drain).
    """

    TRANSPORT_PROFILES = (
        ("UDP-0", {"rtsp_transport": "udp", "reorder_queue_size": "0"}),
        ("UDP-4", {"rtsp_transport": "udp", "reorder_queue_size": "4"}),
        ("TCP",   {"rtsp_transport": "tcp"}),
    )

    DRAIN_THRESHOLD_MS = 15.0  # Exact V18 proven threshold for OpenCV fallback

    def __init__(self, source, use_pyav: bool = True):
        self.source = source
        self._is_live = isinstance(source, int) or (
            isinstance(source, str) and source.lower().startswith(("rtsp://", "udp://", "http://"))
        )
        self._is_net_stream = isinstance(source, str) and source.lower().startswith(("rtsp://", "udp://", "http://"))
        self._use_pyav = bool(use_pyav and HAS_PYAV and self._is_net_stream)
        self._profile_idx = 0

        self.cap = None
        self._container = None
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stopped = False
        self._flush_requested = False
        self._reconnect_requested = False

        self.ok = False
        self.frame: np.ndarray | None = None
        self._latest_av_frame = None
        self.seq = 0
        self.last_grab_ms = 0.0
        self.last_decode_ms = 0.0
        self.frame_ts = 0.0
        self.total_dropped = 0
        self.backend_label = "V18-RTSP"
        self._opened = False

        if self._use_pyav:
            if self._start_pyav_stream():
                self._opened = True
                return
            print("[PyAV] Could not open stream directly — falling back to V18 OpenCV RTSP.")
            self._use_pyav = False

        self.cap = self._open_capture()
        if self.cap.isOpened():
            self._opened = True
            self.backend_label = "V18-RTSP"
            if self._is_live:
                flushed_n = self._flush_startup_backlog()
                print(f"[Latest-Frame] Flushed {flushed_n} buffered startup frames -> locked to live edge!")
                ok, frm = self.cap.retrieve()
                if ok and frm is not None:
                    self.ok = True
                    self.frame = (
                        cv2.resize(frm, (DISP_W, DISP_H), interpolation=cv2.INTER_LINEAR)
                        if (frm.shape[1] != DISP_W or frm.shape[0] != DISP_H)
                        else frm
                    )
                    self.seq = 1
                    self.frame_ts = time.perf_counter()
                    self._frame_event.set()
                self._thread = threading.Thread(target=self._cv2_reader_loop, daemon=True)
                self._thread.start()
            else:
                self.ok = True

    @property
    def transport_name(self) -> str:
        return self.TRANSPORT_PROFILES[self._profile_idx][0] if self._use_pyav else "V18-RTSP"

    def _build_pyav_options(self, fast_probe: bool = True) -> dict[str, str]:
        _, extra = self.TRANSPORT_PROFILES[self._profile_idx]
        is_rtsp = isinstance(self.source, str) and self.source.lower().startswith("rtsp://")
        opts = {
            "fflags": "nobuffer",
            "flags": "low_delay",
            "max_delay": "0",
            "probesize": "65536" if fast_probe else "262144",
            "analyzeduration": "150000" if fast_probe else "350000",
        }
        if is_rtsp:
            opts.update(extra)
            if opts.get("rtsp_transport") == "tcp":
                opts.pop("reorder_queue_size", None)
        return opts

    def _open_pyav_container(self):
        last_err = None
        for fast_probe in (True, False):
            opts = self._build_pyav_options(fast_probe=fast_probe)
            try:
                container = av.open(self.source, mode="r", options=opts)
                if not container.streams.video:
                    container.close()
                    continue
                v_stream = container.streams.video[0]
                cc = v_stream.codec_context
                cc.thread_type = av.codec.context.ThreadType.SLICE
                cc.thread_count = 1
                cc.flags |= av.codec.context.Flags.low_delay | av.codec.context.Flags.output_corrupt
                cc.flags2 |= av.codec.context.Flags2.fast | av.codec.context.Flags2.show_all
                return container, v_stream
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"PyAV open failed: {last_err}")

    def _start_pyav_stream(self) -> bool:
        try:
            container, v_stream = self._open_pyav_container()
        except Exception as exc:
            print(f"[PyAV] Open error ({self.transport_name}): {exc}")
            return False

        self._container = container
        self.backend_label = f"AV:{self.transport_name}"
        w_src = v_stream.codec_context.width
        h_src = v_stream.codec_context.height
        print(
            f"[PyAV Zero-Lag] Connected ({self.transport_name}, {w_src}x{h_src}, "
            f"LOW_DELAY+SLICE+OUTPUT_CORRUPT)!"
        )
        self._thread = threading.Thread(
            target=self._pyav_reader_loop, args=(container, v_stream), daemon=True
        )
        self._thread.start()
        self._frame_event.wait(timeout=1.5)
        return True

    def _pyav_reader_loop(self, container, v_stream) -> None:
        while not self._stopped:
            try:
                if container is None:
                    container, v_stream = self._open_pyav_container()
                    self._container = container
                    self.backend_label = f"AV:{self.transport_name}"
                    print(f"[PyAV Zero-Lag] Active mode -> {self.transport_name}")

                cc = v_stream.codec_context
                t_prev_pkt = time.perf_counter()

                for packet in container.demux(v_stream):
                    if self._stopped or self._reconnect_requested or self._flush_requested:
                        break
                    if packet.dts is None and packet.size == 0:
                        continue

                    t_arr = time.perf_counter()
                    pkt_gap_ms = (t_arr - t_prev_pkt) * 1000.0
                    t_prev_pkt = t_arr

                    try:
                        frames = cc.decode(packet)
                    except Exception:
                        continue

                    if not frames:
                        continue

                    t_dec = time.perf_counter()
                    dec_ms = (t_dec - t_arr) * 1000.0
                    newest_vf = frames[-1]

                    with self._lock:
                        if self._latest_av_frame is not None:
                            self.total_dropped += 1
                        self.ok = True
                        self._latest_av_frame = newest_vf
                        self.seq += 1
                        self.last_grab_ms = pkt_gap_ms
                        self.last_decode_ms = dec_ms
                        self.frame_ts = t_arr
                    self._frame_event.set()
            except Exception as exc:
                if not self._stopped:
                    print(f"[PyAV] Stream hiccup ({exc}) -> fast reconnecting...")
                    time.sleep(0.08)
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
                container = None
                v_stream = None
                self._container = None

            if self._stopped:
                break
            if self._reconnect_requested or self._flush_requested:
                self._reconnect_requested = False
                self._flush_requested = False
                time.sleep(0.02)

    def cycle_transport(self) -> str:
        """Cycles UDP-0 -> UDP-4 -> TCP when running with --pyav (or flushes V18 RTSP)."""
        if not self._use_pyav:
            self.request_flush()
            return self.backend_label
        self._profile_idx = (self._profile_idx + 1) % len(self.TRANSPORT_PROFILES)
        self._reconnect_requested = True
        print(f"[PyAV Zero-Lag] Switching transport -> {self.transport_name}...")
        return self.transport_name

    def _open_capture(self) -> cv2.VideoCapture:
        if self._is_live:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _flush_startup_backlog(self) -> int:
        flushed = 0
        live_waits = 0
        for _ in range(150):
            t0 = time.perf_counter()
            ok = self.cap.grab()
            gms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                break
            if gms >= self.DRAIN_THRESHOLD_MS:
                live_waits += 1
                if live_waits >= 2:
                    break
            else:
                live_waits = 0
                flushed += 1
        return flushed

    def isOpened(self) -> bool:
        return self._opened

    def request_flush(self) -> None:
        self._flush_requested = True

    def wait_for_frame(self, timeout: float = 0.015) -> bool:
        if not self._is_live:
            return True
        return self._frame_event.wait(timeout=timeout)

    def _cv2_reader_loop(self) -> None:
        fail_streak = 0
        while not self._stopped:
            if self._flush_requested:
                self._flush_requested = False
                n_fl = self._flush_startup_backlog()
                print(f"[Latest-Frame] Re-synced! Flushed {n_fl} queued frames.")

            t0 = time.perf_counter()
            ok_g = self.cap.grab()
            grab_ms = (time.perf_counter() - t0) * 1000.0

            if not ok_g:
                fail_streak += 1
                if fail_streak >= 35:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    time.sleep(0.05)
                    self.cap = self._open_capture()
                    self._flush_startup_backlog()
                    fail_streak = 0
                else:
                    time.sleep(0.003)
                continue

            fail_streak = 0

            # Exact V18 aggressive backlog drain: discard every queued frame < 15ms!
            drained = 0
            while grab_ms < self.DRAIN_THRESHOLD_MS and drained < 30 and not self._stopped:
                t1 = time.perf_counter()
                ok_next = self.cap.grab()
                next_ms = (time.perf_counter() - t1) * 1000.0
                if not ok_next:
                    break
                grab_ms = next_ms
                drained += 1

            self.total_dropped += drained

            ok_r, raw = self.cap.retrieve()
            if ok_r and raw is not None:
                small = (
                    cv2.resize(raw, (DISP_W, DISP_H), interpolation=cv2.INTER_LINEAR)
                    if (raw.shape[1] != DISP_W or raw.shape[0] != DISP_H)
                    else raw
                )
                now_ts = time.perf_counter()
                with self._lock:
                    self.ok = True
                    self.frame = small
                    self.seq += 1
                    self.last_grab_ms = grab_ms
                    self.frame_ts = now_ts
                self._frame_event.set()

    def read_latest(self) -> tuple[bool, int, np.ndarray | None, float]:
        if not self._is_live:
            ok, raw = self.cap.read()
            if not ok or raw is None:
                return False, self.seq, None, 0.0
            small = (
                cv2.resize(raw, (DISP_W, DISP_H), interpolation=cv2.INTER_LINEAR)
                if (raw.shape[1] != DISP_W or raw.shape[0] != DISP_H)
                else raw
            )
            self.seq += 1
            return True, self.seq, small, time.perf_counter()

        if self._use_pyav:
            with self._lock:
                ok = self.ok
                seq = self.seq
                vf = self._latest_av_frame
                self._latest_av_frame = None
                fts = self.frame_ts
                self._frame_event.clear()
            if not ok:
                return False, seq, None, fts
            if vf is not None:
                # Fused SIMD YUV->BGR24 + resize ONLY on the single newest frame we actually use!
                self.frame = vf.to_ndarray(width=DISP_W, height=DISP_H, format="bgr24")
            return True, seq, self.frame, fts

        with self._lock:
            self._frame_event.clear()
            return self.ok, self.seq, self.frame, self.frame_ts

    def get_fps(self) -> float:
        if self._use_pyav or self.cap is None:
            return 25.0
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if (fps and 1.0 < fps <= 120.0) else 25.0

    def reset_file_loop(self) -> None:
        if not self._is_live and self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def release(self) -> None:
        self._stopped = True
        self._frame_event.set()
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None
        if self.cap is not None:
            self.cap.release()


class AsyncRaceRecorder:
    """Writes `original.mp4`, `overlay.mp4`, and `commands.csv` on a background thread (0ms GUI lag)."""

    def __init__(self, rdir: str, width: int, height: int, fps: float):
        os.makedirs(rdir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw_writer = cv2.VideoWriter(os.path.join(rdir, "original.mp4"), fourcc, fps, (width, height))
        self.ov_writer = cv2.VideoWriter(os.path.join(rdir, "overlay.mp4"), fourcc, fps, (width, height))
        self.csv_file = open(os.path.join(rdir, "commands.csv"), "w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["time", "frame", "wheel", "speed"])
        self.q: queue.Queue = queue.Queue(maxsize=150)
        self.frames_written = 0
        self.start_t = time.perf_counter()
        self._alive = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def push(self, raw_bgr: np.ndarray, ov_bgr: np.ndarray, wheel: int, speed: int) -> int:
        idx = self.frames_written
        t_rel = time.perf_counter() - self.start_t
        try:
            self.q.put_nowait((t_rel, idx, raw_bgr.copy(), ov_bgr.copy(), int(wheel), int(speed)))
            self.frames_written += 1
        except queue.Full:
            pass
        return self.frames_written

    def _worker(self) -> None:
        while self._alive or not self.q.empty():
            try:
                t_rel, idx, raw_bgr, ov_bgr, w, s = self.q.get(timeout=0.05)
            except queue.Empty:
                continue
            self.raw_writer.write(raw_bgr)
            self.ov_writer.write(ov_bgr)
            self.csv_writer.writerow([f"{t_rel:.4f}", idx, w, s])
            self.q.task_done()

    def close(self) -> int:
        self._alive = False
        self._thread.join(timeout=2.0)
        self.raw_writer.release()
        self.ov_writer.release()
        self.csv_file.close()
        return self.frames_written


def load_calibration(cfg: ControlConfig, bridge: RCCarHardwareBridge) -> int:
    # V20 Fast-Race Default: 0x94 straight -> 0x93 med turns -> 0x94 full-lock hairpins!
    straight_byte = 0x94
    bridge.steer_trim_pct = -8
    src_file = CALIB_FILE if os.path.exists(CALIB_FILE) else LEGACY_CALIB_FILE
    if not os.path.exists(src_file):
        return straight_byte
    try:
        with open(src_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        straight_byte = int(data.get("straight_cruise_byte", straight_byte))
        bridge.steer_trim_pct = int(data.get("steer_trim_pct", bridge.steer_trim_pct))
        bridge.flip_steering = bool(data.get("flip_steering", bridge.flip_steering))
        bridge.flip_throttle = bool(data.get("flip_throttle", bridge.flip_throttle))
        print(
            f"[Calibration] Loaded V20 settings from {src_file} "
            f"(Straight=0x{straight_byte:02X}, MedTurn=0x{max(0x90, straight_byte - 1):02X}, "
            f"SharpHairpin=0x{straight_byte:02X}, Trim={bridge.steer_trim_pct:+d}%)"
        )
    except Exception as exc:
        print(f"[Calibration] Could not read {src_file}: {exc}")
    return straight_byte


def save_calibration(cfg: ControlConfig, bridge: RCCarHardwareBridge, straight_byte: int) -> None:
    data = {
        "kp": round(cfg.kp, 3),
        "kd": round(cfg.kd, 3),
        "straight_cruise_byte": int(straight_byte),
        "steer_trim_pct": int(bridge.steer_trim_pct),
        "flip_steering": bool(bridge.flip_steering),
        "flip_throttle": bool(bridge.flip_throttle),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        with open(CALIB_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def full_range_trimmed_steer_byte(w_pct: int, steer_trim_pct: int = -8, flip_steering: bool = False) -> int:
    """
    Piecewise-Linear Full-Throw Steering Map (0x00 .. 0xFF):
      - w_pct == 50%  -> calibrated straight-ahead center byte (0x6D at -8% trim)
      - w_pct == 100% -> FULL 0xFF (255) mechanical right lock
      - w_pct == 0%   -> FULL 0x00 (0) mechanical left lock
    """
    w = float(np.clip(w_pct, 0, 100))
    if flip_steering:
        w = 100.0 - w
        trim = -float(steer_trim_pct)
    else:
        trim = float(steer_trim_pct)

    center_b = float(np.clip(float(BYTE_CENTER) + (trim / 50.0) * 120.0, 48.0, 208.0))
    if w >= 50.0:
        frac = (w - 50.0) / 50.0
        b = center_b + frac * (255.0 - center_b)
    else:
        frac = (50.0 - w) / 50.0
        b = center_b - frac * center_b
    return max(0x00, min(0xFF, int(round(b))))


def compute_v20_throttle_byte(
    straight_cruise_byte: int,
    wheel_pct: int,
    speed_pct: int,
    stall_frames: int,
    brake_pulse_frames: int = 0,
    corner_ahead: bool = False,
    hairpin_active: bool = False,
    flip_throttle: bool = False,
    slow_turn_frames: int = 0,
) -> int:
    """
    V20 High-Lap-Count Fast-Hairpin Throttle Profile:
      - Brief Hairpin Entry Check (`brake_pulse_frames > 0`): `fast - 3` (`0x91`) for 2 frames
        (~0.08s) ONLY after a long fast straight into a sharp hairpin so the nose settles cleanly.
      - Straightaways & Gentle Bends (`|wheel - 50| <= 20` and not `hairpin_active`): `fast_b` (`0x94`).
      - Medium Turns (`20 < |wheel - 50| < 36`): `fast - 1` (`0x93`) — +1 byte faster than before!
      - Sharp Hairpins (`|wheel - 50| >= 36`): IMMEDIATE full-lock scrub compensation `fast_b` (`0x94`,
        +2 bytes faster than the old `0x92` hairpin crawl!) because heavy front-wheel lock drag
        already slows the car mechanically — keeps hairpins brisk and fluid!
      - Closed-Loop Optical Speed Assist (`slow_turn_frames`): if any turn still slows down
        (`mad < 10.5` for >= 0.24s, e.g. as battery drops), adds `+1` byte (up to `fast_b + 1` = `0x95`).
    """
    if speed_pct <= 0:
        return BYTE_CENTER

    steer_abs = abs(int(wheel_pct) - 50)
    fast_b = int(straight_cruise_byte)          # Default 0x94 (fast overall!)
    med_turn_b = max(0x90, fast_b - 1)          # Default 0x93 (fast medium turns!)

    if brake_pulse_frames > 0:
        target_b = max(0x8E, fast_b - 3)
        assist_boost = 0
        unstick_boost = 0
    else:
        if hairpin_active or steer_abs >= 24:
            # Sweeping & sharp turns (>= 24% off center or hairpin): hold full fast_b (0x94)
            # immediately so long sweeping turns (like 00:05/00:22/00:39) NEVER dip to 0x93!
            target_b = fast_b
            assist_boost = 1 if slow_turn_frames >= 6 else 0
        elif steer_abs > 16:
            target_b = med_turn_b
            assist_boost = 1 if slow_turn_frames >= 6 else 0
        else:
            target_b = fast_b
            # Gentle/exit slow crawl rescue (e.g. Lap 3-4 battery sag when mad < 9.5 for >= 10 frames)
            assist_boost = 1 if slow_turn_frames >= 10 else 0

        # True dead-stop anti-stall fallback
        unstick_boost = 0
        if stall_frames >= 12 and (hairpin_active or steer_abs > 16):
            unstick_boost = min(3, 1 + (stall_frames - 12) // 8)

    max_out_b = min(0x99, fast_b + 1)
    out_b = min(max_out_b, target_b + max(assist_boost, unstick_boost))
    delta = max(1, out_b - BYTE_CENTER)
    if flip_throttle:
        return max(0x40, min(BYTE_CENTER, BYTE_CENTER - delta))
    return max(BYTE_CENTER, min(0x99, BYTE_CENTER + delta))


def _ray_hits_wall(wall_mask: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    h, w = wall_mask.shape[:2]
    n_steps = max(7, int(np.hypot(x1 - x0, y1 - y0) / 2.5))
    xs = np.clip(np.linspace(x0, x1, n_steps).astype(int), 0, w - 1)
    ys = np.clip(np.linspace(y0, y1, n_steps).astype(int), 0, h - 1)
    if len(xs) > 4:
        return int(np.sum(wall_mask[ys[2:-2], xs[2:-2]] > 127)) >= 1
    return False


class SmoothPursuitV20Pilot:
    """
    V20 Smooth Pure-Pursuit + Horizontal/Curved Dash Chaining + Bounded Turn-Aware Guardrail
    + Noise-Immune Optical Phase-Correlation Anti-Stall.
    """

    def __init__(self, cfg: ControlConfig, work_w: int = WORK_W, work_h: int = WORK_H):
        self.cfg = cfg
        self.work_w = work_w
        self.work_h = work_h
        self.roi_top_ratio = 0.605
        self.roi_bot_ratio = 0.98
        self.y_vp_ratio = 0.49
        self.anchor_x: float | None = None
        self.smooth_tx = 0.50
        self.smooth_turn = 0.0
        self.smooth_guard = 0.0
        self.smooth_wide = 0.0          # Outside-in racing line shift (- = widen left for right turn, + = widen right for left turn)
        self.smooth_wheel = 50.0
        self.smooth_speed = 0.0
        self.prev_lat_err = 0.0
        self.prev_dash_count = 0
        self.smooth_deriv = 0.0
        self.lost_frames = 0
        self.motion_ring: list[np.ndarray] = []
        self.last_shift_mag = 5.0
        self.stall_frames = 0
        self.slow_turn_frames = 0
        self.launch_grace_frames = 0
        self.fast_straight_streak = 0
        self.brake_pulse_frames = 0
        self.hairpin_latch_dir = 0      # -1 = left full-lock latch, +1 = right full-lock latch, 0 = none
        self.hairpin_latch_frames = 0
        self.detected_dash_boxes: list[tuple[int, int, int, int]] = []
        self.target_pt_disp: tuple[int, int] | None = None

    def reset(self) -> None:
        self.anchor_x = None
        self.smooth_tx = 0.50
        self.smooth_turn = 0.0
        self.smooth_guard = 0.0
        self.smooth_wide = 0.0
        self.smooth_wheel = 50.0
        self.smooth_speed = 0.0
        self.prev_lat_err = 0.0
        self.prev_dash_count = 0
        self.smooth_deriv = 0.0
        self.lost_frames = 0
        self.motion_ring = []
        self.last_shift_mag = 5.0
        self.stall_frames = 0
        self.slow_turn_frames = 0
        self.launch_grace_frames = 0
        self.fast_straight_streak = 0
        self.brake_pulse_frames = 0
        self.hairpin_latch_dir = 0
        self.hairpin_latch_frames = 0
        self.detected_dash_boxes = []
        self.target_pt_disp = None

    def notify_armed(self, armed: bool) -> None:
        self.stall_frames = 0
        self.slow_turn_frames = 0
        self.motion_ring = []
        self.last_shift_mag = 5.0
        self.fast_straight_streak = 0
        self.brake_pulse_frames = 0
        self.hairpin_latch_dir = 0
        self.hairpin_latch_frames = 0
        self.launch_grace_frames = 20 if armed else 0

    def step(
        self, full_frame: np.ndarray, dt: float, armed: bool
    ) -> tuple[LaneDetectionResult, int, int, int, int, bool, bool]:
        oh, ow = full_frame.shape[:2]
        frame = (
            cv2.resize(full_frame, (self.work_w, self.work_h), interpolation=cv2.INTER_LINEAR)
            if (ow != self.work_w or oh != self.work_h)
            else full_frame
        )
        h, w = self.work_h, self.work_w
        sx, sy = ow / float(w), oh / float(h)

        # Noise-immune, straight-motion-aware optical stall detector:
        # 8-frame (~0.32s) blurred 80x48 mean-abs-diff detects radial straight-ahead zoom (4.5-28)
        # while filtering RTSP compression noise during true stalls (0.3-2.2).
        m_small = cv2.resize(frame[int(h * 0.30):int(h * 0.95), :], (80, 48), interpolation=cv2.INTER_LINEAR)
        m_blur = cv2.GaussianBlur(cv2.cvtColor(m_small, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
        self.motion_ring.append(m_blur)
        shift_mag = self.last_shift_mag
        if len(self.motion_ring) > 8:
            prev_m = self.motion_ring.pop(0)
            shift_mag = float(np.mean(np.abs(m_blur - prev_m)))
            self.last_shift_mag = shift_mag

        if not armed:
            self.stall_frames = 0
            self.slow_turn_frames = 0
            self.launch_grace_frames = 0
        elif self.launch_grace_frames > 0:
            self.launch_grace_frames -= 1
            self.stall_frames = 0
            self.slow_turn_frames = 0
        elif len(self.motion_ring) >= 8:
            if shift_mag < 2.6:
                self.stall_frames = min(75, self.stall_frames + 1)
            elif shift_mag >= 3.6:
                self.stall_frames = max(0, self.stall_frames - 3)
            # Closed-loop optical slow-turn tracker (boosts ONLY slow bogged-down corners!)
            if shift_mag < 10.5:
                self.slow_turn_frames = min(40, self.slow_turn_frames + 1)
            elif shift_mag >= 13.5:
                self.slow_turn_frames = max(0, self.slow_turn_frames - 3)

        # =====================================================================
        # 1. ISOLATE LOWER WHITE TRACK BOARD + IGNORE BLUE & UPPER ENVIRONMENT
        # =====================================================================
        roi_top = int(h * self.roi_top_ratio)
        roi_bot = int(h * self.roi_bot_ratio)
        roi = frame[roi_top:roi_bot, :]
        rh, rw = roi.shape[:2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        b_ch = roi[:, :, 0].astype(np.int16)
        r_ch = roi[:, :, 2].astype(np.int16)
        h_ch = hsv[:, :, 0].astype(np.int16)
        s_ch = hsv[:, :, 1].astype(np.int16)

        patch = blur[int(rh * 0.28):int(rh * 0.96), int(rw * 0.12):int(rw * 0.88)]
        p80 = float(np.percentile(patch, 80)) if patch.size > 0 else 160.0
        med_lum = max(float(np.median(patch)), p80 * 0.88) if patch.size > 0 else 155.0

        is_blue_color = (
            (blur >= 38)
            & (b_ch >= 44)
            & (
                ((h_ch >= 88) & (h_ch <= 142) & (s_ch >= 30))
                | ((b_ch - r_ch >= 8) & (blur < med_lum * 0.85))
            )
        )

        # Lower floor (78.0) supports both white boards (~165 lum) and pastel/pink boards (~125 lum)
        bright_thresh = max(78.0, min(115.0, med_lum * 0.65))
        board_raw = (((blur > bright_thresh) & (s_ch < 150)) | is_blue_color).astype(np.uint8) * 255
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(27, int(rw * 0.09)), 15))
        board_closed = cv2.morphologyEx(board_raw, cv2.MORPH_CLOSE, k_close)

        nb_c, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(board_closed)
        board_mask = np.zeros_like(board_closed)
        white_board_pixels = 0
        for bl in range(1, nb_c):
            by0 = b_stats[bl, cv2.CC_STAT_TOP]
            bhh = b_stats[bl, cv2.CC_STAT_HEIGHT]
            barea = b_stats[bl, cv2.CC_STAT_AREA]
            if (by0 + bhh >= int(rh * 0.50)) and (barea >= int(rh * rw * 0.035)):
                board_mask[b_labels == bl] = 255
                white_board_pixels += int(barea)
        off_board_wall = cv2.bitwise_not(board_mask)

        # =====================================================================
        # 2. EXTRACT DISCRETE BLACK DASHES (`קיווקווים`) vs SOLID WALLS
        # =====================================================================
        bw_blur = blur.copy()
        bw_blur[is_blue_color] = int(min(255, round(med_lum)))

        kw = max(17, int(rw * 0.075) | 1)
        blackhat = cv2.morphologyEx(bw_blur, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 9)))
        dark_abs = ((bw_blur < max(74.0, min(84.0, med_lum * 0.50))) & (~is_blue_color)).astype(np.uint8) * 255
        bh_mask = ((blackhat > 23) & (~is_blue_color)).astype(np.uint8) * 255

        board_inner = cv2.erode(board_mask, np.ones((10, 8), np.uint8))
        strokes = cv2.bitwise_and(cv2.bitwise_or(bh_mask, dark_abs), board_inner)
        strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(strokes)
        painted_wall = np.zeros_like(strokes)
        raw_dashes = []

        for lbl in range(1, num_l):
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            ww = int(stats[lbl, cv2.CC_STAT_WIDTH])
            hh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            diag = float(np.hypot(ww, hh))
            touches_side = (x0 <= 3) or (x0 + ww >= rw - 3)

            if (
                diag > rh * 0.52
                or hh > rh * 0.46
                or ww > rw * 0.24
                or (touches_side and diag > rh * 0.20)
                or area > (rh * rw * 0.035)
            ):
                painted_wall[labels == lbl] = 255
            elif area >= 9:
                blob_min_gray = float(np.min(bw_blur[y0:y0 + hh, x0:x0 + ww]))
                if hh <= 4 and (ww > 22 or blob_min_gray > 68.0):
                    continue
                max_gray_lim = 84.0 if y0 < int(rh * 0.48) else 74.0
                if blob_min_gray > max_gray_lim:
                    continue
                pad_l = max(0, x0 - 6)
                pad_r = min(rw, x0 + ww + 6)
                pad_t = max(0, y0 - 7)
                wh_l = float(np.mean(board_mask[y0:y0 + hh, pad_l:max(pad_l + 1, x0)] > 127)) if x0 > 2 else 0.0
                wh_r = float(np.mean(board_mask[y0:y0 + hh, min(rw - 1, x0 + ww):pad_r] > 127)) if (x0 + ww < rw - 2) else 0.0
                # Real center dashes sit INSIDE the white board (white margin above them, not on outer floor edge!)
                wh_t = float(np.mean(board_mask[pad_t:max(pad_t + 1, y0), x0:x0 + ww] > 127)) if y0 > 3 else 0.0
                if wh_t < 0.65:
                    continue
                if (wh_l > 0.5 and wh_r > 0.5) or (y0 + hh >= rh - 3 and (wh_l > 0.5 or wh_r > 0.5)):
                    raw_dashes.append((float(centroids[lbl][0]), float(centroids[lbl][1]), float(area), x0, y0, ww, hh))

        wall_block = cv2.dilate(painted_wall, np.ones((7, 9), np.uint8))
        off_block = cv2.dilate(off_board_wall, np.ones((5, 7), np.uint8))
        solid_wall = cv2.bitwise_or(wall_block, off_block)

        cand_dashes = [
            item for item in raw_dashes
            if wall_block[int(np.clip(round(item[1]), 0, rh - 1)), int(np.clip(round(item[0]), 0, rw - 1))] == 0
        ]

        # =====================================================================
        # 3. CURVE- & HORIZONTAL-READY LINE-OF-SIGHT DASH CHAINING
        # =====================================================================
        ref_x = self.anchor_x if self.anchor_x is not None else (rw * 0.5)
        bumper_x = ref_x
        bot_wall = np.mean(solid_wall[max(0, rh - 22):rh - 2, :], axis=0) > 100
        free_xs = np.where(~bot_wall)[0]
        if len(free_xs) > int(rw * 0.05):
            gaps = np.where(np.diff(free_xs) > 8)[0]
            segs = [s for s in np.split(free_xs, gaps + 1) if len(s) >= int(rw * 0.045)]
            if segs:
                best_seg = min(
                    segs,
                    key=lambda s: 0.0 if (s[0] <= ref_x <= s[-1]) else min(abs(float(s[0]) - ref_x), abs(float(s[-1]) - ref_x)),
                )
                bumper_x = float(np.clip(ref_x, float(best_seg[0]) + 6.0, float(best_seg[-1]) - 6.0))

        cand_dashes.sort(key=lambda d: -d[1])

        chained = []
        for d in cand_dashes:
            cxb, cyb, area_b = d[0], d[1], d[2]
            if _ray_hits_wall(solid_wall, bumper_x, float(rh - 3), cxb, cyb):
                continue
            if area_b < 16.0 and abs(cxb - bumper_x) > rw * 0.22:
                continue
            if abs(cxb - bumper_x) <= rw * 0.38 or (cyb < rh * 0.55 and abs(cxb - bumper_x) <= rw * 0.46):
                chained.append(d)
                break

        if not chained:
            fg_big = [d for d in cand_dashes if (d[2] >= 28.0 and d[1] >= rh * 0.42)]
            if fg_big:
                chained.append(min(fg_big, key=lambda d: abs(d[0] - ref_x)))

        used_ids = {id(chained[0])} if chained else set()
        dir_ux, dir_uy = 0.0, -1.0
        while chained and len(chained) < 7:
            px, py = chained[-1][0], chained[-1][1]
            best_next = None
            best_cost = 1e9
            for d in cand_dashes:
                if id(d) in used_ids:
                    continue
                cxb, cyb = d[0], d[1]
                dx = cxb - px
                dy = cyb - py
                if dy > 8.0:
                    continue
                dist = float(np.hypot(dx, dy))
                if dist < 7.0 or dist > rw * 0.28:
                    continue
                ux, uy = dx / dist, dy / dist
                if len(chained) == 1:
                    # First link: allow sideways/horizontal hairpin dashes (up to ~102 deg from straight-up!)
                    if uy > 0.22:
                        continue
                    cos_ang = -uy  # Prefer forward-upward when equally close, but never reject horizontal curves
                else:
                    cos_ang = ux * dir_ux + uy * dir_uy
                    if cos_ang < 0.30:
                        continue
                if _ray_hits_wall(solid_wall, px, py, cxb, cyb):
                    continue
                cost = dist * (1.25 - 0.35 * cos_ang)
                if cost < best_cost:
                    best_cost = cost
                    best_next = d
            if best_next is None:
                break
            used_ids.add(id(best_next))
            step_dx, step_dy = best_next[0] - px, best_next[1] - py
            step_len = max(1e-5, float(np.hypot(step_dx, step_dy)))
            dir_ux, dir_uy = step_dx / step_len, step_dy / step_len
            chained.append(best_next)

        self.detected_dash_boxes = [
            (
                int(round(d[3] * sx)),
                int(round((roi_top + d[4]) * sy)),
                max(4, int(round(d[5] * sx))),
                max(4, int(round(d[6] * sy))),
            )
            for d in chained
        ]

        # =====================================================================
        # 4. COMPUTE DASH CHAIN CURVATURE FIRST (SO GUARDRAIL IS TURN-AWARE!)
        # =====================================================================
        y_vp = h * self.y_vp_ratio
        on_white_board = white_board_pixels > int(rh * rw * 0.15)
        raw_turn = 0.0
        upper_hook_val = 0.0
        if len(chained) >= 2:
            x_bot, y_bot_f = chained[0][0] / float(rw), float(roi_top + chained[0][1])
            x_top, y_top_f = chained[-1][0] / float(rw), float(roi_top + chained[-1][1])
            s_bot = float(np.clip((y_bot_f - y_vp) / (h - y_vp), 0.24, 1.0))
            s_top = float(np.clip((y_top_f - y_vp) / (h - y_vp), 0.24, 1.0))
            g_bot = (x_bot - 0.50) / s_bot
            g_top = (x_top - 0.50) / s_top
            dx_pix = chained[-1][0] - chained[0][0]
            dy_pix = chained[0][1] - chained[-1][1]  # positive upward

            # ONLY treat as a flat/horizontal hairpin sweep if the chain is genuinely nearly horizontal
            # (within ~13 deg of horizontal: |dx| > 4.2*|dy|) AND extends into the turn side of center.
            # Prevents perspective-slanted straight roads on the left/right from locking full turn!
            is_true_horiz_right = (dx_pix > 4.2 * max(6.0, abs(dy_pix))) and (dx_pix > rw * 0.16) and (x_top > 0.48)
            is_true_horiz_left = (-dx_pix > 4.2 * max(6.0, abs(dy_pix))) and (-dx_pix > rw * 0.16) and (x_top < 0.52)
            if is_true_horiz_right:
                raw_turn = 0.95
            elif is_true_horiz_left:
                raw_turn = -0.95
            else:
                dy_span = max(8.0, y_bot_f - y_top_f)
                span_gain = float(np.clip(48.0 / max(18.0, dy_span), 0.75, 1.45))
                raw_turn = (g_top - g_bot) * span_gain

                if len(chained) >= 3:
                    mid_d = chained[len(chained) // 2]
                    x_mid, y_mid_f = mid_d[0] / float(rw), float(roi_top + mid_d[1])
                    s_mid = float(np.clip((y_mid_f - y_vp) / (h - y_vp), 0.24, 1.0))
                    g_mid = (x_mid - 0.50) / s_mid
                    upper_hook_val = (g_top - g_mid) - 0.55 * (g_mid - g_bot)
                    # Later turn-in: gentler anticipation on far-away upper hooks (0.55 vs 1.35)
                    # so the car finishes the straight cleanly before committing into the apex!
                    if abs(upper_hook_val) > 0.11 and ((g_top - g_mid) * upper_hook_val > 0):
                        raw_turn += 0.55 * upper_hook_val

                # Turn-exit unwind: when the farthest dash is already lined up straight ahead
                # (|x_top - 0.50| < 0.12) while the car is merely finishing re-centering, dampen
                # excess heading turn so the car unwinds smoothly instead of over-rotating past the lane!
                if len(chained) >= 3 and abs(x_top - 0.50) < 0.12 and abs(upper_hook_val) < 0.08:
                    raw_turn *= 0.55

            raw_turn = float(np.clip(raw_turn, -1.35, 1.35))
            if abs(raw_turn) < 0.055:
                raw_turn = 0.0

        # =====================================================================
        # 5. BOUNDED, TURN-AWARE GUARDRAIL (SEPARATING UPPER vs LOWER-BUMPER INNER APEX!)
        # =====================================================================
        left_guard_up = 0.0
        right_guard_up = 0.0
        guard_w_up = 0.0
        left_guard_low = 0.0
        right_guard_low = 0.0
        guard_w_low = 0.0
        outer_clear_L = 0.50
        outer_clear_R = 0.50
        closing_wall_ahead = False
        hairpin_wall_dir = 0
        scan_cx = int(np.clip(round(chained[0][0] if chained else bumper_x), int(rw * 0.14), int(rw * 0.86)))

        up_ob = off_block[int(rh * 0.08):int(rh * 0.42), :]
        carpet_on_left = float(np.mean(up_ob[:, :int(rw * 0.32)] > 127)) > 0.25
        carpet_on_right = float(np.mean(up_ob[:, int(rw * 0.68):] > 127)) > 0.25
        up_paint = wall_block[int(rh * 0.08):int(rh * 0.35), :]
        right_opens_into_turn = carpet_on_left and (not carpet_on_right) and (float(np.mean(up_paint[:, int(rw * 0.62):] > 127)) < 0.14)
        left_opens_into_turn = carpet_on_right and (not carpet_on_left) and (float(np.mean(up_paint[:, :int(rw * 0.38)] > 127)) < 0.14)

        # Open white area in mid+lower ROI (catches sweeping road even when horizon is off-board!)
        mid_free = (solid_wall[int(rh * 0.30):int(rh * 0.96), :] < 127)
        open_L_area = float(np.mean(mid_free[:, :int(rw * 0.48)]))
        open_R_area = float(np.mean(mid_free[:, int(rw * 0.52):]))

        # Early Hairpin Horizon Sweep:
        #   - Even with >=2 dashes, a dark wall sweeping across the top flags `early_turn_brake`
        #     so the car slows down BEFORE entering Turn 1 from a fast straightaway!
        #   - Full-lock steering override only fires when dashes drop to <= 1.
        c0_hp = max(0, scan_cx - 14)
        c1_hp = min(rw, scan_cx + 15)
        nose_col_wall = wall_block[int(rh * 0.14):int(rh * 0.46), c0_hp:c1_hp] > 127
        row_block_max = float(np.max(np.mean(nose_col_wall, axis=1))) if nose_col_wall.size > 0 else 0.0
        early_turn_brake = row_block_max >= 0.65
        if row_block_max >= 0.72 and len(chained) <= 1:
            closing_wall_ahead = True
            if open_R_area > open_L_area + 0.05:
                hairpin_wall_dir = 1
            elif open_L_area > open_R_area + 0.05:
                hairpin_wall_dir = -1
            elif abs(self.smooth_turn) > 0.15:
                hairpin_wall_dir = 1 if self.smooth_turn > 0 else -1

        for yr_g in range(int(rh * 0.36), rh - 4, 8):
            frac_g = yr_g / float(rh)
            is_lower_bumper = frac_g >= 0.58
            w_row = np.mean(solid_wall[max(0, yr_g - 3):min(rh, yr_g + 4), :], axis=0) > 105
            p_row = np.mean(wall_block[max(0, yr_g - 3):min(rh, yr_g + 4), :], axis=0) > 105
            if w_row[scan_cx]:
                if yr_g >= int(rh * 0.42) and p_row[scan_cx] and len(chained) <= 1:
                    closing_wall_ahead = True
                    open_L = int(np.sum(~w_row[max(0, scan_cx - int(rw * 0.40)):scan_cx]))
                    open_R = int(np.sum(~w_row[scan_cx:min(rw, scan_cx + int(rw * 0.40))]))
                    if open_R > open_L + 8:
                        hairpin_wall_dir = 1
                        left_guard_up += 0.85
                        guard_w_up += 1.0
                    elif open_L > open_R + 8:
                        hairpin_wall_dir = -1
                        right_guard_up -= 0.85
                        guard_w_up += 1.0
                break

            l_hits = np.where(w_row[:scan_cx])[0]
            r_hits = np.where(w_row[scan_cx + 1:])[0]
            lw = int(l_hits[-1]) if len(l_hits) > 0 else 0
            rw_hit = int(scan_cx + 1 + r_hits[0]) if len(r_hits) > 0 else (rw - 1)

            l_clear = 0.50 - (lw / float(rw)) if lw > 3 else 0.50
            r_clear = (rw_hit / float(rw)) - 0.50 if rw_hit < rw - 4 else 0.50
            if is_lower_bumper:
                outer_clear_L = min(outer_clear_L, l_clear)
                outer_clear_R = min(outer_clear_R, r_clear)

            # Tighter border trigger (0.20 vs 0.24) prevents mild straightaway drift from
            # triggering wall-to-wall guardrail ping-pong while still guarding turns strongly!
            danger_L = 0.025 + 0.20 * frac_g
            danger_R = 0.025 + 0.20 * frac_g
            sw_g = 0.6 + 0.9 * frac_g

            pen_l = float(np.clip((danger_L - l_clear) / max(0.05, danger_L), 0.0, 1.0)) if (lw > 3 and l_clear < danger_L) else 0.0
            pen_r = float(np.clip((danger_R - r_clear) / max(0.05, danger_R), 0.0, 1.0)) if (rw_hit < rw - 4 and r_clear < danger_R) else 0.0

            if is_lower_bumper:
                # Lower bumper rows (near front wheels): ALWAYS protect BOTH borders strongly
                # so the front wheels NEVER cut inside across the inner black line!
                left_guard_low += sw_g * pen_l
                right_guard_low -= sw_g * pen_r
                guard_w_low += sw_g
            else:
                if not left_opens_into_turn:
                    left_guard_up += sw_g * pen_l
                if not right_opens_into_turn:
                    right_guard_up -= sw_g * pen_r
                guard_w_up += sw_g

        raw_left_up = left_guard_up / max(1.0, guard_w_up)        # >= 0 (pushes right)
        raw_right_up = right_guard_up / max(1.0, guard_w_up)      # <= 0 (pushes left)
        raw_left_low = left_guard_low / max(1.0, guard_w_low)     # >= 0 (pushes right away from left line!)
        raw_right_low = right_guard_low / max(1.0, guard_w_low)   # <= 0 (pushes left away from right line!)

        # Suppress ONLY the upper-ROI inner wall (road curving ahead), NEVER the lower-bumper inner wall!
        curve_dir = raw_turn if len(chained) >= 2 else self.smooth_turn
        if (curve_dir > 0.14 and len(chained) >= 2) or (early_turn_brake and carpet_on_left and not carpet_on_right):
            raw_right_up *= 0.20
        elif (curve_dir < -0.14 and len(chained) >= 2) or (early_turn_brake and carpet_on_right and not carpet_on_left):
            raw_left_up *= 0.20

        # Active inner-apex bumper guard: if front wheels approach the inner border of a turn,
        # keep strong widening pushback so the car swings wide instead of cutting off-track!
        inner_bumper_guard = 0.0
        if curve_dir > 0.10:
            inner_bumper_guard = raw_right_low * 0.90  # Pushes LEFT (wide!) if clipping inner right line
        elif curve_dir < -0.10:
            inner_bumper_guard = raw_left_low * 0.90   # Pushes RIGHT (wide!) if clipping inner left line

        raw_left_g = max(raw_left_up, raw_left_low)
        raw_right_g = min(raw_right_up, raw_right_low)

        # Gentle guardrail cap on straightaways & mild diagonal crossings (|raw_turn| < 0.34)
        # stops 0% <-> 100% wall-to-wall zigzag, while keeping FULL +/-0.62 protection in real turns!
        is_clear_straight = (len(chained) >= 2) and (abs(raw_turn) < 0.34) and (abs(upper_hook_val) < 0.12) and (not closing_wall_ahead)
        g_cap = 0.32 if is_clear_straight else 0.62
        raw_guard = float(np.clip((raw_left_g + raw_right_g) * 0.78, -g_cap, g_cap))
        if abs(raw_guard) >= abs(self.smooth_guard) or (raw_guard * self.smooth_guard < 0):
            g_alpha = 0.45 if is_clear_straight else 0.68
            self.smooth_guard = g_alpha * raw_guard + (1.0 - g_alpha) * self.smooth_guard
        else:
            self.smooth_guard = 0.35 * raw_guard + 0.65 * self.smooth_guard

        # =====================================================================
        # 6. CONTINUOUS PROGRESSIVE PURE-PURSUIT STEERING (ZERO GAIN CLIFF!)
        # =====================================================================
        corner_ahead = (
            closing_wall_ahead
            or early_turn_brake
            or (abs(raw_turn) > 0.18)
            or (abs(upper_hook_val) > 0.09)
            or ((not is_clear_straight) and abs(self.smooth_guard) > 0.24)
        )
        # Never let a straightaway guardrail touch snap into HAIRPIN full-lock mode!
        hairpin_active = (
            closing_wall_ahead
            or (abs(raw_turn) > 0.52)
            or (abs(upper_hook_val) > 0.18)
            or ((not is_clear_straight) and abs(self.smooth_guard) > 0.44)
        )
        straight_locked = False

        if len(chained) >= 1:
            self.lost_frames = 0
            self.anchor_x = 0.72 * chained[0][0] + 0.28 * bumper_x

            # Later turn-in lookahead: focus closer to mid/lower dashes (0.36/0.44 instead of 0.15/0.24)
            # so the car stays wider on entry and waits until reaching the bend before cutting in!
            yr_sweet = 0.36 * rh if corner_ahead else 0.44 * rh
            sigma_y = 0.28 * rh
            w_sum = 0.0
            wx_sum = 0.0
            wy_sum = 0.0
            for idx_d, d in enumerate(chained):
                cxb, cyb = d[0], d[1]
                wy = float(np.exp(-0.5 * ((cyb - yr_sweet) / sigma_y) ** 2))
                if len(chained) >= 3 and idx_d == 0:
                    wy *= 0.55
                wx_sum += wy * cxb
                wy_sum += wy * (roi_top + cyb)
                w_sum += wy

            raw_tx = (wx_sum / max(1e-6, w_sum)) / float(rw)
            raw_ty = wy_sum / max(1e-6, w_sum)

            # Mild far-dash lead only once deeply in a sharp curve (avoids premature turn-in!)
            if len(chained) >= 2 and abs(raw_turn) > 0.35:
                far_x = chained[-1][0] / float(rw)
                lead_blend = float(np.clip((abs(raw_turn) - 0.35) * 0.25, 0.0, 0.14))
                raw_tx = (1.0 - lead_blend) * raw_tx + lead_blend * far_x

            # =====================================================================
            # OUTSIDE-IN RACING LINE WIDENING (`توسيع المنعطف` - Symmetric L & R!):
            #   Phase 1 (Pre-Turn Approach, before apex, while outer lane space exists):
            #     - Right turn approaching (+): shift target LEFT (-0.18) AND hold back
            #       early right turn-in (`turn_w` damped) so the car ACTUALLY swings wide
            #       to the LEFT side of the lane before carving right!
            #     - Left turn approaching (-): shift target RIGHT (+0.18) AND hold back
            #       early left turn-in so the car ACTUALLY swings wide to the RIGHT side
            #       of the lane before carving left!
            #   Phase 2 (At Apex or Once Positioned Wide on Outside):
            #     - Ramps `turn_w` back to full authority while keeping a wide outside arc
            #       and active lower-bumper inner-line protection so wheels never clip inside!
            # =====================================================================
            turn_cue = 0.0
            if abs(raw_turn) >= 0.10:
                turn_cue = raw_turn
            elif abs(upper_hook_val) >= 0.05:
                turn_cue = float(np.sign(upper_hook_val)) * min(0.55, abs(upper_hook_val) * 3.2)

            raw_wide = 0.0
            swing_wide_phase = 0.0  # 0..1: how strongly we are currently widening BEFORE the apex
            if abs(turn_cue) >= 0.10:
                # Base outside-arc offset throughout the corner (0.10..0.16)
                wide_mag = float(np.clip(0.08 + (abs(turn_cue) - 0.10) * 0.22, 0.0, 0.18))
                is_approach = (abs(raw_turn) < 0.56) and (not closing_wall_ahead)
                if turn_cue > 0:
                    # Right turn -> widen LEFT (negative X shift), bounded safely by left outer wall
                    safe_L = float(np.clip((outer_clear_L - 0.15) / 0.16, 0.0, 1.0))
                    raw_wide = -wide_mag * safe_L
                    if is_approach and outer_clear_L > 0.24:
                        swing_wide_phase = float(np.clip((outer_clear_L - 0.24) / 0.16, 0.0, 1.0)) * float(
                            np.clip((0.56 - abs(raw_turn)) / 0.30, 0.0, 1.0)
                        )
                else:
                    # Left turn -> widen RIGHT (positive X shift), bounded safely by right outer wall
                    safe_R = float(np.clip((outer_clear_R - 0.15) / 0.16, 0.0, 1.0))
                    raw_wide = +wide_mag * safe_R
                    if is_approach and outer_clear_R > 0.24:
                        swing_wide_phase = float(np.clip((outer_clear_R - 0.24) / 0.16, 0.0, 1.0)) * float(
                            np.clip((0.56 - abs(raw_turn)) / 0.30, 0.0, 1.0)
                        )

            self.smooth_wide = 0.65 * raw_wide + 0.35 * self.smooth_wide
            aim_tx = float(np.clip(raw_tx + self.smooth_wide, 0.05, 0.95))

            tx_alpha = 0.85 if corner_ahead else 0.62
            self.smooth_tx = tx_alpha * aim_tx + (1.0 - tx_alpha) * self.smooth_tx
            self.smooth_turn = 0.82 * raw_turn + 0.18 * self.smooth_turn
            self.target_pt_disp = (int(round(self.smooth_tx * ow)), int(round(raw_ty * sy)))

            s_ty = float(np.clip((raw_ty - y_vp) / (h - y_vp), 0.30, 0.95))
            lat_err = float(np.clip((self.smooth_tx - 0.50) / s_ty, -1.25, 1.25))
            # Zero phantom derivative kick when dash count suddenly jumps (e.g. crossing blue line!)
            if len(chained) != self.prev_dash_count:
                raw_deriv = 0.0
            else:
                raw_deriv = float(np.clip((lat_err - self.prev_lat_err) / max(dt, 0.03), -1.15, 1.15))
            self.smooth_deriv = 0.40 * raw_deriv + 0.60 * self.smooth_deriv
            self.prev_lat_err = lat_err
            self.prev_dash_count = len(chained)

            # Release hairpin latch ONLY once >= 2 dashes reappear AND steering is unwinding cleanly!
            # (Don't clear latch while still pinned at sharp lock <= 15% or >= 85%!)
            if len(chained) >= 2 and (not closing_wall_ahead) and abs(self.smooth_turn) < 0.30 and abs(self.smooth_wheel - 50.0) < 30.0:
                self.hairpin_latch_frames = 0
                self.hairpin_latch_dir = 0

            # Pre-turn swing-wide authority: during approach while outer lane space is open,
            # boost lateral positioning (`lat_w`) and hold back early turn-in (`turn_w`) so
            # the car genuinely widens to the outside BEFORE carving into the apex!
            if swing_wide_phase > 0.10:
                lat_w = 0.72 + 0.48 * swing_wide_phase
                turn_w = 0.95 * (1.0 - 0.58 * swing_wide_phase)
            elif lat_err * self.smooth_turn < 0 and abs(self.smooth_turn) > 0.26:
                turn_dom = float(np.clip((abs(self.smooth_turn) - 0.26) / 0.45, 0.0, 0.50))
                lat_w = 0.72 * (1.0 - turn_dom)
                turn_w = 0.95 + 0.30 * turn_dom
            else:
                lat_w = 0.72
                turn_w = 0.95

            eff_guard = self.smooth_guard
            # NEVER crush the lower-bumper inner-apex protection! Only damp upper-ROI opposing guard
            if len(chained) >= 3 and abs(self.smooth_turn) > 0.20 and (eff_guard * self.smooth_turn < 0) and abs(inner_bumper_guard) < 0.08:
                eff_guard *= 0.25
            elif abs(inner_bumper_guard) >= 0.08:
                # Front wheels approaching the inner black line -> enforce active widening guard!
                if inner_bumper_guard > 0:
                    eff_guard = max(eff_guard, inner_bumper_guard)
                else:
                    eff_guard = min(eff_guard, inner_bumper_guard)

            # Single smooth, continuous control law:
            #   - On straightaways / mild diagonal crossings (`is_clear_straight`), use gentler
            #     lateral gain (0.50) + stronger predictive derivative damping (0.40) so the car
            #     straightens BEFORE crossing center instead of overshooting into a zigzag!
            #   - On real corners (`not is_clear_straight`), keep 100% full cornering authority!
            if is_clear_straight and swing_wide_phase <= 0.10:
                u_raw = 0.50 * lat_err + 0.65 * self.smooth_turn + 0.40 * self.smooth_deriv + 0.78 * eff_guard
            else:
                u_raw = lat_w * lat_err + turn_w * self.smooth_turn + 0.22 * self.smooth_deriv + eff_guard

            if abs(u_raw) <= 0.030:
                u_eff = 0.0
            else:
                e_mag = abs(u_raw) - 0.030
                u_eff = float(np.sign(u_raw)) * (0.55 * e_mag + 0.52 * (e_mag ** 2))

            steer_norm = float(np.tanh(1.18 * self.cfg.kp * u_eff))
            target_wheel = float(np.clip(50.0 + 50.0 * steer_norm, 0.0, 100.0))

            straight_locked = (
                (not corner_ahead)
                and (not hairpin_active)
                and (self.hairpin_latch_frames == 0)
                and len(chained) >= 2
                and abs(target_wheel - 50.0) <= 15.0
            )

            # Emergency full-lock override ONLY when dashes drop to <= 1 and a wall blocks the nose
            if closing_wall_ahead and hairpin_wall_dir != 0 and len(chained) <= 1:
                # Never overwrite an already-active sharp turn (latch OR smooth_wheel >= 24% off center)
                # with the opposite direction! (Fixes 01:14 / 00:38 single-dash right flip!)
                if self.hairpin_latch_frames > 0 and self.hairpin_latch_dir != 0:
                    eff_dir = self.hairpin_latch_dir
                elif abs(self.smooth_wheel - 50.0) >= 24.0:
                    eff_dir = 1 if self.smooth_wheel > 50.0 else -1
                else:
                    eff_dir = hairpin_wall_dir
                target_wheel = 100.0 if eff_dir > 0 else 0.0
                self.hairpin_latch_dir = eff_dir
                self.hairpin_latch_frames = max(self.hairpin_latch_frames, 16)
                hairpin_active = True
            elif self.hairpin_latch_frames > 0 and len(chained) <= 1:
                target_wheel = 100.0 if self.hairpin_latch_dir > 0 else 0.0
                self.hairpin_latch_frames -= 1
                hairpin_active = True
            elif abs(target_wheel - 50.0) >= 34.0 and (corner_ahead or hairpin_active):
                # Remember active sharp turn direction for 28 frames (~1.1s) so if dashes scroll
                # briefly out of FOV at the apex (like the last U-turn!), we NEVER flip opposite!
                self.hairpin_latch_dir = 1 if target_wheel > 50.0 else -1
                self.hairpin_latch_frames = 28

            vis_pts = [(int(round(d[0] * sx)), int(round((roi_top + d[1]) * sy))) for d in chained]
            if len(vis_pts) == 1:
                px0, py0 = vis_pts[0]
                vis_pts = [(px0, min(oh - 4, py0 + 14)), (px0, max(0, py0 - 10))]
            conf = min(1.0, 0.4 + 0.2 * len(chained))
        else:
            self.lost_frames += 1
            self.target_pt_disp = None
            corner_ahead = True
            hairpin_active = True

            board_L = float(np.mean(board_mask[int(rh * 0.30):, :int(rw * 0.50)] > 127))
            board_R = float(np.mean(board_mask[int(rh * 0.30):, int(rw * 0.50):] > 127))
            # CRITICAL LAST-TURN FIX: If we were ALREADY committed to a sharp turn (latch active
            # OR smooth_wheel >= 24% away from center), KEEP HOLDING that exact turn direction
            # through the blind apex — NEVER let open_R/open_L flip full-left into full-right!
            if self.hairpin_latch_frames > 0 and self.hairpin_latch_dir != 0:
                target_wheel = 100.0 if self.hairpin_latch_dir > 0 else 0.0
                self.hairpin_latch_frames = max(1, self.hairpin_latch_frames - 1)
            elif abs(self.smooth_wheel - 50.0) >= 24.0:
                dir_hold = 1 if self.smooth_wheel > 50.0 else -1
                target_wheel = 100.0 if dir_hold > 0 else 0.0
                self.hairpin_latch_dir = dir_hold
                self.hairpin_latch_frames = 20
            elif (not on_white_board) and abs(board_R - board_L) > 0.03:
                # If drifted to the gray floor edge, steer back toward the white track board!
                target_wheel = 100.0 if board_R > board_L else 0.0
                self.hairpin_latch_dir = 1 if board_R > board_L else -1
            elif open_R_area > open_L_area + 0.05:
                target_wheel = 100.0
                self.hairpin_latch_dir = 1
            elif open_L_area > open_R_area + 0.05:
                target_wheel = 0.0
                self.hairpin_latch_dir = -1
            elif self.smooth_guard > 0.12:
                target_wheel = 100.0
                self.hairpin_latch_dir = 1
            elif self.smooth_guard < -0.12:
                target_wheel = 0.0
                self.hairpin_latch_dir = -1
            else:
                target_wheel = 0.94 * self.smooth_wheel + 0.06 * 50.0

            vis_pts = []
            conf = 0.20 if on_white_board else 0.0

        # Snappy corner response + FAST UNWIND back toward 50% (kills 0.45s straightaway phase lag
        # that kept wheels turned AFTER crossing center and caused left-right zigzag!)
        unwinding_to_straight = (
            abs(target_wheel - 50.0) < abs(self.smooth_wheel - 50.0)
            or ((target_wheel - 50.0) * (self.smooth_wheel - 50.0) < 0)
        )
        if unwinding_to_straight and (not hairpin_active):
            max_step = 26.0
            alpha_w = 0.88
        elif straight_locked:
            max_step = 4.5
            alpha_w = 0.52
        elif hairpin_active:
            max_step = 36.0
            alpha_w = 0.96
        elif corner_ahead:
            max_step = 22.0
            alpha_w = 0.88
        else:
            max_step = 9.0
            alpha_w = 0.68

        clamped_target = float(np.clip(target_wheel, self.smooth_wheel - max_step, self.smooth_wheel + max_step))
        self.smooth_wheel = alpha_w * clamped_target + (1.0 - alpha_w) * self.smooth_wheel
        wheel_pct = int(round(np.clip(self.smooth_wheel, 0, 100)))

        # Brief 2-frame (`~0.08s`) `0x90` entry check ONLY after a long fast straight into a sharp hairpin!
        if not armed:
            self.fast_straight_streak = 0
            self.brake_pulse_frames = 0
        else:
            if straight_locked and abs(wheel_pct - 50) <= 16:
                self.fast_straight_streak = min(60, self.fast_straight_streak + 1)
            else:
                if self.fast_straight_streak >= 10 and (abs(wheel_pct - 50) >= 28 or hairpin_active):
                    self.brake_pulse_frames = 2
                self.fast_straight_streak = 0
            if self.brake_pulse_frames > 0:
                self.brake_pulse_frames -= 1

        turn_sev = float(np.clip(max((abs(wheel_pct - 50) - 12.0) / 36.0, 0.38 if corner_ahead else 0.0), 0.0, 1.0))
        max_lost = 55 if on_white_board else 16
        if self.lost_frames >= max_lost - 4:
            self.smooth_speed *= 0.5
        elif self.lost_frames >= 3:
            self.smooth_speed = 0.85 * self.cfg.min_corner_speed + 0.15 * self.smooth_speed
        else:
            raw_spd = self.cfg.base_speed - (self.cfg.base_speed - self.cfg.min_corner_speed) * turn_sev
            self.smooth_speed = 0.84 * raw_spd + 0.16 * self.smooth_speed
        speed_pct = 0 if (self.lost_frames >= max_lost or self.smooth_speed < 5) else int(round(np.clip(self.smooth_speed, 0, 100)))

        curve_arr = np.array(vis_pts, dtype=np.float32) if len(vis_pts) >= 2 else np.zeros((0, 2), dtype=np.float32)
        det = LaneDetectionResult(
            centerline_pts=vis_pts,
            curve_array=curve_arr,
            lateral_error=float(self.smooth_tx - 0.50),
            heading_error=float(self.smooth_turn),
            curvature=float(abs(self.smooth_turn)),
            confidence=float(conf),
            polarity="pure_black_dashes_v20",
        )
        return det, wheel_pct, speed_pct, self.stall_frames, self.brake_pulse_frames, corner_ahead, hairpin_active


HairpinMasterV18Pilot = SmoothPursuitV20Pilot


def draw_pure_dash_hud(
    frame: np.ndarray,
    pilot: SmoothPursuitV20Pilot,
    det: LaneDetectionResult,
    wheel_pct: int,
    speed_pct: int,
    extra_hud: str = "",
) -> np.ndarray:
    """Highlights detected physical Black Dashes directly (green boxes + target dot + clean dot-to-dot link)."""
    out = frame.copy()
    h, w = out.shape[:2]

    for bx, by, bw, bh in pilot.detected_dash_boxes:
        cv2.rectangle(out, (bx - 2, by - 2), (bx + bw + 2, by + bh + 2), (0, 230, 0), 2, cv2.LINE_AA)

    if len(det.centerline_pts) >= 2:
        pts = np.array(det.centerline_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], False, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.polylines(out, [pts], False, (0, 240, 255), 2, cv2.LINE_AA)

    if pilot.target_pt_disp is not None:
        tx, ty = pilot.target_pt_disp
        cv2.circle(out, (tx, ty), 7, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 5, (0, 255, 0), -1, cv2.LINE_AA)

    tx_hud = int(w * 0.58)
    ty_hud = int(h * 0.72)
    fs = max(0.72, w / 940.0)
    th = max(2, int(round(fs * 2.3)))
    for idx, line in enumerate([f"Wheel: {wheel_pct}%", f"Speed: {speed_pct}%"]):
        yy = ty_hud + idx * int(36 * fs)
        cv2.putText(out, line, (tx_hud + 2, yy + 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(out, line, (tx_hud, yy), cv2.FONT_HERSHEY_SIMPLEX, fs, (60, 235, 60), th, cv2.LINE_AA)

    if extra_hud:
        cv2.putText(out, extra_hud, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, extra_hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2, cv2.LINE_AA)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="WLtoys 6405 V20 (PyAV Zero-Lag RTSP + Smooth-Pursuit + Anti-Stall)")
    parser.add_argument("--ip", default=DEFAULT_CAR_IP)
    parser.add_argument("--port", type=int, default=DEFAULT_CONTROL_PORT)
    parser.add_argument("--rtsp", default="")
    parser.add_argument("--video", default="")
    parser.add_argument("--cv2", action="store_true", help="Force legacy V18 OpenCV RTSP backend instead of PyAV")
    args = parser.parse_args()

    # Set Windows multimedia timer to 1ms so Event.wait() & cv2.waitKey(1) don't sleep 15.6ms!
    win_timer_set = False
    if sys.platform == "win32":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            win_timer_set = True
        except Exception:
            pass

    rtsp_url = args.rtsp if args.rtsp else f"rtsp://{args.ip}/live/ch00_1"
    source = args.video if args.video else rtsp_url
    hw_mode = "dry_run" if args.video else "wifi_udp"
    use_pyav = (not args.cv2) and HAS_PYAV and (not args.video)

    print(f"[Connecting] Opening V20 ({'PyAV Zero-Lag' if use_pyav else 'V18-RTSP'}) stream: {source}")
    stream = UltraLowLatencyRTSPStream(source, use_pyav=use_pyav)
    if not stream.isOpened():
        print(f"[ERROR] Could not open {source}. Check Wi-Fi connection to car!")
        if win_timer_set:
            ctypes.windll.winmm.timeEndPeriod(1)
        return

    fps_src = stream.get_fps()
    cfg = ControlConfig(kp=1.14, kd=0.10, base_speed=84.0, min_corner_speed=56.0)
    bridge = RCCarHardwareBridge(
        mode=hw_mode,
        car_ip=args.ip,
        control_port=args.port,
        tap_mode=False,
        min_fwd_byte=0x90,
        max_fwd_byte=0x93,
    )

    straight_cruise_byte = load_calibration(cfg, bridge)
    bridge.wheel_pct_to_byte = lambda w_pct: full_range_trimmed_steer_byte(
        w_pct, steer_trim_pct=bridge.steer_trim_pct, flip_steering=bridge.flip_steering
    )
    pilot = SmoothPursuitV20Pilot(cfg)

    recorder: AsyncRaceRecorder | None = None
    last_seq = -1
    last_udp_send_t = 0.0
    heartbeat_s = 0.050
    gear_label = "G1-RACE"

    print("=========================================================================")
    print(
        f" V20 FAST-RACE READY ({stream.backend_label}) | Straight=0x{straight_cruise_byte:02X} "
        f"| MedTurn=0x{max(0x90, straight_cruise_byte-1):02X} "
        f"| SharpHairpin=0x{straight_cruise_byte:02X} | Trim={bridge.steer_trim_pct:+d}%"
    )
    print(" Click video window (EN keyboard) -> Press [R] then [SPACE] to Drive!")
    print(" Keys: [1]=FastRace(0x94) [2]=Turbo(0x95) [3]=Safe(0x93) | [+/-]=Speed | [ / ]=Trim | [T]=UDP/TCP | [Q]=Quit")
    print("=========================================================================")

    prev_frame_t = time.perf_counter()
    fps_smooth = 25.0
    wheel_pct, speed_pct, stall_f, brk_pulse, corner_ahd, hairpin_act = 50, 0, 0, 0, False, False
    active_speed = 0

    try:
        while True:
            if not args.video:
                stream.wait_for_frame(timeout=0.015)

            ok, seq, disp_frame, frame_ts = stream.read_latest()
            if not ok or disp_frame is None:
                if args.video:
                    stream.reset_file_loop()
                    pilot.reset()
                    continue
                key_wait = cv2.waitKey(1) & 0xFF
                if key_wait in (ord("q"), 27):
                    break
                continue

            now = time.perf_counter()

            if seq != last_seq:
                dt = max(1e-3, now - prev_frame_t)
                prev_frame_t = now
                last_seq = seq
                fps_smooth = 0.85 * fps_smooth + 0.15 * min(60.0, 1.0 / dt)

                det, wheel_pct, speed_pct, stall_f, brk_pulse, corner_ahd, hairpin_act = pilot.step(
                    disp_frame, dt, armed=bridge.armed
                )
                active_speed = speed_pct if (bridge.armed or args.video) else 0

                if not bridge.armed and hw_mode != "dry_run":
                    bridge.send_raw_bytes(BYTE_CENTER, BYTE_CENTER)
                    bridge.last_cmd = (50, 0)
                else:
                    s_byte_out = bridge.wheel_pct_to_byte(wheel_pct)
                    t_byte_out = compute_v20_throttle_byte(
                        straight_cruise_byte,
                        wheel_pct,
                        speed_pct if bridge.armed else 0,
                        stall_f,
                        brake_pulse_frames=brk_pulse,
                        corner_ahead=corner_ahd,
                        hairpin_active=hairpin_act,
                        flip_throttle=bridge.flip_throttle,
                        slow_turn_frames=pilot.slow_turn_frames,
                    )
                    bridge.last_cmd = (wheel_pct, speed_pct if bridge.armed else 0)
                    bridge.send_raw_bytes(s_byte_out, t_byte_out)
                last_udp_send_t = time.perf_counter()
                pc_lag_ms = max(0.0, (last_udp_send_t - frame_ts) * 1000.0)

                s_byte, t_byte = bridge.last_bytes
                state_lbl = f"RACING({gear_label})" if bridge.armed else f"STOPPED({gear_label})[SPACE]"
                hud = (
                    f"{state_lbl} | {stream.backend_label} {fps_smooth:4.1f}FPS PC:{pc_lag_ms:3.0f}ms | "
                    f"D:{len(pilot.detected_dash_boxes)} | 0x{s_byte:02X},0x{t_byte:02X}"
                )
                if hairpin_act:
                    hud += " | HAIRPIN"
                elif not corner_ahd:
                    hud += " | STR"
                if pilot.smooth_wide <= -0.04:
                    hud += " | WIDE-L"
                elif pilot.smooth_wide >= 0.04:
                    hud += " | WIDE-R"
                if stall_f >= 12 and (t_byte > straight_cruise_byte or corner_ahd or hairpin_act):
                    hud += " | BOOST!"
                elif pilot.slow_turn_frames >= 6 and (hairpin_act or abs(wheel_pct - 50) > 18):
                    hud += " | SPD+"
                if recorder is not None:
                    hud += f" | REC:{recorder.frames_written}"

                vis = draw_pure_dash_hud(disp_frame, pilot, det, wheel_pct, active_speed, extra_hud=hud)
                if recorder is not None:
                    recorder.push(disp_frame, vis, wheel_pct, active_speed)

                cv2.imshow("AmazingRace Ex4 - V20 ZeroLag", vis)
            else:
                if (now - last_udp_send_t) >= heartbeat_s:
                    if not bridge.armed and hw_mode != "dry_run":
                        bridge.send_raw_bytes(BYTE_CENTER, BYTE_CENTER)
                    else:
                        s_byte_out = bridge.wheel_pct_to_byte(wheel_pct)
                        t_byte_out = compute_v20_throttle_byte(
                            straight_cruise_byte,
                            wheel_pct,
                            speed_pct if bridge.armed else 0,
                            stall_f,
                            brake_pulse_frames=brk_pulse,
                            corner_ahead=corner_ahd,
                            hairpin_active=hairpin_act,
                            flip_throttle=bridge.flip_throttle,
                            slow_turn_frames=pilot.slow_turn_frames,
                        )
                        bridge.send_raw_bytes(s_byte_out, t_byte_out)
                    last_udp_send_t = now

            wait_ms = 1 if not args.video else max(1, int(1000 / fps_src))
            key = cv2.waitKey(wait_ms) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key in (ord(" "), ord("x")):
                bridge.armed = not bridge.armed
                pilot.notify_armed(bridge.armed)
                if not bridge.armed:
                    bridge.emergency_stop()
                elif not stream._use_pyav:
                    # Only OpenCV needs a manual flush on arm; PyAV stays permanently drained!
                    stream.request_flush()
                last_udp_send_t = 0.0
                print(f"[Drive] {'RACING!' if bridge.armed else 'STOPPED'}")
            elif key in (ord("t"), ord("T")):
                stream.cycle_transport()
            elif key in (ord("z"), ord("Z")):
                stream.request_flush()
            elif key == ord("1"):
                gear_label = "G1-RACE"
                straight_cruise_byte = 0x94
                cfg.kp = 1.14
                save_calibration(cfg, bridge, straight_cruise_byte)
                print("[Gear 1] Fast Race (Straight=0x94, MedTurn=0x93, SharpHairpin=0x94)")
            elif key == ord("2"):
                gear_label = "G2-TURBO"
                straight_cruise_byte = 0x95
                cfg.kp = 1.16
                save_calibration(cfg, bridge, straight_cruise_byte)
                print("[Gear 2] Turbo Max Laps (Straight=0x95, MedTurn=0x94, SharpHairpin=0x95)")
            elif key == ord("3"):
                gear_label = "G3-SAFE"
                straight_cruise_byte = 0x93
                cfg.kp = 1.12
                save_calibration(cfg, bridge, straight_cruise_byte)
                print("[Gear 3] Safe Brisk (Straight=0x93, MedTurn=0x92, SharpHairpin=0x93)")
            elif key == ord("["):
                bridge.steer_trim_pct = max(-25, bridge.steer_trim_pct - 2)
                save_calibration(cfg, bridge, straight_cruise_byte)
                print(f"[Trim] {bridge.steer_trim_pct:+d}% (more LEFT bias)")
            elif key == ord("]"):
                bridge.steer_trim_pct = min(25, bridge.steer_trim_pct + 2)
                save_calibration(cfg, bridge, straight_cruise_byte)
                print(f"[Trim] {bridge.steer_trim_pct:+d}% (more RIGHT bias)")
            elif key in (ord("+"), ord("=")):
                straight_cruise_byte = min(0xA0, straight_cruise_byte + 1)
                save_calibration(cfg, bridge, straight_cruise_byte)
                print(
                    f"[Speed+] Straight=0x{straight_cruise_byte:02X}, "
                    f"MedTurn=0x{max(0x90, straight_cruise_byte - 1):02X}, "
                    f"SharpHairpin=0x{straight_cruise_byte:02X}"
                )
            elif key in (ord("-"), ord("_")):
                straight_cruise_byte = max(0x8B, straight_cruise_byte - 1)
                save_calibration(cfg, bridge, straight_cruise_byte)
                print(
                    f"[Speed-] Straight=0x{straight_cruise_byte:02X}, "
                    f"MedTurn=0x{max(0x90, straight_cruise_byte - 1):02X}, "
                    f"SharpHairpin=0x{straight_cruise_byte:02X}"
                )
            elif key in (ord("f"), ord("F")):
                bridge.flip_steering = not bridge.flip_steering
                save_calibration(cfg, bridge, straight_cruise_byte)
            elif key in (ord("g"), ord("G")):
                bridge.flip_throttle = not bridge.flip_throttle
                save_calibration(cfg, bridge, straight_cruise_byte)
            elif key in (ord("r"), ord("R")):
                if recorder is None:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    rdir = os.path.join("results", "races", f"race_{stamp}")
                    rec_fps = float(np.clip(round(fps_smooth), 18.0, 28.0))
                    recorder = AsyncRaceRecorder(rdir, DISP_W, DISP_H, rec_fps)
                    print(f"[Recorder] Async Recording @ {rec_fps:.0f} FPS -> {rdir}/")
                else:
                    saved_n = recorder.close()
                    recorder = None
                    print(f"[Recorder] Saved {saved_n} frames cleanly!")
    finally:
        save_calibration(cfg, bridge, straight_cruise_byte)
        if recorder is not None:
            recorder.close()
        bridge.close()
        stream.release()
        cv2.destroyAllWindows()
        if win_timer_set:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass


if __name__ == "__main__":
    main()