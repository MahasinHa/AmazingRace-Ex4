"""
Exact WiFi FPV RC Car Hardware Protocol Bridge (`Tech FPV Car` — `naomital/my-car-control`).

Implements the exact reverse-engineered WiFi protocol from `beginner_car_control.py`:
  - Car WiFi IP:      `172.16.11.1`
  - Control UDP Port: `23458` (20 Hz continuous heartbeat required so car watchdog stays alive)
  - Video Stream URL: `rtsp://172.16.11.1/live/ch00_1`
  - 16-Byte Packet:   `ca 47 d5 00 00 00 00 00 66 [STEER] [THROTTLE] 80 00 00 [XOR_CHECKSUM] 99`
      * packet[9]  = steering byte in [0x40..0xC0], where 0x80 (128) = straight (Wheel 50%)
      * packet[10] = throttle byte, where 0x80 (128) = STOP (Speed 0%), >0x80 (e.g. 0x8A..0x96) = forward
      * packet[14] = packet[9] ^ packet[10] ^ packet[11]  (XOR checksum)
"""
import socket
import threading
import time
from typing import Optional
import cv2

DEFAULT_CAR_IP = "172.16.11.1"
DEFAULT_CONTROL_PORT = 23458
DEFAULT_RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"

BASE_PACKET = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14
CHECKSUM_INPUT_OFFSETS = (9, 10, 11)

BYTE_CENTER = 0x80       # 128 = straight steering / motor stop
STEER_BYTE_MIN = 0x40    # 64  = full lock one side
STEER_BYTE_MAX = 0xC0    # 192 = full lock other side


def clamp_int(val: int, low: int, high: int) -> int:
    return max(low, min(high, int(val)))


def build_tech_fpv_packet(steering_byte: int, throttle_byte: int) -> bytearray:
    """Builds the exact 16-byte UDP drive packet with XOR checksum at byte 14."""
    s = clamp_int(steering_byte, 0, 255)
    t = clamp_int(throttle_byte, 0, 255)
    pkt = BASE_PACKET[:]
    pkt[STEERING_BYTE_OFFSET] = s
    pkt[THROTTLE_BYTE_OFFSET] = t
    checksum = 0
    for off in CHECKSUM_INPUT_OFFSETS:
        checksum ^= pkt[off]
    pkt[CHECKSUM_BYTE_OFFSET] = checksum
    return pkt


class ZeroLagRTSPStream:
    """
    Background thread that continuously drains the RTSP stream (`rtsp://172.16.11.1/live/ch00_1`)
    so the autonomous vision loop ALWAYS processes the newest 0-ms camera frame with zero buffer lag.
    """

    def __init__(self, source):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ok, self.frame = self.cap.read() if self.cap.isOpened() else (False, None)
        self._stopped = False
        self._lock = threading.Lock()
        self._is_live = isinstance(source, int) or (isinstance(source, str) and source.startswith("rtsp://"))
        if self.cap.isOpened() and self._is_live:
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def _reader(self) -> None:
        while not self._stopped:
            ok, frm = self.cap.read()
            with self._lock:
                self.ok = ok
                if ok:
                    self.frame = frm
            if not ok:
                time.sleep(0.01)

    def read(self):
        if not self._is_live:
            return self.cap.read()
        with self._lock:
            return self.ok, (self.frame.copy() if self.frame is not None else None)

    def get_fps(self) -> float:
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if (fps and 1.0 < fps <= 120.0) else 25.0

    def reset_file_loop(self) -> None:
        if not self._is_live:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def release(self) -> None:
        self._stopped = True
        time.sleep(0.03)
        self.cap.release()


class RCCarHardwareBridge:
    """
    WiFi UDP Heartbeat & Tap-Throttle Hardware Controller for the Tech FPV Car.
    Translates Ex4 `(Wheel 0..100%, Speed 0..100%)` into exact 16-byte UDP packets.
    """

    def __init__(
        self,
        mode: str = "wifi_udp",
        car_ip: str = DEFAULT_CAR_IP,
        control_port: int = DEFAULT_CONTROL_PORT,
        tap_mode: bool = True,
        tap_on_ms: float = 75.0,
        tap_off_base_ms: float = 65.0,
        min_fwd_byte: int = 0x89,   # 137 (just above 0x80=128 motor deadzone)
        max_fwd_byte: int = 0x95,   # 149 (safe fast indoor racing ceiling; tunable live with +/-)
        steer_trim_pct: int = 0,
        flip_steering: bool = False,
        flip_throttle: bool = False,
    ):
        self.mode = mode
        self.car_ip = car_ip
        self.control_port = control_port
        self.tap_mode = tap_mode
        self.tap_on_ms = tap_on_ms
        self.tap_off_base_ms = tap_off_base_ms
        self.min_fwd_byte = min_fwd_byte
        self.max_fwd_byte = max_fwd_byte
        self.steer_trim_pct = steer_trim_pct
        self.flip_steering = flip_steering
        self.flip_throttle = flip_throttle

        self.armed: bool = False
        self.last_cmd = (50, 0)
        self.last_bytes = (BYTE_CENTER, BYTE_CENTER)
        self.last_packet: bytearray = build_tech_fpv_packet(BYTE_CENTER, BYTE_CENTER)
        self._sock: Optional[socket.socket] = None

        if mode in ("wifi_udp", "udp"):
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def wheel_pct_to_byte(self, wheel_pct: int) -> int:
        """Maps Wheel 0..100% (50% straight, >50% right) -> byte [0x40..0xC0] (0x80 center)."""
        w = clamp_int(wheel_pct + self.steer_trim_pct, 0, 100)
        norm = (w - 50.0) / 50.0  # [-1.0 .. +1.0]
        if self.flip_steering:
            norm = -norm
        b = int(round(BYTE_CENTER + norm * 64.0))
        return clamp_int(b, STEER_BYTE_MIN, STEER_BYTE_MAX)

    def speed_pct_to_byte(self, speed_pct: int, turn_severity: float = 0.0) -> int:
        """Maps Speed 0..100% -> Tech FPV Car throttle byte (0x80 = stop, 0x89..0x95 = forward)."""
        s = clamp_int(speed_pct, 0, 100)
        if s <= 0:
            return BYTE_CENTER

        if self.tap_mode and self.mode != "dry_run":
            off_ms = self.tap_off_base_ms + 85.0 * max(0.0, min(1.0, turn_severity))
            cycle_ms = self.tap_on_ms + off_ms
            if ((time.perf_counter() * 1000.0) % cycle_ms) > self.tap_on_ms:
                return BYTE_CENTER  # Coast phase while keeping front wheels steered!

        frac = s / 100.0
        delta = int(round(self.min_fwd_byte - BYTE_CENTER + frac * (self.max_fwd_byte - self.min_fwd_byte)))
        if self.flip_throttle:
            return clamp_int(BYTE_CENTER - delta, 0x40, BYTE_CENTER)
        return clamp_int(BYTE_CENTER + delta, BYTE_CENTER, 0xD0)

    def send_command(self, wheel_pct: int, speed_pct: int, turn_severity: float = 0.0) -> str:
        w = clamp_int(wheel_pct, 0, 100)
        s = clamp_int(speed_pct, 0, 100)
        if self.mode != "dry_run" and not self.armed:
            s = 0

        s_byte = self.wheel_pct_to_byte(w)
        t_byte = self.speed_pct_to_byte(s, turn_severity=turn_severity)
        self.last_cmd = (clamp_int(w + self.steer_trim_pct, 0, 100), s)
        self.last_bytes = (s_byte, t_byte)
        self.last_packet = build_tech_fpv_packet(s_byte, t_byte)

        if self._sock is not None:
            try:
                self._sock.sendto(self.last_packet, (self.car_ip, self.control_port))
            except OSError:
                pass
        return f"W:{self.last_cmd[0]},S:{self.last_cmd[1]}"

    def send_raw_bytes(self, s_byte: int, t_byte: int) -> None:
        self.last_bytes = (s_byte, t_byte)
        self.last_packet = build_tech_fpv_packet(s_byte, t_byte)
        if self._sock is not None:
            try:
                self._sock.sendto(self.last_packet, (self.car_ip, self.control_port))
            except OSError:
                pass

    def emergency_stop(self) -> str:
        """Sends centered stop (0x80, 0x80) repeatedly so no UDP drop leaves the car moving."""
        self.armed = False
        self.last_cmd = (50, 0)
        self.last_bytes = (BYTE_CENTER, BYTE_CENTER)
        self.last_packet = build_tech_fpv_packet(BYTE_CENTER, BYTE_CENTER)
        if self._sock is not None:
            for _ in range(8):
                try:
                    self._sock.sendto(self.last_packet, (self.car_ip, self.control_port))
                except OSError:
                    break
                time.sleep(0.02)
        return "W:50,S:0"

    def close(self) -> None:
        self.emergency_stop()
        if self._sock is not None:
            self._sock.close()
            self._sock = None
