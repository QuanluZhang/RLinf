# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Feetech STS/HLS half-duplex UART driver for Microduck HD-1910-C001 servos.

Designed as a minimal, zero-dependency POSIX termios driver (500,000 bps on Radxa
Cubie A7Z ``/dev/ttyAS4``) so it can be embedded directly into standalone deployment
scripts or wrapped as a hardware backend inside ``rpent``.

Hardware safety contract (HD-1910 FW 3.46):
  - All 16-bit multi-byte registers are Little-Endian (STS/HLS protocol).
  - Never write ``128`` to Reg 40 (unsupported on FW 3.46); never touch EEPROM (< 40)
    during runtime control.
  - Keep ``Torque_Limit`` (Reg 48) ``<= 550`` on 5 V UBEC builds to prevent current-spike
    brownouts.
  - Always pre-write current positions before enabling torque (anti-jerk iron rule) and
    restore factory volatile SRAM PD ``(32, 40)`` + ``Torque_Enable = 0`` on exit.
"""

from __future__ import annotations

import math
import os
import select
import struct
import termios
import time

import numpy as np

SERIAL_PORT = "/dev/ttyAS4"

# Joint order matching the 14-dim RLinf/mjlab Microduck policy action & obs[6:20]
POLICY_IDS = [20, 21, 22, 23, 24, 30, 31, 32, 33, 10, 11, 12, 13, 14]
LEG_IDS = [20, 21, 22, 23, 24, 10, 11, 12, 13, 14]
MOUTH_ID = 34
ALL_IDS = POLICY_IDS + [MOUTH_ID]
JOINT_NAMES = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]

# Two 7-servo SYNC_READ groups achieve ~4.8 ms round-trip with 0 packet loss @ 500 kbps
READ_GROUPS = [POLICY_IDS[0:7], POLICY_IDS[7:14]]

# Pose B: Standard 57.3-deg '<' bird-leg zero pose matching HOME_FRAME_HD1910 (before --com-trim):
# hip_yaw=0, hip_roll=+/-5.0 deg, thigh=-32.5 deg, knee=57.3 deg, shin=+24.7 deg, neck=+17 deg, head=+13 deg
HOME_STEPS = np.array(
    [
        2048.0,  # 20 left_hip_yaw    (0.0 deg)
        2105.0,  # 21 left_hip_roll   (-5.0 deg)
        1678.0,  # 22 left_hip_pitch  (+32.5 deg from straight)
        1396.0,  # 23 left_knee       (+57.3 deg from straight)
        1767.0,  # 24 left_ankle      (+24.7 deg from straight)
        1855.0,  # 30 neck_pitch      (+17.0 deg)
        1900.0,  # 31 head_pitch      (+13.0 deg)
        2048.0,  # 32 head_yaw        (0.0 deg)
        2048.0,  # 33 head_roll       (0.0 deg)
        2048.0,  # 10 right_hip_yaw   (0.0 deg)
        1991.0,  # 11 right_hip_roll  (+5.0 deg)
        2418.0,  # 12 right_hip_pitch (-32.5 deg from straight)
        2700.0,  # 13 right_knee      (-57.3 deg from straight)
        2329.0,  # 14 right_ankle     (-24.7 deg from straight)
    ],
    dtype=np.float32,
)

# Safe per-joint relative delta clamps (rad) around trimmed HOME_STEPS
MAX_DELTA_RAD = np.array(
    [
        0.45,
        0.35,
        1.00,
        1.05,
        0.85,
        0.70,
        0.70,
        0.70,
        0.40,
        0.45,
        0.35,
        1.00,
        1.05,
        0.85,
    ],
    dtype=np.float32,
)

RAD_TO_STEP = 4096.0 / (2.0 * math.pi)
STEP_TO_RAD = (2.0 * math.pi) / 4096.0


def sts_checksum(body: bytes) -> int:
    """Compute Feetech STS/HLS packet checksum."""
    return (~sum(body)) & 0xFF


def parse_sts_frames(buf: bytes, target_set: set[int]) -> dict[int, int]:
    """Parse 2-byte Present_Position (Reg 56..57) status packets from a raw UART buffer."""
    found: dict[int, int] = {}
    i, n = 0, len(buf)
    while i + 6 <= n:
        if buf[i] == 0xFF and buf[i + 1] == 0xFF:
            sid = buf[i + 2]
            plen = buf[i + 3]
            total = 4 + plen
            if sid == 0xFE and i + total <= n:
                i += total
                continue
            if plen == 4 and i + 8 <= n:
                if sts_checksum(buf[i + 2 : i + 7]) == buf[i + 7]:
                    raw = buf[i + 5] | (buf[i + 6] << 8)
                    if raw & 0x8000:
                        raw = -(raw & 0x7FFF)
                    if sid in target_set:
                        found[sid] = raw
                    i += 8
                    continue
        i += 1
    return found


class FeetechBus:
    """Non-blocking 500 kbps UART bus client for 14 policy servos + 1 mouth servo."""

    def __init__(self, port: str = SERIAL_PORT, baud: int = termios.B500000) -> None:
        self.port = port
        self.fd: int | None = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self.fd)
        attrs[0] = attrs[1] = attrs[3] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | baud
        attrs[4] = attrs[5] = baud
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.read_miss = 0

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def _drain(self) -> None:
        assert self.fd is not None
        while True:
            r, _, _ = select.select([self.fd], [], [], 0)
            if not r:
                break
            try:
                if not os.read(self.fd, 256):
                    break
            except BlockingIOError:
                break

    def write_reg(self, sid: int, reg: int, data: bytes) -> None:
        """Write raw bytes to a single servo register (SRAM >= 40 recommended at runtime)."""
        assert self.fd is not None
        body = bytes([sid, len(data) + 3, 0x03, reg]) + data
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        time.sleep(0.0006)
        self._drain()

    def read_volt_temp(self, sid: int) -> tuple[float | None, int | None]:
        """Read Present_Voltage (Reg 62, x0.1 V) and Present_Temperature (Reg 63, deg C)."""
        assert self.fd is not None
        self._drain()
        body = bytes([sid, 4, 0x02, 62, 2])
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        buf = bytearray()
        t_end = time.perf_counter() + 0.015
        while time.perf_counter() < t_end:
            r, _, _ = select.select([self.fd], [], [], max(0.0, t_end - time.perf_counter()))
            if not r:
                break
            try:
                chunk = os.read(self.fd, 64)
                if chunk:
                    buf.extend(chunk)
                    i = 0
                    while i + 8 <= len(buf):
                        if (
                            buf[i] == 0xFF
                            and buf[i + 1] == 0xFF
                            and buf[i + 2] == sid
                            and buf[i + 3] == 4
                        ):
                            if sts_checksum(buf[i + 2 : i + 7]) == buf[i + 7]:
                                return buf[i + 5] * 0.1, buf[i + 6]
                        i += 1
            except BlockingIOError:
                pass
        return None, None

    def set_pd(self, kp: int = 32, kd: int = 40, leg_only: bool = False) -> None:
        """Write volatile SRAM PD gains (Reg 50=Kp, Reg 51=Kd) via SYNC_WRITE."""
        assert self.fd is not None
        kp = max(6, min(60, int(kp)))
        kd = max(10, min(100, int(kd)))
        ids = LEG_IDS if leg_only else POLICY_IDS
        params = bytearray([50, 2])
        for sid in ids:
            params.extend([sid, kp, kd])
        body = bytes([0xFE, len(params) + 2, 0x83]) + bytes(params)
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        time.sleep(0.001)
        self._drain()

    def ensure_factory_pd(self) -> None:
        """Restore factory HD-1910 volatile SRAM PD=(32, 40) on all policy servos."""
        self.set_pd(32, 40, leg_only=False)

    def set_all_torque_limits(self, body_limit: int = 550, mouth_limit: int = 200) -> None:
        """Write Torque_Limit (Reg 48, 0..1000) to all servos."""
        for sid in POLICY_IDS:
            self.write_reg(sid, 48, struct.pack("<H", max(0, min(1000, body_limit))))
        self.write_reg(MOUTH_ID, 48, struct.pack("<H", max(0, min(1000, mouth_limit))))

    def set_torque_enable(self, enable: bool) -> None:
        """Enable or release torque (Reg 40) across all 15 servos via SYNC_WRITE."""
        assert self.fd is not None
        val = 1 if enable else 0
        params = bytearray([40, 1])
        for sid in ALL_IDS:
            params.extend([sid, val])
        body = bytes([0xFE, len(params) + 2, 0x83]) + bytes(params)
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        time.sleep(0.001)
        self._drain()

    def sync_write_positions(self, id_pos_map: dict[int, float]) -> None:
        """Broadcast Goal_Position (Reg 42..43, Little-Endian) clamped to [250, 3845]."""
        assert self.fd is not None
        params = bytearray([42, 2])
        for sid, pos in id_pos_map.items():
            p = max(250, min(3845, int(round(pos))))
            params.extend([sid, p & 0xFF, (p >> 8) & 0xFF])
        body = bytes([0xFE, len(params) + 2, 0x83]) + bytes(params)
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))

    def sync_read_positions(self, fallback: dict[int, float]) -> dict[int, float]:
        """Read all 14 policy joint positions in two 7-servo SYNC_READ transactions (~4.8 ms)."""
        assert self.fd is not None
        out = dict(fallback)
        for grp in READ_GROUPS:
            self._drain()
            params = bytes([56, 2] + grp)
            body = bytes([0xFE, len(params) + 2, 0x82]) + params
            os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
            target_set = set(grp)
            buf = bytearray()
            found: dict[int, int] = {}
            t_end = time.perf_counter() + 0.0055
            while len(found) < len(grp):
                rem = t_end - time.perf_counter()
                if rem <= 0:
                    break
                r, _, _ = select.select([self.fd], [], [], rem)
                if r:
                    try:
                        chunk = os.read(self.fd, 128)
                        if chunk:
                            buf.extend(chunk)
                            found = parse_sts_frames(buf, target_set)
                    except BlockingIOError:
                        pass
            if len(found) < len(grp):
                self.read_miss += len(grp) - len(found)
            out.update(found)
        return out


def ramp_to_pose(
    bus: FeetechBus,
    cur_map: dict[int, float],
    target_map: dict[int, float],
    duration: float = 3.0,
) -> dict[int, float]:
    """Cosine-interpolate smoothly from current servo positions to ``target_map``.

    Pre-writes ``cur_map`` before enabling torque to guarantee zero startup jerk.
    """
    steps = max(10, int(duration * 50))
    start_map = dict(cur_map)
    bus.sync_write_positions(start_map)
    time.sleep(0.01)
    bus.set_torque_enable(True)
    for k in range(1, steps + 1):
        alpha = 0.5 * (1.0 - math.cos(math.pi * k / steps))
        cmd = {
            sid: start_map.get(sid, 2048.0)
            + alpha * (target_map.get(sid, 2048.0) - start_map.get(sid, 2048.0))
            for sid in ALL_IDS
        }
        bus.sync_write_positions(cmd)
        time.sleep(duration / steps)
    return bus.sync_read_positions(target_map)
