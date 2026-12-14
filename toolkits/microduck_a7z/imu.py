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

"""LSM6DSV16X 6-axis IMU I2C driver with complementary filter for Microduck trunk.

Body-frame convention (verified 3-axis against MuJoCo ``trunk_base`` via ``check_imu_axes.py``):
  - ``+X`` forward, ``+Y`` left, ``+Z`` up.
  - Pitching nose down -> ``Wy > 0`` and ``proj_g[0] > 0``.
  - Rolling right shoulder down -> ``Wx > 0`` and ``proj_g[1] < 0``.
  - Yawing left (CCW from above) -> ``Wz > 0``.

Includes automatic single-frame I2C retry, fallback to the previous valid sample on
transient DuPont-wire EMI glitches, automatic re-initialization after 5 consecutive
errors, and safety exception after 25 consecutive errors (0.5 s @ 50 Hz).
"""

from __future__ import annotations

import fcntl
import math
import os
import struct
import time

import numpy as np

I2C_DEV = "/dev/i2c-7"
I2C_ADDR = 0x6A
I2C_SLAVE = 0x0703


class TrunkIMU:
    """I2C LSM6DSV16X reader + 6-axis complementary filter (gyro + projected gravity)."""

    def __init__(
        self,
        dev: str = I2C_DEV,
        addr: int = I2C_ADDR,
        gyro_ema_alpha: float = 0.45,
    ) -> None:
        self.dev = dev
        self.addr = addr
        self.gyro_ema_alpha = float(gyro_ema_alpha)
        self.fd: int | None = None
        self.i2c_err = 0
        self.consec_err = 0
        self.last_gb = np.zeros(3, dtype=np.float32)
        self.last_ab = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._open_and_init()
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.grav_bias = np.zeros(2, dtype=np.float32)
        self.g_est = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.gyro_ema = np.zeros(3, dtype=np.float32)

    def _open_and_init(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None
        self.fd = os.open(self.dev, os.O_RDWR)
        fcntl.ioctl(self.fd, I2C_SLAVE, self.addr)
        self._write_reg(0x12, 0x44)  # BDU=1, IF_INC=1
        self._write_reg(0x10, 0x06)  # 120 Hz accel
        self._write_reg(0x11, 0x06)  # 120 Hz gyro
        self._write_reg(0x15, 0x04)  # +/-2000 dps (70 mdps/LSB)
        self._write_reg(0x17, 0x00)  # +/-2 g (0.061 mg/LSB)
        time.sleep(0.03)

    def _write_reg(self, reg: int, val: int) -> None:
        assert self.fd is not None
        os.write(self.fd, bytes([reg, val]))

    def close(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    def read_raw_body(self) -> tuple[np.ndarray, np.ndarray]:
        """Read 12-byte gyro+accel burst mapped to MuJoCo body frame ``(rad/s, g)``."""
        assert self.fd is not None
        for attempt in range(2):
            try:
                os.write(self.fd, b"\x22")
                data = os.read(self.fd, 12)
                if len(data) != 12:
                    raise OSError("short I2C read")
                gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", data)
                g_scale = 0.070 * (math.pi / 180.0)
                a_scale = 0.000061035
                gyro_body = np.array(
                    [-gx * g_scale, -gy * g_scale, gz * g_scale], dtype=np.float32
                )
                acc_body = np.array(
                    [-ax * a_scale, -ay * a_scale, az * a_scale], dtype=np.float32
                )
                self.last_gb = gyro_body
                self.last_ab = acc_body
                self.consec_err = 0
                return gyro_body, acc_body
            except OSError:
                if attempt == 0:
                    time.sleep(0.0005)
        self.i2c_err += 1
        self.consec_err += 1
        if self.consec_err == 5:
            try:
                self._open_and_init()
            except OSError:
                pass
        elif self.consec_err >= 25:
            raise OSError("IMU I2C disconnected for 25 consecutive frames; check wiring.")
        return self.last_gb.copy(), self.last_ab.copy()

    def calibrate(self, samples: int = 40) -> np.ndarray:
        """Estimate static gyro bias and mounting tilt offset while stationary on flat ground."""
        g_sum = np.zeros(3, dtype=np.float64)
        p_sum = np.zeros(3, dtype=np.float64)
        for _ in range(samples):
            gb, ab = self.read_raw_body()
            norm = max(1e-4, float(np.linalg.norm(ab)))
            g_sum += gb
            p_sum += -ab / norm
            time.sleep(0.015)
        self.gyro_bias = (g_sum / samples).astype(np.float32)
        p_avg = (p_sum / samples).astype(np.float32)
        p_avg /= max(1e-4, float(np.linalg.norm(p_avg)))
        if abs(p_avg[0]) < 0.22 and abs(p_avg[1]) < 0.22:
            self.grav_bias = p_avg[:2].copy()
            self.g_est = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            # Refuse to zero out a badly tilted robot so startup tilt guard catches it
            self.grav_bias = np.zeros(2, dtype=np.float32)
            self.g_est = p_avg.copy()
        self.gyro_ema[:] = 0.0
        return p_avg

    def read_fused(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(filtered_body_gyro, projected_gravity)`` at control step ``dt``."""
        gb, ab = self.read_raw_body()
        gyro = gb - self.gyro_bias
        a = self.gyro_ema_alpha
        self.gyro_ema = a * gyro + (1.0 - a) * self.gyro_ema

        acc_norm = float(np.linalg.norm(ab))
        if acc_norm > 1e-4:
            g_acc = -ab / acc_norm
            g_acc[0] -= self.grav_bias[0]
            g_acc[1] -= self.grav_bias[1]
            xy_sq = float(g_acc[0] ** 2 + g_acc[1] ** 2)
            if xy_sq < 0.99:
                g_acc[2] = -math.sqrt(1.0 - xy_sq) if g_acc[2] <= 0 else math.sqrt(1.0 - xy_sq)
            else:
                g_acc /= float(np.linalg.norm(g_acc))
        else:
            g_acc = self.g_est.copy()

        g_pred = self.g_est - np.cross(gyro, self.g_est) * dt
        g_pred /= max(1e-4, float(np.linalg.norm(g_pred)))
        alpha_acc = 0.04 if (0.75 < acc_norm < 1.25) else 0.005
        self.g_est = (1.0 - alpha_acc) * g_pred + alpha_acc * g_acc
        self.g_est /= max(1e-4, float(np.linalg.norm(self.g_est)))
        return self.gyro_ema.copy(), self.g_est.copy()
