#!/usr/bin/env python3
"""Zero-torque 3-axis IMU sign & parity verifier against MuJoCo (X=fwd, Y=left, Z=up)."""
import fcntl
import math
import os
import struct
import time
import numpy as np

I2C_DEV = "/dev/i2c-7"
I2C_ADDR = 0x6A
I2C_SLAVE = 0x0703


def open_imu():
    fd = os.open(I2C_DEV, os.O_RDWR)
    fcntl.ioctl(fd, I2C_SLAVE, I2C_ADDR)
    for r, v in [(0x12, 0x44), (0x10, 0x06), (0x11, 0x06), (0x15, 0x04), (0x17, 0x00)]:
        os.write(fd, bytes([r, v]))
    time.sleep(0.05)
    return fd


def read_raw(fd):
    os.write(fd, b"\x22")
    gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", os.read(fd, 12))
    g_s = 0.070 * (math.pi / 180.0)
    a_s = 0.000061035
    return (
        np.array([gx * g_s, gy * g_s, gz * g_s], dtype=np.float64),
        np.array([ax * a_s, ay * a_s, az * a_s], dtype=np.float64),
    )


def sample_motion(fd, g_bias, prompt, dur=2.2):
    input(f"\n>>> {prompt}（准备好按【回车】，随后在 {dur:.1f} 秒内完成动作）...")
    gs, accs = [], []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < dur:
        g, a = read_raw(fd)
        gs.append(g - g_bias)
        accs.append(a)
        time.sleep(0.015)
    gs = np.array(gs)
    accs = np.array(accs)
    # Peak signed gyro on each raw axis
    peak_g = [float(gs[np.argmax(np.abs(gs[:, i])), i]) for i in range(3)]
    end_a = accs[-15:].mean(axis=0)
    end_a_norm = end_a / max(1e-6, float(np.linalg.norm(end_a)))
    # Current mapping in step5: body = [-x, -y, +z], proj_g = -acc_body
    pg_cur = np.array([end_a_norm[0], end_a_norm[1], -end_a_norm[2]])
    w_cur = np.array([-peak_g[0], -peak_g[1], peak_g[2]])
    print(f"  RAW chip peak_gyro (rad/s): [{peak_g[0]:+.2f}, {peak_g[1]:+.2f}, {peak_g[2]:+.2f}]")
    print(f"  RAW chip end_acc   (g)    : [{end_a_norm[0]:+.3f}, {end_a_norm[1]:+.3f}, {end_a_norm[2]:+.3f}]")
    print(f"  当前脚本映射 W_body        : [{w_cur[0]:+.2f}, {w_cur[1]:+.2f}, {w_cur[2]:+.2f}]")
    print(f"  当前脚本映射 proj_g        : [{pg_cur[0]:+.3f}, {pg_cur[1]:+.3f}, {pg_cur[2]:+.3f}]")
    return peak_g, end_a_norm, w_cur, pg_cur


def main():
    fd = open_imu()
    try:
        input(">>> 0) 把鸭子【水平端平静止】，按【回车】测零偏...")
        gs, accs = [], []
        for _ in range(40):
            g, a = read_raw(fd)
            gs.append(g); accs.append(a); time.sleep(0.015)
        g_bias = np.mean(gs, axis=0)
        a0 = np.mean(accs, axis=0)
        print(f"静止 RAW acc={np.round(a0, 3)} g, gyro_bias={np.round(g_bias, 4)} rad/s")

        # 1. Pitch forward (nose down)
        _, _, w1, pg1 = sample_motion(fd, g_bias, "1) 把鸭子【往前低头倾斜 ~35°】(鼻子朝下)并保持")
        ok1 = (w1[1] > 0.3) and (pg1[0] > 0.25)
        print(f"  [期望: Wy > +0.3 且 proj_gx > +0.25] -> {'PASS' if ok1 else 'MISMATCH!'}")

        # 2. Roll right (right shoulder down)
        _, _, w2, pg2 = sample_motion(fd, g_bias, "2) 回正后，把鸭子【向右歪倒 ~35°】(鸭子右腿/右肩朝下)并保持")
        ok2 = (w2[0] > 0.3) and (pg2[1] < -0.25)
        print(f"  [期望: Wx > +0.3 且 proj_gy < -0.25] -> {'PASS' if ok2 else 'MISMATCH!'}")

        # 3. Yaw left (CCW from above)
        _, _, w3, pg3 = sample_motion(fd, g_bias, "3) 回正后，把鸭子【原地向左转 ~60°】(从上往下看逆时针)")
        ok3 = (w3[2] > 0.3)
        print(f"  [期望: Wz > +0.3] -> {'PASS' if ok3 else 'MISMATCH!'}")
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
