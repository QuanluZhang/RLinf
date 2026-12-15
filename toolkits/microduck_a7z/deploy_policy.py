#!/usr/bin/env python3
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

"""50 Hz ONNX closed-loop deployment runtime for Microduck HD-1910 on Radxa Cubie A7Z.

Matches ``Mjlab-Velocity-Flat-MicroDuck-HD1910`` 1:1:
  - 2-group Feetech SYNC_READ (~4.8 ms, 0 miss @ 500 kbps UART4) via ``bus.py``.
  - 120 Hz LSM6DSV16X complementary filter (~0.85 ms, auto-retry) via ``imu.py``.
  - 61D -> 14D ONNX Runtime CPU inference (~0.39 ms on Cortex-A76/A55).
  - Strict safety: ``Torque_Limit <= 550``, tilt guard on start, fall cutoff,
    per-step slew-rate limiter, 50 Hz flight blackbox trace recorder, and
    guaranteed factory PD ``(32, 40)`` + torque release on exit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import sys
import termios
import time
import tty
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Support both `python3 -m toolkits.microduck_a7z.deploy_policy` and direct script execution
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from bus import (  # noqa: E402
    HOME_STEPS,
    MAX_DELTA_RAD,
    MOUTH_ID,
    POLICY_IDS,
    RAD_TO_STEP,
    SERIAL_PORT,
    STEP_TO_RAD,
    FeetechBus,
    ramp_to_pose,
)
from imu import I2C_ADDR, I2C_DEV, TrunkIMU  # noqa: E402

DEFAULT_ONNX = "/home/radxa/microduck_policies/hd1910_walk_stand.onnx"
DEFAULT_SIGNS = str(_THIS_DIR / "configs" / "microduck_signs.json")


def get_key_nonblock() -> str | None:
    r, _, _ = select.select([sys.stdin], [], [], 0)
    if not r:
        return None
    ch = os.read(sys.stdin.fileno(), 8)
    if not ch:
        return None
    if ch == b"\x1b":
        return "ESC"
    try:
        return ch.decode("utf-8", errors="ignore")[0]
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="50 Hz ONNX deployment controller for Feetech HD-1910 Microduck on Cubie A7Z."
    )
    ap.add_argument("--onnx", default=DEFAULT_ONNX, help="Path to exported ONNX policy.")
    ap.add_argument("--signs", default=DEFAULT_SIGNS, help="Path to 14-joint sign JSON.")
    ap.add_argument("--port", default=SERIAL_PORT, help="Feetech UART device (default: /dev/ttyAS4).")
    ap.add_argument("--i2c-dev", default=I2C_DEV, help="IMU I2C bus device (default: /dev/i2c-7).")
    ap.add_argument("--trace-out", default="/home/radxa/last_run_trace.json", help="50 Hz flight trace JSON path.")
    ap.add_argument("--gain", type=float, default=0.65, help="Overall action amplitude scale (live keys: - / =).")
    ap.add_argument("--action-scale", type=float, default=0.50, help="Must match training joint_pos.scale.")
    ap.add_argument("--action-clip", type=float, default=1.50, help="Must match training joint_pos.clip.")
    ap.add_argument("--head-gain", type=float, default=0.80, help="Neck/head action scale (live keys: T / G).")
    ap.add_argument("--ema", type=float, default=0.50, help="Action EMA smoothing factor (live keys: [ / ]).")
    ap.add_argument("--max-slew-deg", type=float, default=4.5, help="Per-step command slew limit in degrees.")
    ap.add_argument("--hw-kp", type=int, default=12, help="Leg servo volatile SRAM Kp (live keys: 1 / 2).")
    ap.add_argument("--hw-kd", type=int, default=60, help="Leg servo volatile SRAM Kd (live keys: 3 / 4).")
    ap.add_argument("--com-trim", type=float, default=4.0, help="COM backward shift in deg (live keys: U / O).")
    ap.add_argument("--cruise-bias", type=float, default=0.35, help="Walk-cruise upright ankle-bias cancel ratio.")
    ap.add_argument("--yaw-kp", type=float, default=0.55, help="Closed-loop heading-hold P gain (rad/s per rad).")
    ap.add_argument("--yaw-kd", type=float, default=0.12, help="Closed-loop heading-hold D gain on low-pass Wz.")
    ap.add_argument("--no-yaw-hold", action="store_true", help="Disable closed-loop gyro straight-line heading hold.")
    ap.add_argument("--no-ankle-bias-cancel", action="store_true", help="Disable automatic upright ankle bias cancel.")
    ap.add_argument("--tlim", type=int, default=550, help="Body servo Torque_Limit Reg 48 (keep <= 550 for UBEC safety).")
    args = ap.parse_args()

    signs_path = args.signs if os.path.exists(args.signs) else "/home/radxa/microduck_signs.json"
    with open(signs_path, "r") as f:
        signs = np.array([1.0 if x > 0 else -1.0 for x in json.load(f)], dtype=np.float32)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Measure baked-in upright ankle preload (0 deg for COM-aligned policies; nonzero if sim COM lagged real COM)
    ankle_bias = np.zeros(14, dtype=np.float32)
    if not args.no_ankle_bias_cancel:
        obs_up = np.zeros((1, 61), dtype=np.float32)
        obs_up[0, 5] = -1.0
        raw_up = sess.run(None, {"obs": obs_up})[0][0].astype(np.float32)
        up_rad = float(args.action_scale) * np.clip(raw_up, -float(args.action_clip), float(args.action_clip))
        ankle_bias[4] = up_rad[4]
        ankle_bias[13] = up_rad[13]
        print(
            f"[零点踝偏置抵消] 检测到策略竖直踝偏置 L={math.degrees(ankle_bias[4]):+.1f}°, "
            f"R={math.degrees(ankle_bias[13]):+.1f}° -> 已自动归零"
        )

    bus = FeetechBus(args.port)
    imu = TrunkIMU(args.i2c_dev, I2C_ADDR)
    old_term = None

    try:
        bus.set_torque_enable(False)
        bus.ensure_factory_pd()
        bus.set_pd(args.hw_kp, args.hw_kd, leg_only=True)
        bus.set_all_torque_limits(body_limit=args.tlim, mouth_limit=200)

        com_trim_deg = float(args.com_trim)

        def get_trimmed_home(trim_deg: float | None = None) -> np.ndarray:
            td = com_trim_deg if trim_deg is None else float(trim_deg)
            h = HOME_STEPS.copy()
            d_rad = math.radians(td)
            # +d_rad shifts feet forward (COM backward) while keeping feet flat on the ground:
            # left: hip_pitch (-d), ankle (+d); right mirrored: hip_pitch (+d), ankle (-d)
            h[2] += signs[2] * (-d_rad) * RAD_TO_STEP
            h[4] += signs[4] * (+d_rad) * RAD_TO_STEP
            h[11] += signs[11] * (+d_rad) * RAD_TO_STEP
            h[13] += signs[13] * (-d_rad) * RAD_TO_STEP
            return h

        def make_home_map() -> dict[int, float]:
            h = get_trimmed_home()
            m = {POLICY_IDS[i]: float(h[i]) for i in range(14)}
            m[MOUTH_ID] = 2048.0
            return m

        v, tc = bus.read_volt_temp(22)
        if v is not None:
            print(
                f"[开机体检] 电池电压={v:.1f}V, 舵机温度={tc}C, 限扭={args.tlim}, "
                f"腿PD=({args.hw_kp},{args.hw_kd}), 重心后移={com_trim_deg:+.0f}°, "
                f"ONNX={os.path.basename(args.onnx)}"
            )
            if v < 6.8:
                print("  [警告] 电池电压偏低 (<6.8V)，动态行走建议先充电至 7.6V~8.4V！")

        home_map = make_home_map()
        cur_pos = bus.sync_read_positions(home_map)

        input(f"\n>>> 1) 请双手轻托鸭子，按【回车】在 3.0 秒内柔顺进入 '<' 鸟腿站姿 (重心后移 {com_trim_deg:+.0f}°)...")
        cur_pos = ramp_to_pose(bus, cur_pos, home_map, duration=3.0)

        input(">>> 2) 放到【防滑桌面】确认松手独立站稳后，按【回车】锁定 IMU 零点...")
        p_base = imu.calibrate(samples=40)
        print(f"6轴滤波零点已锁定: proj_grav={np.array2string(p_base, precision=3)}")

        print("\n======== Microduck HD-1910 · 50 Hz ONNX 策略部署 ========")
        print("  [Space]: 切入策略 STAND 自平衡 (行走中按 Space 立即刹停回 STAND)")
        print("  [W / S]: 前进 / 后退 (每次 ±0.06 m/s)              | [A / D]: 左/右微调转向 (±0.15)")
        print("  [Q / E]: 左横移 / 右横移 (±0.05 m/s)               | [Z]: 速度归零原地站立")
        print("  [U / O]: 重心后移 / 前移 (±1° 髋踝联动，HOME_LOCK 下也能实时调，调完按 [I] 重锁 IMU)")
        print(f"  [- / =]: 调增益 gain (当前 {args.gain:.2f}，原生 1.00)     | [[ / ]]: 调平滑 ema (当前 {args.ema:.2f})")
        print(f"  [1 / 2]: 实时调腿部硬件 Kp (±2，当前 {args.hw_kp})        | [3 / 4]: 实时调腿部硬件 Kd (±5，当前 {args.hw_kd})")
        print(
            f"  [T / G]: 调头部增益 head_gain (当前 {args.head_gain:.2f})     | "
            f"[H]: 开关直线航向锁 (当前 {'开' if not args.no_yaw_hold else '关'})"
        )
        print("  [I]: 重锁 IMU 零点 | [X]: 退回 HOME_LOCK | [R]: 防摔断扭后恢复 | [P / Esc / Ctrl+C]: 卸力退出并恢复原厂PD")

        old_term = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())

        mode = "HOME_LOCK"
        gain = float(args.gain)
        head_gain = float(args.head_gain)
        ema = float(args.ema)
        hw_kp = int(args.hw_kp)
        hw_kd = int(args.hw_kd)
        vx, vy, vyaw = 0.0, 0.0, 0.0
        yaw_hold = not args.no_yaw_hold
        yaw_err = 0.0
        wz_lpf = 0.0
        vyaw_eff = 0.0
        fade_in = 0.0
        stand_bias_w = 1.0
        was_walking = False
        walk_kick_rem = 0.0
        dq_ema = np.zeros(14, dtype=np.float32)

        raw_init = np.array([cur_pos[sid] for sid in POLICY_IDS], dtype=np.float32)
        q_prev = signs * (raw_init - get_trimmed_home()) * STEP_TO_RAD
        last_action = np.zeros(14, dtype=np.float32)
        ema_action = np.zeros(14, dtype=np.float32)
        prev_cmd_q = np.zeros(14, dtype=np.float32)
        max_slew_rad = math.radians(float(args.max_slew_deg))
        obs = np.zeros((1, 61), dtype=np.float32)
        proj_g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        flight_log: deque = deque(maxlen=50)
        full_trace: deque = deque(maxlen=1000)

        dt_target = 0.020
        t_prev = time.perf_counter()
        loop_cnt = 0

        def enter_policy() -> bool:
            nonlocal mode, fade_in, yaw_err, wz_lpf, vyaw_eff
            if abs(proj_g[0]) > 0.12 or abs(proj_g[1]) > 0.12:
                print(
                    f"\n[拦截] 当前 IMU 偏斜 g=({proj_g[0]:+.2f},{proj_g[1]:+.2f})，"
                    "请先放平桌面按 [I] 重锁 IMU！"
                )
                return False
            mode = "POLICY"
            fade_in = 0.0
            yaw_err = 0.0
            wz_lpf = 0.0
            vyaw_eff = 0.0
            last_action[:] = 0.0
            ema_action[:] = 0.0
            prev_cmd_q[:] = 0.0
            flight_log.clear()
            return True

        while True:
            t_loop = time.perf_counter()
            dt = max(0.010, min(0.050, t_loop - t_prev))
            t_prev = t_loop

            ch = get_key_nonblock()
            if ch is not None:
                c = ch.lower() if ch != "ESC" else "esc"
                if c in ("p", "esc", "\x03"):
                    print("\n收到退出指令...")
                    break
                elif ch == " ":
                    if mode == "POLICY" and (abs(vx) > 1e-3 or abs(vy) > 1e-3 or abs(vyaw) > 1e-3):
                        vx = vy = vyaw = 0.0
                    elif mode != "FALLEN":
                        if enter_policy():
                            vx = vy = vyaw = 0.0
                elif c == "w" and mode != "FALLEN":
                    if mode == "POLICY" or enter_policy():
                        vx = min(0.30, round(vx + 0.06, 2))
                elif c == "s" and mode != "FALLEN":
                    if mode == "POLICY" or enter_policy():
                        vx = max(-0.30, round(vx - 0.06, 2))
                elif c == "a" and mode != "FALLEN":
                    if mode == "POLICY" or enter_policy():
                        vyaw = min(0.75, round(vyaw + 0.15, 2))
                elif c == "d" and mode != "FALLEN":
                    if mode == "POLICY" or enter_policy():
                        vyaw = max(-0.75, round(vyaw - 0.15, 2))
                elif c == "q" and mode != "FALLEN":
                    if mode == "POLICY" or enter_policy():
                        vy = min(0.15, round(vy + 0.05, 2))
                elif c == "e" and mode != "FALLEN":
                    if mode == "POLICY" or enter_policy():
                        vy = max(-0.15, round(vy - 0.05, 2))
                elif c == "z":
                    vx = vy = vyaw = 0.0
                elif ch == "-":
                    gain = max(0.30, round(gain - 0.05, 2))
                elif ch in ("=", "+"):
                    gain = min(1.00, round(gain + 0.05, 2))
                elif ch == "[":
                    ema = max(0.15, round(ema - 0.05, 2))
                elif ch == "]":
                    ema = min(1.00, round(ema + 0.05, 2))
                elif c == "u":
                    com_trim_deg = min(12.0, round(com_trim_deg + 1.0, 1))
                elif c == "o":
                    com_trim_deg = max(-6.0, round(com_trim_deg - 1.0, 1))
                elif c == "t":
                    head_gain = min(1.00, round(head_gain + 0.10, 2))
                elif c == "g":
                    head_gain = max(0.00, round(head_gain - 0.10, 2))
                elif c == "h":
                    yaw_hold = not yaw_hold
                    yaw_err = 0.0
                    wz_lpf = 0.0
                elif ch == "1":
                    hw_kp = max(8, hw_kp - 2)
                    bus.set_pd(hw_kp, hw_kd, leg_only=True)
                elif ch == "2":
                    hw_kp = min(40, hw_kp + 2)
                    bus.set_pd(hw_kp, hw_kd, leg_only=True)
                elif ch == "3":
                    hw_kd = max(15, hw_kd - 5)
                    bus.set_pd(hw_kp, hw_kd, leg_only=True)
                elif ch == "4":
                    hw_kd = min(90, hw_kd + 5)
                    bus.set_pd(hw_kp, hw_kd, leg_only=True)
                elif c == "x" and mode != "FALLEN":
                    mode = "HOME_LOCK"
                    vx = vy = vyaw = 0.0
                    yaw_err = 0.0
                    wz_lpf = 0.0
                    vyaw_eff = 0.0
                elif c == "i" and mode != "FALLEN":
                    p_base = imu.calibrate(samples=30)
                    print(f"\n[IMU 重锁] proj_grav={np.array2string(p_base, precision=3)}")
                elif c == "r" and mode == "FALLEN":
                    print("\n正在柔顺恢复 '<' 鸟腿站姿... 恢复后请放平桌面先按 [I] 重锁 IMU，再按 [Space] 启动！")
                    home_map = make_home_map()
                    cur_pos = bus.sync_read_positions(home_map)
                    cur_pos = ramp_to_pose(bus, cur_pos, home_map, duration=2.0)
                    bus.set_pd(hw_kp, hw_kd, leg_only=True)
                    raw_init = np.array([cur_pos[sid] for sid in POLICY_IDS], dtype=np.float32)
                    q_prev = signs * (raw_init - get_trimmed_home()) * STEP_TO_RAD
                    dq_ema[:] = 0.0
                    prev_cmd_q[:] = 0.0
                    mode = "HOME_LOCK"
                    vx = vy = vyaw = 0.0
                    yaw_err = 0.0
                    wz_lpf = 0.0
                    vyaw_eff = 0.0

            cur_home = get_trimmed_home()
            cur_pos = bus.sync_read_positions(cur_pos)
            gyro, proj_g = imu.read_fused(dt)
            raw_steps = np.array([cur_pos[sid] for sid in POLICY_IDS], dtype=np.float32)
            q_rel = signs * (raw_steps - cur_home) * STEP_TO_RAD
            dq_raw = np.clip((q_rel - q_prev) / dt, -10.0, 10.0).astype(np.float32)
            dq_ema = 0.50 * dq_raw + 0.50 * dq_ema
            dq = dq_ema
            q_prev = q_rel

            if mode == "POLICY":
                if abs(proj_g[0]) > 0.62 or abs(proj_g[1]) > 0.62 or proj_g[2] > -0.45:
                    bus.set_torque_enable(False)
                    mode = "FALLEN"
                    print("\n[防摔断扭] 倾角过大已卸力! 失稳前 1.0 秒黑匣子轨迹：")
                    snap = list(flight_log)
                    for idx_s in [0, 15, 30, 42, len(snap) - 1]:
                        if 0 <= idx_s < len(snap):
                            ts, g_s, w_s, q_s, _ = snap[idx_s]
                            print(
                                f"  {ts - snap[-1][0]:+5.2f}s: grav=({g_s[0]:+.2f},{g_s[1]:+.2f}) Wy={w_s[1]:+.2f} | "
                                f"髋=({math.degrees(q_s[2]):+.1f},{math.degrees(q_s[11]):+.1f}) "
                                f"膝=({math.degrees(q_s[3]):+.1f},{math.degrees(q_s[12]):+.1f}) "
                                f"踝=({math.degrees(q_s[4]):+.1f},{math.degrees(q_s[13]):+.1f})"
                            )
                    print("扶正放稳后按 [R] 恢复，或按 [P] 退出。")
                    continue

                fade_in = min(1.0, fade_in + 0.08)
                # Closed-loop gyro heading hold when walking straight (vyaw == 0):
                # low-pass filtered Wz + gentle +/-0.28 clamp trims steady drift without jerking steps.
                wz_lpf = 0.15 * float(gyro[2]) + 0.85 * wz_lpf
                if yaw_hold and abs(vyaw) < 1e-3 and (abs(vx) > 0.05 or abs(vy) > 0.02):
                    yaw_err = float(np.clip(yaw_err + float(gyro[2]) * dt, -0.8, 0.8))
                    vyaw_eff = float(
                        np.clip(-float(args.yaw_kp) * yaw_err - float(args.yaw_kd) * wz_lpf, -0.28, 0.28)
                    )
                else:
                    yaw_err = 0.0
                    vyaw_eff = vyaw

                obs[0, 0:3] = gyro
                obs[0, 3:6] = proj_g
                obs[0, 6:20] = q_rel
                obs[0, 20:34] = dq
                obs[0, 34:48] = last_action
                obs[0, 48:51] = [vx, vy, vyaw_eff]
                obs[0, 51:55] = 0.0
                obs[0, 55:61] = 0.0

                raw_act = sess.run(None, {"obs": obs})[0][0].astype(np.float32)
                last_action = raw_act.copy()
                clipped_act = np.clip(raw_act, -float(args.action_clip), float(args.action_clip))
                ema_action = ema * clipped_act + (1.0 - ema) * ema_action

                # Hybrid upright ankle bias cancel (for COM-aligned v4 policies ankle_bias is ~0 deg)
                is_cmd_zero = abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(vyaw) < 1e-3
                if is_cmd_zero:
                    was_walking = False
                    walk_kick_rem = 0.0
                    target_bias_w = 1.0
                else:
                    if vx >= 0.15 and not was_walking:
                        was_walking = True
                        walk_kick_rem = 0.85
                    if walk_kick_rem > 0.0:
                        walk_kick_rem = max(0.0, walk_kick_rem - dt)
                        target_bias_w = 0.0
                    else:
                        if vx >= 0.22:
                            target_bias_w = max(0.0, float(args.cruise_bias) - 0.15)
                        elif vx >= 0.15:
                            target_bias_w = float(args.cruise_bias)
                        else:
                            target_bias_w = 1.0
                if stand_bias_w < target_bias_w:
                    stand_bias_w = min(target_bias_w, stand_bias_w + 0.06)
                else:
                    stand_bias_w = max(target_bias_w, stand_bias_w - 0.06)

                scaled_act = float(args.action_scale) * ema_action - stand_bias_w * ankle_bias
                scaled_act[5:9] *= head_gain
                desired_q_rel = np.clip(fade_in * gain * scaled_act, -MAX_DELTA_RAD, MAX_DELTA_RAD)
                delta_step = np.clip(desired_q_rel - prev_cmd_q, -max_slew_rad, max_slew_rad)
                cmd_q_rel = prev_cmd_q + delta_step
                prev_cmd_q = cmd_q_rel.copy()

                target_steps = cur_home + signs * cmd_q_rel * RAD_TO_STEP
                cmd_map = {POLICY_IDS[i]: float(target_steps[i]) for i in range(14)}
                cmd_map[MOUTH_ID] = 2048.0
                bus.sync_write_positions(cmd_map)

                flight_log.append((t_loop, proj_g.copy(), gyro.copy(), q_rel.copy(), cmd_q_rel.copy()))
                full_trace.append(
                    {
                        "t": round(t_loop, 4),
                        "v": [round(vx, 2), round(vy, 2), round(vyaw_eff, 2)],
                        "g": [round(float(x), 4) for x in proj_g],
                        "w": [round(float(x), 4) for x in gyro],
                        "q": [round(float(x), 4) for x in q_rel],
                        "dq": [round(float(x), 3) for x in dq],
                        "cmd": [round(float(x), 4) for x in cmd_q_rel],
                        "raw": [round(float(x), 4) for x in raw_act],
                    }
                )

            elif mode == "HOME_LOCK":
                lock_map = {POLICY_IDS[i]: float(cur_home[i]) for i in range(14)}
                lock_map[MOUTH_ID] = 2048.0
                bus.sync_write_positions(lock_map)

            loop_ms = (time.perf_counter() - t_loop) * 1000.0
            loop_cnt += 1
            if loop_cnt % 5 == 0:
                tag = "WALK" if (mode == "POLICY" and (abs(vx) > 0 or abs(vy) > 0 or abs(vyaw) > 0)) else mode
                yh_str = f"yh={math.degrees(yaw_err):+3.0f}°" if yaw_hold else "yh=OFF"
                sys.stdout.write(
                    f"\r[{tag:9s}] v=({vx:+.2f},{vy:+.2f},{vyaw_eff:+.2f}) g=({proj_g[0]:+.2f},{proj_g[1]:+.2f}) | "
                    f"{yh_str} tr={com_trim_deg:+.0f} gn={gain:.2f} | "
                    f"{loop_ms:4.1f}ms miss={bus.read_miss} i2c={imu.i2c_err}  "
                )
                sys.stdout.flush()

            rem = dt_target - (time.perf_counter() - t_loop)
            if rem > 0:
                time.sleep(rem)

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C 退出...")
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_term)
        if len(full_trace) >= 5 and args.trace_out:
            try:
                with open(args.trace_out, "w") as f:
                    json.dump(list(full_trace), f)
                print(f"\n[已保存完整 50Hz 轨迹 ({len(full_trace)} 帧) 到 {args.trace_out}]")
            except OSError as exc:
                print(f"\n[警告] 轨迹保存失败: {exc}")
        if len(flight_log) >= 5:
            print("\n[最近 1.0 秒飞行黑匣子摘要]")
            snap = list(flight_log)
            for idx_s in [0, len(snap) // 3, (2 * len(snap)) // 3, len(snap) - 1]:
                ts, g_s, w_s, q_s, _ = snap[idx_s]
                print(
                    f"  {ts - snap[-1][0]:+5.2f}s: grav=({g_s[0]:+.2f},{g_s[1]:+.2f}) Wy={w_s[1]:+.2f} | "
                    f"髋=({math.degrees(q_s[2]):+.1f},{math.degrees(q_s[11]):+.1f}) "
                    f"膝=({math.degrees(q_s[3]):+.1f},{math.degrees(q_s[12]):+.1f}) "
                    f"踝=({math.degrees(q_s[4]):+.1f},{math.degrees(q_s[13]):+.1f})"
                )
        print("\n正在安全卸力...")
        try:
            bus.set_torque_enable(False)
            bus.ensure_factory_pd()
        except Exception:
            pass
        bus.close()
        imu.close()
        print("已全部松轴退出。")


if __name__ == "__main__":
    main()
