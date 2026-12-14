#!/usr/bin/env python3
"""
Microduck HD-1910 零位站姿 (< 鸟腿折角 HOME_FRAME) 交互标定工具
- 全程绝不写入 EEPROM (安全无风险)，结果保存到 /home/radxa/microduck_home_steps.json
- 阶段 1 (松轴手摆): 实时显示 IMU 倾角与 14 舵机步数，手摆成对称 '<' 鸟腿站姿后按回车采集
- 阶段 2 (柔顺锁姿微调): 以安全限扭 Torque_Limit=450 软上力站稳，支持 1° 级在线微调重心/折角/脚掌贴合/颈头姿态
"""
import fcntl
import json
import math
import os
import select
import struct
import sys
import termios
import time
import tty
import numpy as np

SERIAL_PORT = "/dev/ttyAS4"
I2C_DEV = "/dev/i2c-7"
I2C_ADDR = 0x6A
I2C_SLAVE = 0x0703
SIGNS_PATH = "/home/radxa/microduck_signs.json"
HOME_OUT_PATH = "/home/radxa/microduck_home_steps.json"

POLICY_IDS = [20, 21, 22, 23, 24, 30, 31, 32, 33, 10, 11, 12, 13, 14]
JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
MOUTH_ID = 34
ALL_IDS = POLICY_IDS + [MOUTH_ID]
READ_GROUPS = [POLICY_IDS[0:7], POLICY_IDS[7:14]]
RAD_TO_STEP = 4096.0 / (2.0 * math.pi)
STEP_TO_RAD = (2.0 * math.pi) / 4096.0
DEG_TO_STEP = 4096.0 / 360.0
SAFE_TORQUE_LIMIT = 450


def sts_checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def parse_frames(buf: bytes, target_set: set, expected_data_len: int):
    found = {}
    i, n = 0, len(buf)
    want_plen = expected_data_len + 2
    want_total = 4 + want_plen
    while i + 6 <= n:
        if buf[i] == 0xFF and buf[i + 1] == 0xFF:
            sid = buf[i + 2]
            plen = buf[i + 3]
            total = 4 + plen
            if sid == 0xFE and i + total <= n:
                i += total
                continue
            if plen == want_plen and i + want_total <= n:
                if sts_checksum(buf[i + 2 : i + want_total - 1]) == buf[i + want_total - 1]:
                    if sid in target_set:
                        found[sid] = bytes(buf[i + 5 : i + want_total - 1])
                    i += want_total
                    continue
        i += 1
    return found


class Bus:
    def __init__(self, port=SERIAL_PORT):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self.fd)
        attrs[0] = attrs[1] = attrs[3] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | termios.B500000
        attrs[4] = attrs[5] = termios.B500000
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def close(self):
        os.close(self.fd)

    def _drain(self):
        while select.select([self.fd], [], [], 0)[0]:
            try:
                if not os.read(self.fd, 256):
                    break
            except BlockingIOError:
                break

    def sync_write(self, reg, data_len, id_to_bytes):
        params = bytearray([reg, data_len])
        for sid, payload in id_to_bytes.items():
            params.append(sid)
            params.extend(payload)
        body = bytes([0xFE, len(params) + 2, 0x83]) + bytes(params)
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        time.sleep(0.0008)
        self._drain()

    def torque_all(self, enable: bool):
        val = bytes([1 if enable else 0])
        self.sync_write(40, 1, {sid: val for sid in ALL_IDS})

    def set_torque_limit_all(self, limit: int):
        lim = max(0, min(1000, int(limit)))
        val = struct.pack("<H", lim)
        self.sync_write(48, 2, {sid: val for sid in ALL_IDS})

    def write_positions(self, id_to_step):
        payloads = {}
        for sid, st in id_to_step.items():
            clamped = max(100, min(3995, int(round(st))))
            payloads[sid] = struct.pack("<H", clamped)
        self.sync_write(42, 2, payloads)

    def sync_read_pos(self, fallback=None):
        out = dict(fallback) if fallback else {}
        miss = 0
        for grp in READ_GROUPS:
            self._drain()
            params = bytes([56, 2] + grp)
            body = bytes([0xFE, len(params) + 2, 0x82]) + params
            os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
            tset = set(grp)
            buf = bytearray()
            found = {}
            t_end = time.perf_counter() + 0.006
            while len(found) < len(grp):
                rem = t_end - time.perf_counter()
                if rem <= 0:
                    break
                if select.select([self.fd], [], [], rem)[0]:
                    try:
                        c = os.read(self.fd, 128)
                        if c:
                            buf.extend(c)
                            found = parse_frames(buf, tset, 2)
                    except BlockingIOError:
                        pass
            for sid, d in found.items():
                raw = d[0] | (d[1] << 8)
                if raw & 0x8000:
                    raw = -(raw & 0x7FFF)
                out[sid] = raw
            miss += len(grp) - len(found)
        return out, miss


class IMU:
    def __init__(self, dev=I2C_DEV, addr=I2C_ADDR):
        self.fd = os.open(dev, os.O_RDWR)
        fcntl.ioctl(self.fd, I2C_SLAVE, addr)
        os.write(self.fd, bytes([0x12, 0x44]))
        os.write(self.fd, bytes([0x10, 0x06]))
        os.write(self.fd, bytes([0x11, 0x06]))
        os.write(self.fd, bytes([0x15, 0x04]))
        os.write(self.fd, bytes([0x17, 0x00]))
        time.sleep(0.03)

    def close(self):
        os.close(self.fd)

    def read_pitch_roll_deg(self):
        os.write(self.fd, b"\x22")
        data = os.read(self.fd, 12)
        gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", data)
        a_scale = 0.000061035
        acc = np.array([-ax * a_scale, -ay * a_scale, az * a_scale], dtype=np.float64)
        norm = max(1e-6, float(np.linalg.norm(acc)))
        pg = -acc / norm
        # pg ~ [0, 0, -1] when upright; pg[0] > 0 = lean forward; pg[1] > 0 = roll right
        pitch_deg = math.degrees(math.atan2(pg[0], -pg[2]))
        roll_deg = math.degrees(math.atan2(pg[1], -pg[2]))
        return pitch_deg, roll_deg, pg


def get_key_nonblock():
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1)
    return None


def print_pose_table(steps_arr, signs):
    print("\n--- 当前零位姿态 (14 策略关节) ---")
    print(f"{'Idx':>3} {'ID':>3} {'Joint':<16} {'Steps':>7} {'Δ2048':>7} {'Δdeg(q)':>9}")
    for i, (sid, name) in enumerate(zip(POLICY_IDS, JOINT_NAMES)):
        st = float(steps_arr[i])
        d_st = st - 2048.0
        q_deg = signs[i] * d_st * 360.0 / 4096.0
        warn = "  [WARN 接近边界!]" if (st < 600 or st > 3500) else ""
        print(f"{i:3d} {sid:3d} {name:<16} {st:7.1f} {d_st:+7.1f} {q_deg:+8.2f}°{warn}")


def main():
    with open(SIGNS_PATH) as f:
        signs = np.array([1.0 if x > 0 else -1.0 for x in json.load(f)], dtype=np.float64)

    bus = Bus()
    imu = IMU()
    old_tty = termios.tcgetattr(sys.stdin)

    try:
        bus.torque_all(False)
        bus.set_torque_limit_all(SAFE_TORQUE_LIMIT)
        time.sleep(0.05)

        cur, _ = bus.sync_read_pos({sid: 2048 for sid in POLICY_IDS})

        print("\n=====================================================================")
        print("  Microduck '<' 鸟腿折角站姿 交互标定 (绝不写 EEPROM，限扭 450)")
        print("=====================================================================")
        print("【阶段 1：松轴手摆采样 (当前全舵机卸力)】")
        print("  请将鸭子放在桌面上，双手扶住摆出理想的 '<' 鸟腿站姿：")
        print("   1) 大腿从髋关节向后下方倾斜 (~30°)，膝盖在后，小腿向前下方倾斜 (~25°)")
        print("   2) 两只脚掌完全平贴桌面，脚掌位于身体正下方，两脚平行不外八")
        print("   3) 躯干保持水平竖直 (观察下面实时 Pitch ≈ 0°, Roll ≈ 0°)")
        print("   4) 脖子微微后收，头部基本水平朝前")
        print("  摆好后按【回车 (Enter)】采集并进入软锁姿微调，按 [Q] 取消退出。\n")

        tty.setcbreak(sys.stdin.fileno())
        captured = None
        while True:
            cur, _ = bus.sync_read_pos(cur)
            pitch, roll, pg = imu.read_pitch_roll_deg()
            l_hp = cur[22] - 2048
            l_kn = cur[23] - 2048
            l_an = cur[24] - 2048
            r_hp = cur[12] - 2048
            r_kn = cur[13] - 2048
            r_an = cur[14] - 2048
            nk = cur[30] - 2048
            hd = cur[31] - 2048
            sys.stdout.write(
                f"\r[松轴] Pitch={pitch:+5.1f}° Roll={roll:+5.1f}° | "
                f"左Δ(髋/膝/踝)=({l_hp:+4d},{l_kn:+4d},{l_an:+4d}) "
                f"右Δ=({r_hp:+4d},{r_kn:+4d},{r_an:+4d}) 颈头=({nk:+4d},{hd:+4d})   "
            )
            sys.stdout.flush()

            ch = get_key_nonblock()
            if ch in ("\n", "\r"):
                # Average 10 quick readings for clean capture
                samples = []
                for _ in range(10):
                    cur, _ = bus.sync_read_pos(cur)
                    samples.append([cur[sid] for sid in POLICY_IDS])
                    time.sleep(0.015)
                captured = np.mean(samples, axis=0)
                break
            elif ch in ("q", "Q", "\x1b"):
                print("\n已取消退出。")
                return
            time.sleep(0.03)

        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        print("\n")
        print_pose_table(captured, signs)

        # Stage 2: Smooth soft lock at captured pose for hands-free verification & fine tuning
        print("\n【阶段 2：柔顺锁姿上桌验证与微调 (Torque_Limit = 450)】")
        print("  即将用 1.0 秒平滑锁定刚才采集的姿态，请轻扶鸭子确认稳住后再慢慢松手：")
        print("  实时微调按键：")
        print("    [C]    : 一键左右腿对称平均 (将左右腿与2048的偏差取对称平均，强烈推荐先按一次)")
        print("    [W / S]: 重心前移 / 后移 (±1° 髋+踝同步，保持脚掌平贴)")
        print("    [E / Q]: 加深 / 减小 '<' 鸟腿折角 (±2° 髋/膝/踝联动下蹲或站高)")
        print("    [A / D]: 双腿髋横滚内收 / 外展 (±1° 调脚掌左右平贴桌面)")
        print("    [N / M]: 脖子后收 / 前探 (±2°)")
        print("    [Y / H]: 头部抬头 / 低头 (±2°)")
        print("    [Enter]: 保存为最终零位到 /home/radxa/microduck_home_steps.json 并安全卸力退出")
        print("    [P/Esc]: 不保存直接卸力退出\n")

        target = captured.copy()
        cur, _ = bus.sync_read_pos(cur)
        start = np.array([cur[sid] for sid in POLICY_IDS], dtype=np.float64)

        # Always pre-write current position before enabling torque!
        bus.write_positions({sid: start[i] for i, sid in enumerate(POLICY_IDS)})
        bus.set_torque_limit_all(SAFE_TORQUE_LIMIT)
        time.sleep(0.02)
        bus.torque_all(True)

        # 1.0s smooth ramp to target
        for k in range(1, 51):
            alpha = 0.5 * (1.0 - math.cos(math.pi * k / 50.0))
            cmd = start + alpha * (target - start)
            bus.write_positions({sid: cmd[i] for i, sid in enumerate(POLICY_IDS)})
            time.sleep(0.02)

        tty.setcbreak(sys.stdin.fileno())
        saved = False
        while True:
            cur, _ = bus.sync_read_pos(cur)
            pitch, roll, pg = imu.read_pitch_roll_deg()
            bus.write_positions({sid: target[i] for i, sid in enumerate(POLICY_IDS)})

            sys.stdout.write(
                f"\r[锁姿] Pitch={pitch:+5.1f}° Roll={roll:+5.1f}° | "
                f"左Δ(滚/髋/膝/踝)=({target[1]-2048:+4.0f},{target[2]-2048:+4.0f},{target[3]-2048:+4.0f},{target[4]-2048:+4.0f}) "
                f"颈头=({target[5]-2048:+4.0f},{target[6]-2048:+4.0f})   "
            )
            sys.stdout.flush()

            ch = get_key_nonblock()
            if ch is not None:
                c = ch.lower()
                if ch in ("\n", "\r"):
                    saved = True
                    break
                elif c == "p" or ch == "\x1b":
                    break
                elif c == "c":
                    # Symmetrize left (0..4) and right (9..13) around 2048 (mirrored signs)
                    for k in range(5):
                        dl = target[k] - 2048.0
                        dr = target[9 + k] - 2048.0
                        avg = 0.5 * (dl - dr)
                        target[k] = 2048.0 + avg
                        target[9 + k] = 2048.0 - avg
                    # Center yaw/roll on head
                    target[7] = 2048.0
                    target[8] = 2048.0
                elif c == "w":
                    # Lean legs slightly forward (shift trunk/COM relative to feet)
                    d_rad = math.radians(1.0)
                    # left_hip_pitch (-), left_ankle (+); right mirrored
                    target[2] += signs[2] * (-d_rad) * RAD_TO_STEP
                    target[4] += signs[4] * (+d_rad) * RAD_TO_STEP
                    target[11] += signs[11] * (+d_rad) * RAD_TO_STEP
                    target[13] += signs[13] * (-d_rad) * RAD_TO_STEP
                elif c == "s":
                    d_rad = math.radians(1.0)
                    target[2] += signs[2] * (+d_rad) * RAD_TO_STEP
                    target[4] += signs[4] * (-d_rad) * RAD_TO_STEP
                    target[11] += signs[11] * (-d_rad) * RAD_TO_STEP
                    target[13] += signs[13] * (+d_rad) * RAD_TO_STEP
                elif c == "e":
                    # Deeper '<' bird-leg bend (+2 deg thigh back, +4 deg knee bend, +2 deg ankle flat)
                    d_rad = math.radians(2.0)
                    target[2] += signs[2] * (+d_rad) * RAD_TO_STEP
                    target[3] += signs[3] * (+2.0 * d_rad) * RAD_TO_STEP
                    target[4] += signs[4] * (+d_rad) * RAD_TO_STEP
                    target[11] += signs[11] * (-d_rad) * RAD_TO_STEP
                    target[12] += signs[12] * (-2.0 * d_rad) * RAD_TO_STEP
                    target[13] += signs[13] * (-d_rad) * RAD_TO_STEP
                elif c == "q":
                    # Straighter leg
                    d_rad = math.radians(2.0)
                    target[2] += signs[2] * (-d_rad) * RAD_TO_STEP
                    target[3] += signs[3] * (-2.0 * d_rad) * RAD_TO_STEP
                    target[4] += signs[4] * (-d_rad) * RAD_TO_STEP
                    target[11] += signs[11] * (+d_rad) * RAD_TO_STEP
                    target[12] += signs[12] * (+2.0 * d_rad) * RAD_TO_STEP
                    target[13] += signs[13] * (+d_rad) * RAD_TO_STEP
                elif c == "a":
                    # Hip roll inward (toward -5 deg left / +5 deg right)
                    d_rad = math.radians(1.0)
                    target[1] += signs[1] * (-d_rad) * RAD_TO_STEP
                    target[10] += signs[10] * (+d_rad) * RAD_TO_STEP
                elif c == "d":
                    # Hip roll outward
                    d_rad = math.radians(1.0)
                    target[1] += signs[1] * (+d_rad) * RAD_TO_STEP
                    target[10] += signs[10] * (-d_rad) * RAD_TO_STEP
                elif c == "n":
                    # Neck pitch back (+)
                    d_rad = math.radians(2.0)
                    target[5] += signs[5] * (+d_rad) * RAD_TO_STEP
                elif c == "m":
                    # Neck pitch forward (-)
                    d_rad = math.radians(2.0)
                    target[5] += signs[5] * (-d_rad) * RAD_TO_STEP
                elif c == "y":
                    # Head pitch up (+)
                    d_rad = math.radians(2.0)
                    target[6] += signs[6] * (+d_rad) * RAD_TO_STEP
                elif c == "h":
                    # Head pitch down (-)
                    d_rad = math.radians(2.0)
                    target[6] += signs[6] * (-d_rad) * RAD_TO_STEP
            time.sleep(0.025)

        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        print("\n")
        if saved:
            pitch, roll, pg = imu.read_pitch_roll_deg()
            print_pose_table(target, signs)
            out = {
                "policy_ids": POLICY_IDS,
                "joint_names": JOINT_NAMES,
                "home_steps": [round(float(x), 1) for x in target],
                "delta_from_2048_steps": [round(float(x - 2048.0), 1) for x in target],
                "delta_from_2048_deg": [
                    round(float(signs[i] * (target[i] - 2048.0) * 360.0 / 4096.0), 2)
                    for i in range(14)
                ],
                "standing_pitch_deg": round(float(pitch), 2),
                "standing_roll_deg": round(float(roll), 2),
                "standing_proj_grav": [round(float(x), 4) for x in pg],
            }
            with open(HOME_OUT_PATH, "w") as f:
                json.dump(out, f, indent=2)
            print(f"\n[已保存] 最终零位已写入 {HOME_OUT_PATH}")
            print(f"站立实测 IMU: Pitch={pitch:+.2f}°, Roll={roll:+.2f}°, proj_grav={np.round(pg, 4)}")
        else:
            print("[未保存] 已取消退出。")

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        print("正在安全卸力...")
        bus.torque_all(False)
        bus.close()
        imu.close()
        print("已全部松轴。")


if __name__ == "__main__":
    main()
