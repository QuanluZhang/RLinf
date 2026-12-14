#!/usr/bin/env python3
"""
Microduck HD-1910 Sim2Real System Identification & Calibration Tool
Modes:
  static : Zero-torque (Reg 40 = 0) capture of current pose, IMU noise, encoder noise, bus timing.
  step   : Suspended single-joint small-amplitude (+/-18 deg) step + sine response to identify
           end-to-end delay, HD-1910 Mode 4 PD bandwidth/Kp/Kd, and velocity limit at Torque_Limit=550.
"""
import argparse
import fcntl
import json
import math
import os
import select
import struct
import sys
import termios
import time
import numpy as np

SERIAL_PORT = "/dev/ttyAS4"
I2C_DEV = "/dev/i2c-7"
I2C_ADDR = 0x6A
I2C_SLAVE = 0x0703
SIGNS_PATH = "/home/radxa/microduck_signs.json"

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

    def write_reg(self, sid, reg, data: bytes):
        body = bytes([sid, len(data) + 3, 0x03, reg]) + data
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        time.sleep(0.0008)
        self._drain()

    def torque_all(self, enable: bool):
        val = 1 if enable else 0
        params = bytearray([40, 1])
        for sid in ALL_IDS:
            params.extend([sid, val])
        body = bytes([0xFE, len(params) + 2, 0x83]) + bytes(params)
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        time.sleep(0.001)
        self._drain()

    def read_single(self, sid, reg, length, timeout=0.010):
        self._drain()
        body = bytes([sid, 4, 0x02, reg, length])
        os.write(self.fd, b"\xFF\xFF" + body + bytes([sts_checksum(body)]))
        buf = bytearray()
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            rem = t_end - time.perf_counter()
            if rem <= 0:
                break
            if select.select([self.fd], [], [], rem)[0]:
                try:
                    c = os.read(self.fd, 128)
                    if c:
                        buf.extend(c)
                        f = parse_frames(buf, {sid}, length)
                        if sid in f:
                            return f[sid]
                except BlockingIOError:
                    pass
        return None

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
            t_end = time.perf_counter() + 0.0055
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
        os.write(self.fd, bytes([0x10, 0x06]))  # 120Hz XL
        os.write(self.fd, bytes([0x11, 0x06]))  # 120Hz G
        os.write(self.fd, bytes([0x15, 0x04]))  # +-2000dps
        os.write(self.fd, bytes([0x17, 0x00]))  # +-2g
        time.sleep(0.03)

    def close(self):
        os.close(self.fd)

    def read(self):
        os.write(self.fd, b"\x22")
        data = os.read(self.fd, 12)
        gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", data)
        g_scale = 0.070 * (math.pi / 180.0)
        a_scale = 0.000061035
        gyro = np.array([-gx * g_scale, -gy * g_scale, gz * g_scale], dtype=np.float64)
        acc = np.array([-ax * a_scale, -ay * a_scale, az * a_scale], dtype=np.float64)
        norm = max(1e-6, float(np.linalg.norm(acc)))
        proj_g = -acc / norm
        return gyro, acc, proj_g


def run_static(duration=5.0):
    with open(SIGNS_PATH) as f:
        signs = np.array([1.0 if x > 0 else -1.0 for x in json.load(f)], dtype=np.float64)

    bus = Bus()
    imu = IMU()
    try:
        bus.torque_all(False)
        time.sleep(0.05)

        # Read voltage/temp/PD from a few servos
        volts, temps, pds = [], [], []
        for sid in [12, 22, 30]:
            d = bus.read_single(sid, 48, 16)  # 48..63
            if d:
                pds.append((sid, d[2], d[3]))
                volts.append(d[14] * 0.1)
                temps.append(d[15])

        n_samples = int(duration * 50)
        pos_hist = []
        gyro_hist = []
        acc_hist = []
        pg_hist = []
        read_ms_hist = []
        imu_ms_hist = []
        total_miss = 0

        cur, _ = bus.sync_read_pos({sid: 2048 for sid in POLICY_IDS})
        for _ in range(n_samples):
            t0 = time.perf_counter()
            cur, m = bus.sync_read_pos(cur)
            t1 = time.perf_counter()
            g, a, pg = imu.read()
            t2 = time.perf_counter()

            total_miss += m
            pos_hist.append([cur[sid] for sid in POLICY_IDS])
            gyro_hist.append(g)
            acc_hist.append(a)
            pg_hist.append(pg)
            read_ms_hist.append((t1 - t0) * 1000.0)
            imu_ms_hist.append((t2 - t1) * 1000.0)

            rem = 0.020 - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        pos_arr = np.array(pos_hist, dtype=np.float64)
        q_arr = signs * (pos_arr - 2048.0) * STEP_TO_RAD
        dq_arr = np.diff(q_arr, axis=0) / 0.020
        gyro_arr = np.array(gyro_hist)
        pg_arr = np.array(pg_hist)

        print("=== STATIC ZERO-TORQUE CALIBRATION & NOISE REPORT ===")
        print(f"Samples: {n_samples} @ 50Hz | Misses: {total_miss}/{n_samples*14} | Volt: {volts} V | Temp: {temps} C | PD: {pds}")
        print(f"2-grp SYNC_READ: avg={np.mean(read_ms_hist):.2f}ms p95={np.percentile(read_ms_hist,95):.2f}ms max={np.max(read_ms_hist):.2f}ms")
        print(f"IMU I2C read   : avg={np.mean(imu_ms_hist):.2f}ms max={np.max(imu_ms_hist):.2f}ms")
        print(f"Gyro mean (rad/s): {np.round(gyro_arr.mean(0), 5)} | std: {np.round(gyro_arr.std(0), 5)}")
        print(f"ProjG mean       : {np.round(pg_arr.mean(0), 4)} | std: {np.round(pg_arr.std(0), 5)}")
        print(f"Encoder std (rad): max={q_arr.std(0).max():.5f} | Finite-diff dq std (rad/s): max={dq_arr.std(0).max():.4f}")

        print("\n--- Current Pose (14 Policy Joints, Torque=0) ---")
        print(f"{'Idx':>3} {'ID':>3} {'Joint':<16} {'Steps':>7} {'q_rad':>8} {'q_deg':>7} {'std_st':>6}")
        for i, sid in enumerate(POLICY_IDS):
            ms = pos_arr[:, i].mean()
            ss = pos_arr[:, i].std()
            qr = q_arr[:, i].mean()
            print(f"{i:3d} {sid:3d} {JOINT_NAMES[i]:<16} {ms:7.1f} {qr:+8.4f} {math.degrees(qr):+7.2f} {ss:6.2f}")

        report = {
            "volts": volts,
            "temps": temps,
            "read_ms_avg": float(np.mean(read_ms_hist)),
            "read_ms_p95": float(np.percentile(read_ms_hist, 95)),
            "imu_ms_avg": float(np.mean(imu_ms_hist)),
            "gyro_std_rad_s": gyro_arr.std(0).tolist(),
            "proj_grav_mean": pg_arr.mean(0).tolist(),
            "proj_grav_std": pg_arr.std(0).tolist(),
            "enc_std_rad": q_arr.std(0).tolist(),
            "dq_std_rad_s": dq_arr.std(0).tolist(),
            "pose_steps": pos_arr.mean(0).tolist(),
            "pose_q_rad": q_arr.mean(0).tolist(),
        }
        with open("/home/radxa/sysid_static.json", "w") as f:
            json.dump(report, f, indent=2)
        print("\nSaved /home/radxa/sysid_static.json")
    finally:
        bus.torque_all(False)
        bus.close()
        imu.close()


def run_step(sid=24, delta_deg=18.0, torque_limit=550, kp=32, kd=40):
    """Suspended single-joint step + sine system ID at 200Hz logging."""
    bus = Bus()
    try:
        bus.torque_all(False)
        time.sleep(0.05)
        d0 = bus.read_single(sid, 56, 8)
        if d0 is None:
            raise RuntimeError(f"Servo ID {sid} offline")
        pos0 = d0[0] | (d0[1] << 8)
        volt0 = d0[6] * 0.1
        delta_steps = int(round(delta_deg * 4096.0 / 360.0))
        target_hi = min(3800, pos0 + delta_steps)
        target_lo = max(300, pos0 - delta_steps)

        print(f"=== HD-1910 ACTUATOR SYSID on ID {sid} (Tlim={torque_limit}, PD=({kp},{kd}), Volt={volt0:.1f}V) ===")
        print(f"Start pos={pos0}, step +{delta_steps} ({delta_deg} deg) -> {target_hi}, then -> {pos0}")

        bus.write_reg(sid, 50, bytes([kp, kd]))
        bus.write_reg(sid, 48, struct.pack("<H", torque_limit))
        bus.write_reg(sid, 42, struct.pack("<H", pos0))
        bus.write_reg(sid, 40, bytes([1]))
        time.sleep(0.15)

        # 1. Step response at ~250 Hz (4 ms polling)
        samples = []
        t_start = time.perf_counter()
        cmd = pos0
        for step_phase, tgt, dur in [("hold0", pos0, 0.08), ("step_up", target_hi, 0.35), ("step_down", pos0, 0.35)]:
            t_p = time.perf_counter()
            cmd = tgt
            bus.write_reg(sid, 42, struct.pack("<H", cmd))
            t_cmd = time.perf_counter() - t_start
            while time.perf_counter() - t_p < dur:
                ts = time.perf_counter() - t_start
                d = bus.read_single(sid, 56, 15)  # 56..70: pos, spd, load, volt, temp, ..., curr
                if d:
                    p = d[0] | (d[1] << 8)
                    spd_raw = d[2] | (d[3] << 8)
                    spd = -(spd_raw & 0x7FFF) if (spd_raw & 0x8000) else spd_raw
                    cur_raw = d[13] | (d[14] << 8)
                    cur_ma = (cur_raw & 0x7FFF) * 6.5
                    samples.append((ts, step_phase, cmd, p, spd, cur_ma, d[6] * 0.1))
                time.sleep(0.002)

        # Analyze step_up
        up = [x for x in samples if x[1] == "step_up"]
        t0_up = up[0][0]
        p_init = pos0
        dp_total = target_hi - p_init
        t_dead = None
        t_10 = None
        t_90 = None
        max_spd_steps_s = 0.0
        peak_curr = 0.0
        max_pos = p_init
        for ts, _, _, p, spd, cma, _ in up:
            dt_u = (ts - t0_up) * 1000.0
            frac = (p - p_init) / max(1, dp_total)
            if t_dead is None and abs(p - p_init) >= 3:
                t_dead = dt_u
            if t_10 is None and frac >= 0.10:
                t_10 = dt_u
            if t_90 is None and frac >= 0.90:
                t_90 = dt_u
            max_spd_steps_s = max(max_spd_steps_s, abs(spd))
            peak_curr = max(peak_curr, cma)
            max_pos = max(max_pos, p)

        # Also estimate peak velocity from position derivative
        ps = np.array([x[3] for x in up], dtype=np.float64)
        ts_arr = np.array([x[0] for x in up], dtype=np.float64)
        dp_dt = np.diff(ps) / np.maximum(1e-4, np.diff(ts_arr))
        max_vel_rad_s = float(np.max(np.abs(dp_dt)) * STEP_TO_RAD)
        overshoot_pct = max(0.0, (max_pos - target_hi) / max(1, dp_total) * 100.0)
        ss_err = abs(up[-1][3] - target_hi)

        # 2. Sine tracking test (1.5 Hz and 3.0 Hz, +/-15 deg) at 50 Hz
        sine_res = {}
        amp = int(round(15.0 * 4096.0 / 360.0))
        for freq in [1.5, 3.0]:
            cmd_log, meas_log, t_log = [], [], []
            t0_s = time.perf_counter()
            while time.perf_counter() - t0_s < 1.5:
                t_now = time.perf_counter() - t0_s
                c = int(round(pos0 + amp * math.sin(2.0 * math.pi * freq * t_now)))
                bus.write_reg(sid, 42, struct.pack("<H", c))
                d = bus.read_single(sid, 56, 2)
                if d:
                    cmd_log.append(c - pos0)
                    meas_log.append((d[0] | (d[1] << 8)) - pos0)
                    t_log.append(t_now)
                rem = 0.020 - ((time.perf_counter() - t0_s) - t_now)
                if rem > 0:
                    time.sleep(rem)
            # Return smoothly to pos0
            bus.write_reg(sid, 42, struct.pack("<H", pos0))
            time.sleep(0.25)
            # Compute gain ratio & phase lag via cross-correlation
            c_a = np.array(cmd_log[15:], dtype=np.float64)
            m_a = np.array(meas_log[15:], dtype=np.float64)
            amp_ratio = float(np.std(m_a) / max(1e-6, np.std(c_a)))
            best_lag = 0
            best_corr = -1e9
            for lag in range(0, 8):
                if lag == 0:
                    cc = float(np.dot(c_a, m_a))
                else:
                    cc = float(np.dot(c_a[:-lag], m_a[lag:]))
                if cc > best_corr:
                    best_corr = cc
                    best_lag = lag
            sine_res[f"{freq}Hz"] = {"amp_ratio": round(amp_ratio, 3), "lag_steps_50hz": best_lag, "lag_ms": best_lag * 20}

        print(f"\n--- Step Response (+{delta_deg:.1f} deg = {dp_total} steps) ---")
        print(f"Dead time (first >=3 steps): {t_dead:.1f} ms" if t_dead is not None else "Dead time: N/A")
        print(f"Rise time (10% -> 90%)     : {(t_90 - t_10):.1f} ms (t10={t_10:.1f}ms, t90={t_90:.1f}ms)" if (t_10 and t_90) else "Rise time: N/A")
        print(f"Peak velocity (from pos)   : {max_vel_rad_s:.2f} rad/s ({math.degrees(max_vel_rad_s):.0f} deg/s)")
        print(f"Overshoot                  : {overshoot_pct:.1f}% | Steady-state err: {ss_err} steps")
        print(f"Peak current               : {peak_curr:.1f} mA")
        print(f"Sine tracking @ 50Hz       : {sine_res}")

        out = {
            "sid": sid, "torque_limit": torque_limit, "kp": kp, "kd": kd, "volt": volt0,
            "delta_deg": delta_deg, "dead_time_ms": t_dead,
            "rise_time_10_90_ms": (t_90 - t_10) if (t_10 and t_90) else None,
            "t10_ms": t_10, "t90_ms": t_90, "max_vel_rad_s": max_vel_rad_s,
            "overshoot_pct": overshoot_pct, "ss_err_steps": ss_err, "peak_curr_ma": peak_curr,
            "sine": sine_res,
            "step_trace": [(round(x[0], 4), x[1], x[2], x[3], round(x[5], 1)) for x in samples],
        }
        with open(f"/home/radxa/sysid_step_id{sid}.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved /home/radxa/sysid_step_id{sid}.json")
    finally:
        bus.torque_all(False)
        bus.close()
        print("Torque disabled.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["static", "step"])
    ap.add_argument("--sid", type=int, default=24)
    ap.add_argument("--delta", type=float, default=18.0)
    ap.add_argument("--tlim", type=int, default=550)
    args = ap.parse_args()
    if args.mode == "static":
        run_static()
    else:
        run_step(sid=args.sid, delta_deg=args.delta, torque_limit=args.tlim)


if __name__ == "__main__":
    main()
