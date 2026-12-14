#!/usr/bin/env python3
"""
Microduck servo baud-rate migration & bus test tool (Feetech HD-1910-C001, STS/HLS LE, FW 3.46)

SAFETY CONTRACT
  * Never sends broadcast packets (ID 0xFE) - every write targets one ID and is verified.
  * The ONLY writes this script can issue are:
        Reg 40 (Torque_Enable) = 0
        Reg 55 (Lock)          = 0 / 1
        Reg 6  (Baud_Rate)     = 0 (1 Mbps) / 1 (500 kbps)
    Anything else is rejected by write_byte(). No goal position / torque-on is ever written.

Sub-commands
  scan      : PING IDs 1..50 at 1,000,000 and 500,000 bps, print ID/baud/pos/volt/temp
  migrate   : for every ID answering at 1 Mbps: torque off -> unlock -> Reg6=1 -> relock
              (--revert-1m does the opposite for IDs answering at 500 kbps: Reg6=0)
  verify    : after power-cycle, scan at --baud, check Reg6 / Reg55, re-lock if needed
  stress    : read-only 50 Hz bus stability test (Present_Position of all online IDs)

Run as root (serial ports are root:dialout), e.g.
  sudo PYTHONPATH=/home/radxa/.local/lib/python3.9/site-packages python3 servo_baud_tool.py scan
"""

import argparse
import fcntl
import struct
import sys
import time

import serial

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

REG_MODEL = 3        # 2B LE
REG_BAUD = 6         # 1B EEPROM: 0 = 1 Mbps, 1 = 500 kbps
REG_TORQUE = 40      # 1B SRAM
REG_LOCK = 55        # 1B: 0 = EEPROM unlocked, 1 = locked
REG_POS = 56         # 2B LE
REG_VOLT = 62        # 1B x0.1 V
REG_TEMP = 63        # 1B degC

BAUD_CODE = {1000000: 0, 500000: 1}
ALLOWED_WRITES = {REG_TORQUE: {0}, REG_LOCK: {0, 1}, REG_BAUD: {0, 1}}

TIOCGICOUNT = 0x545D


class Bus:
    def __init__(self, port, baud):
        self.port = port
        self.s = serial.Serial(port, baud, timeout=0, write_timeout=0.1)
        self.stats = {"ok": 0, "timeout": 0, "crc": 0}

    @property
    def baud(self):
        return self.s.baudrate

    def set_baud(self, baud):
        if self.s.baudrate != baud:
            self.s.baudrate = baud
            time.sleep(0.01)
        self.s.reset_input_buffer()

    def close(self):
        self.s.close()

    @staticmethod
    def packet(sid, inst, params=()):
        if sid >= 0xFE:
            raise PermissionError("SAFETY BLOCK: broadcast / invalid ID is not allowed")
        length = len(params) + 2
        chk = (~(sid + length + inst + sum(params))) & 0xFF
        return bytes([0xFF, 0xFF, sid, length, inst, *params, chk])

    @staticmethod
    def parse(raw, tx, want_id):
        """Return (status, info). status in ok/crc/none. Skips the half-duplex echo of tx."""
        i, n = 0, len(raw)
        saw_bad = False
        while i + 6 <= n:
            if raw[i] == 0xFF and raw[i + 1] == 0xFF and raw[i + 2] != 0xFF:
                ln = raw[i + 3]
                end = i + 4 + ln
                if ln < 2:
                    i += 1
                    continue
                if end > n:
                    break
                frame = raw[i:end]
                if frame == tx:          # our own echo
                    i = end
                    continue
                if ((~sum(raw[i + 2:end - 1])) & 0xFF) == raw[end - 1]:
                    if raw[i + 2] == want_id:
                        return "ok", (raw[i + 4], bytes(raw[i + 5:end - 1]))
                else:
                    saw_bad = True
                i = end
                continue
            i += 1
        return ("crc" if saw_bad else "none"), None

    def xfer(self, sid, inst, params=(), resp_params=0, timeout=0.02, count=True):
        tx = self.packet(sid, inst, params)
        self.s.reset_input_buffer()
        self.s.write(tx)
        need = 6 + resp_params
        buf = bytearray()
        deadline = time.perf_counter() + timeout
        status, info = "none", None
        while time.perf_counter() < deadline:
            w = self.s.in_waiting
            if w:
                buf += self.s.read(w)
                if len(buf) >= need:
                    status, info = self.parse(bytes(buf), tx, sid)
                    if status == "ok":
                        break
            else:
                time.sleep(0.0002)
        if status != "ok" and buf:
            status, info = self.parse(bytes(buf), tx, sid)
        if count:
            if status == "ok":
                self.stats["ok"] += 1
            elif status == "crc" or (buf and len(buf) not in (0, len(tx))):
                self.stats["crc"] += 1
            else:
                self.stats["timeout"] += 1
        return status, info, bytes(buf)

    def ping(self, sid, timeout=0.015):
        st, _, _ = self.xfer(sid, INST_PING, timeout=timeout, count=False)
        return st == "ok"

    def read(self, sid, addr, n, retries=2, timeout=0.02):
        for _ in range(retries + 1):
            st, info, _ = self.xfer(sid, INST_READ, [addr, n], resp_params=n, timeout=timeout, count=False)
            if st == "ok" and len(info[1]) == n:
                return info[1]
        return None

    def write_byte(self, sid, addr, val, expect_reply=True, timeout=0.02):
        if addr not in ALLOWED_WRITES or val not in ALLOWED_WRITES[addr]:
            raise PermissionError(f"SAFETY BLOCK: write reg {addr} = {val} is not allowed")
        st, _, _ = self.xfer(sid, INST_WRITE, [addr, val], timeout=timeout, count=False)
        return st == "ok" or not expect_reply


def telemetry(bus, sid):
    b = bus.read(sid, REG_POS, 8)
    if b is None:
        return None
    return {"pos": b[0] | (b[1] << 8), "volt": b[6] / 10.0, "temp": b[7]}


def scan(bus, ids, bauds):
    """Return dict id -> baud (first baud that answers) plus printed table."""
    found = {}
    rows = []
    for baud in bauds:
        bus.set_baud(baud)
        for sid in ids:
            if sid in found:
                continue
            if bus.ping(sid):
                found[sid] = baud
                t = telemetry(bus, sid)
                rows.append((sid, baud, t))
    print(f"\n{'ID':>3} | {'Baud':>9} | {'Pos(56)':>7} | {'Deg':>6} | {'Volt':>5} | {'Temp':>5}")
    print("-" * 50)
    for sid, baud, t in sorted(rows):
        if t:
            print(f"{sid:>3} | {baud:>9} | {t['pos']:>7} | {t['pos']*360/4096:>6.1f} | {t['volt']:>4.1f}V | {t['temp']:>4}C")
        else:
            print(f"{sid:>3} | {baud:>9} | {'(ping ok, read failed)':>30}")
    print("-" * 50)
    by_baud = {b: sorted(s for s, bb in found.items() if bb == b) for b in bauds}
    for b in bauds:
        print(f"  @ {b:>9} bps: {len(by_baud[b])} servo(s) {by_baud[b]}")
    return found


def change_baud(bus, sid, from_baud, to_baud):
    code = BAUD_CODE[to_baud]
    print(f"\n--- ID {sid}: {from_baud} -> {to_baud} bps (Reg 6 = {code}) ---")
    bus.set_baud(from_baud)
    if not bus.ping(sid):
        print(f"  [SKIP] ID {sid} no longer answers at {from_baud}")
        return False
    model = bus.read(sid, REG_MODEL, 2)
    if model:
        print(f"  model = {model[0] | (model[1] << 8)}")

    ok = bus.write_byte(sid, REG_TORQUE, 0)
    print(f"  a) Reg 40 = 0 (torque off)      -> {'ACK' if ok else 'NO ACK'}")
    if not ok:
        print("  [ABORT] torque-off not acknowledged, leaving this servo untouched")
        return False
    ok = bus.write_byte(sid, REG_LOCK, 0)
    print(f"  b) Reg 55 = 0 (unlock EEPROM)   -> {'ACK' if ok else 'NO ACK'}")
    if not ok:
        print("  [ABORT] unlock not acknowledged, leaving this servo untouched")
        return False
    time.sleep(0.02)
    bus.write_byte(sid, REG_BAUD, code, expect_reply=False)
    print(f"  c) Reg 6  = {code} (baud)           -> sent")
    time.sleep(0.05)

    locked_at = None
    for b in (to_baud, from_baud):
        bus.set_baud(b)
        if bus.write_byte(sid, REG_LOCK, 1):
            locked_at = b
            print(f"  d) Reg 55 = 1 (re-lock) @ {b:>7} -> ACK")
            break
        print(f"  d) Reg 55 = 1 (re-lock) @ {b:>7} -> no answer")
    if locked_at is None:
        print(f"  [WARN] ID {sid} did not answer at either baud after writing Reg 6. Power-cycle and run 'verify'.")
        return False

    r6 = bus.read(sid, REG_BAUD, 1)
    r55 = bus.read(sid, REG_LOCK, 1)
    r40 = bus.read(sid, REG_TORQUE, 1)
    print(f"  readback @ {locked_at}: Reg6={r6[0] if r6 else '?'} Reg55={r55[0] if r55 else '?'} Reg40={r40[0] if r40 else '?'}")
    if locked_at == to_baud:
        print(f"  => switched to {to_baud} immediately")
    else:
        print(f"  => still talking at {from_baud}; new baud takes effect after power-cycle")
    return bool(r6 and r6[0] == code)


def cmd_migrate(bus, ids, revert):
    from_b, to_b = (500000, 1000000) if revert else (1000000, 500000)
    print(f"=== {'REVERT' if revert else 'MIGRATE'}: {from_b} -> {to_b} bps ===")
    found = scan(bus, ids, [1000000, 500000])
    if not found:
        print("\n[STOP] No servo answered. Check 7.4V battery and the adapter jumper (B = USB).")
        return 2
    todo = sorted(s for s, b in found.items() if b == from_b)
    done = sorted(s for s, b in found.items() if b == to_b)
    if done:
        print(f"\nAlready at {to_b}: {done} (checking lock)")
        bus.set_baud(to_b)
        for sid in done:
            r55 = bus.read(sid, REG_LOCK, 1)
            r6 = bus.read(sid, REG_BAUD, 1)
            if r55 and r55[0] == 0:
                bus.write_byte(sid, REG_LOCK, 1)
                r55 = bus.read(sid, REG_LOCK, 1)
            print(f"  ID {sid}: Reg6={r6[0] if r6 else '?'} Reg55={r55[0] if r55 else '?'}")
    if not todo:
        print(f"\nNothing to change (no servo at {from_b}).")
        return 0
    results = {sid: change_baud(bus, sid, from_b, to_b) for sid in todo}
    print("\n=== SUMMARY ===")
    for sid, ok in results.items():
        print(f"  ID {sid}: Reg6 written {'OK' if ok else 'CHECK'}")
    return 0 if all(results.values()) else 1


def cmd_verify(bus, ids, baud, expect_ids):
    print(f"=== VERIFY @ {baud} bps on {bus.port} ===")
    found = scan(bus, ids, [baud])
    code = BAUD_CODE[baud]
    bus.set_baud(baud)
    all_ok = True
    print(f"\n{'ID':>3} | {'Reg6':>4} | {'Reg55':>5} | {'Reg40':>5} | Result")
    print("-" * 40)
    for sid in sorted(found):
        r6 = bus.read(sid, REG_BAUD, 1)
        r55 = bus.read(sid, REG_LOCK, 1)
        fixed = ""
        if r55 and r55[0] == 0:
            bus.write_byte(sid, REG_LOCK, 1)
            r55 = bus.read(sid, REG_LOCK, 1)
            fixed = " (re-locked)"
        r40 = bus.read(sid, REG_TORQUE, 1)
        ok = bool(r6 and r6[0] == code and r55 and r55[0] == 1)
        all_ok &= ok
        print(f"{sid:>3} | {r6[0] if r6 else '?':>4} | {r55[0] if r55 else '?':>5} | {r40[0] if r40 else '?':>5} | {'OK' if ok else 'FAIL'}{fixed}")
    if expect_ids:
        missing = sorted(set(expect_ids) - set(found))
        if missing:
            all_ok = False
            print(f"\n[FAIL] Expected but missing at {baud}: {missing}")
    print(f"\n[{'VERIFY PASS' if all_ok and found else 'VERIFY FAIL'}] {len(found)} servo(s) online at {baud}")
    return 0 if all_ok and found else 1


def icount(s):
    buf = bytearray(4 * 20)
    try:
        fcntl.ioctl(s.fileno(), TIOCGICOUNT, buf)
    except OSError:
        return None
    v = struct.unpack("20i", bytes(buf))
    keys = ["cts", "dsr", "rng", "dcd", "rx", "tx", "frame", "overrun", "parity", "brk", "buf_overrun"]
    return dict(zip(keys, v))


def cmd_stress(bus, ids, cycles, period):
    print(f"=== STRESS (read-only) on {bus.port} @ {bus.baud} bps: {cycles} cycles x {period*1000:.0f} ms ===")
    if not ids:
        print("[STOP] no IDs to test")
        return 2
    print(f"IDs: {ids}  (torque stays off - only READ Reg 56-57)")
    ic0 = icount(bus.s)
    bus.stats = {"ok": 0, "timeout": 0, "crc": 0}
    ok_cycles = 0
    durations = []
    worst = {sid: 0.0 for sid in ids}
    t_next = time.perf_counter()
    for _ in range(cycles):
        t0 = time.perf_counter()
        cyc_ok = True
        for sid in ids:
            ts = time.perf_counter()
            st, info, _ = bus.xfer(sid, INST_READ, [REG_POS, 2], resp_params=2, timeout=0.005)
            dt = time.perf_counter() - ts
            worst[sid] = max(worst[sid], dt)
            if st != "ok":
                cyc_ok = False
        durations.append(time.perf_counter() - t0)
        ok_cycles += cyc_ok
        t_next += period
        rem = t_next - time.perf_counter()
        if rem > 0:
            time.sleep(rem)
    ic1 = icount(bus.s)
    n = len(durations)
    print("\n--- RESULT ---")
    print(f"Total cycles      : {n}")
    print(f"Successful cycles : {ok_cycles} ({ok_cycles / n * 100:.2f}%)")
    print(f"Transactions      : {bus.stats['ok'] + bus.stats['timeout'] + bus.stats['crc']} "
          f"(ok={bus.stats['ok']}, timeout={bus.stats['timeout']}, crc/garbled={bus.stats['crc']})")
    print(f"Cycle time        : avg={sum(durations) / n * 1000:.2f} ms  max={max(durations) * 1000:.2f} ms  (budget {period*1000:.0f} ms)")
    print("Per-ID worst read : " + ", ".join(f"{sid}:{worst[sid]*1000:.2f}ms" for sid in ids))
    if ic0 and ic1:
        d = {k: ic1[k] - ic0[k] for k in ("rx", "tx", "frame", "overrun", "parity", "brk", "buf_overrun")}
        print(f"Kernel UART delta : rx={d['rx']} tx={d['tx']} frame={d['frame']} overrun={d['overrun']} "
              f"parity={d['parity']} brk={d['brk']} buf_overrun={d['buf_overrun']}")
    else:
        print("Kernel UART delta : TIOCGICOUNT not supported on this port")
    errs = bus.stats["timeout"] + bus.stats["crc"]
    print(f"\n[{'STRESS PASS' if errs == 0 else 'STRESS FAIL'}] {errs} error(s)")
    return 0 if errs == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "migrate", "verify", "stress"])
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=500000, help="baud for verify/stress")
    ap.add_argument("--min-id", type=int, default=1)
    ap.add_argument("--max-id", type=int, default=50)
    ap.add_argument("--ids", type=int, nargs="+", help="explicit IDs (verify: expected IDs; stress: IDs to read)")
    ap.add_argument("--revert-1m", action="store_true", help="migrate: set Reg6=0 (back to 1 Mbps)")
    ap.add_argument("--cycles", type=int, default=500)
    ap.add_argument("--period", type=float, default=0.02)
    a = ap.parse_args()

    scan_ids = list(range(a.min_id, a.max_id + 1))
    bus = Bus(a.port, a.baud if a.cmd in ("verify", "stress") else 1000000)
    try:
        if a.cmd == "scan":
            found = scan(bus, scan_ids, [1000000, 500000])
            if not found:
                print("\n[STOP] No servo answered. Check 7.4V battery and the adapter jumper.")
                return 2
            return 0
        if a.cmd == "migrate":
            return cmd_migrate(bus, scan_ids, a.revert_1m)
        if a.cmd == "verify":
            return cmd_verify(bus, scan_ids, a.baud, a.ids)
        if a.cmd == "stress":
            ids = a.ids
            if not ids:
                bus.set_baud(a.baud)
                ids = [s for s in scan_ids if bus.ping(s)]
            return cmd_stress(bus, ids, a.cycles, a.period)
    finally:
        bus.close()


if __name__ == "__main__":
    sys.exit(main())
