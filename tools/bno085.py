"""Tiny BNO085 reader over I2C (no libraries): gyro (rad/s) and gravity direction at 50 Hz.

    python tools/bno085.py        # prints tilt and turn rate

SHTP protocol: every packet has a 4-byte header (length, channel, sequence). Reports are switched on with a
"set feature" command on channel 2 and arrive on channel 3.
Keep it at 50 Hz: at 100 Hz on the Pi's 100 kHz bus the sensor restarted itself every few seconds (15 Dec 2026).
"""
import fcntl
import math
import os
import struct
import threading
import time

GYRO, GRAVITY = 0x02, 0x06                      # calibrated gyro Q9 rad/s; gravity vector Q8 m/s^2 (+g points up)
SIZE = {0xFB: 5, 0xFA: 5, 0x01: 10, GYRO: 10, 0x04: 10, GRAVITY: 10, 0x05: 14, 0x08: 12, 0x03: 10}


class BNO085:
    def __init__(self, bus=1, addr=0x4A, hz=50):
        self.f = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        fcntl.ioctl(self.f, 0x0703, addr)
        self.seq = [0] * 6
        self.us = int(1e6 / hz)
        self.gyro, self.up = None, None          # sensor frame: rad/s, unit vector pointing up
        self.t = 0.0                             # time of the last report
        self.count = 0
        self.errors = 0
        self.restarts = 0
        self.reset()

    def send(self, ch, data):
        n = len(data) + 4
        os.write(self.f, struct.pack("<HBB", n, ch, self.seq[ch]) + bytes(data))
        self.seq[ch] = (self.seq[ch] + 1) & 0xFF

    def recv(self):
        h = os.read(self.f, 4)
        n = struct.unpack("<H", h[:2])[0] & 0x7FFF
        if n <= 4 or n == 0x7FFF:
            return None
        p = os.read(self.f, min(n, 512))
        return p[2], p[4:]

    def feature(self, rid):
        self.send(2, struct.pack("<BBBHIII", 0xFD, rid, 0, 0, self.us, 0, 0))

    def drain(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            try:
                p = self.recv()
                if p:
                    self.parse(*p)
            except OSError:
                self.errors += 1
            time.sleep(0.002)

    def reset(self):
        try:
            self.send(1, [1])                    # executable channel: reset
        except OSError:
            pass
        self.seq = [0] * 6
        time.sleep(0.3)
        self.drain(0.5)
        self.enable()

    def enable(self):
        self.seq = [0] * 6
        for rid in (GYRO, GRAVITY):
            for _ in range(8):
                try:
                    self.feature(rid)
                    break
                except OSError:
                    time.sleep(0.01)

    def parse(self, ch, d):
        if ch == 1 and d[:1] == b"\x01" and self.t:      # the sensor restarted: switch the reports on again at once
            self.restarts += 1
            self.enable()
        if ch != 3:
            return
        i = 0
        while i < len(d) and d[i] in SIZE and i + SIZE[d[i]] <= len(d):
            if d[i] in (GYRO, GRAVITY):
                v = struct.unpack_from("<hhh", d, i + 4)
                if d[i] == GYRO:
                    self.gyro = [x / 512 for x in v]
                else:
                    n = math.sqrt(sum(x * x for x in v)) or 1.0
                    self.up = [x / n for x in v]
                self.t = time.time()
                self.count += 1
            i += SIZE[d[i]]

    def start(self):
        def run():
            last_fix = time.time()
            while True:
                try:
                    p = self.recv()
                    if p:
                        self.parse(*p)
                        continue
                except OSError:
                    self.errors += 1
                if time.time() - max(self.t, last_fix) > 1.0:      # went quiet: start it again
                    self.reset()
                    last_fix = time.time()
                time.sleep(0.002)
        threading.Thread(target=run, daemon=True).start()
        return self


if __name__ == "__main__":
    b = BNO085().start()
    n0, t0 = b.count, time.time()
    for _ in range(10):
        time.sleep(0.5)
        print("up", b.up and [round(x, 3) for x in b.up], "gyro", b.gyro and [round(x, 3) for x in b.gyro],
              f"{(b.count - n0) / (time.time() - t0):.0f} reports/s, errors {b.errors}, restarts {b.restarts}")
