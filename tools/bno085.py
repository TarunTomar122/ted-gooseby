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
    def __init__(self, bus=None, addr=0x4A, hz=50):
        if bus is None:                          # bus 8 = software I2C on the same pins (waits for the sensor properly)
            bus = 8 if os.path.exists("/dev/i2c-8") else 1
        self.bus = bus
        self.f = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        fcntl.ioctl(self.f, 0x0703, addr)
        self.seq = [0] * 6
        self.us = int(1e6 / hz)
        self.gyro, self.up = None, None          # sensor frame: rad/s, unit vector pointing up
        self.t = 0.0                             # time of the last report
        self.count = 0
        self.errors = 0
        self.restarts = 0
        self.quiet = 0
        self.rejects = []                        # garbage readings that were thrown away
        self._jump = 0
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
                # The Pi's I2C hardware can lose the first bit of a byte when the sensor stretches the clock: -200
                # (0xFF38) then reads 32568 (0x7F38). No real reading is that large, so put the lost sign bit back.
                v = tuple(x - 32768 if x > 16000 else x for x in struct.unpack_from("<hhh", d, i + 4))
                if self.accept(d[i], v):
                    self.t = time.time()
                    self.count += 1
            i += SIZE[d[i]]

    def accept(self, rid, v):
        """Use a reading only if it is physically possible. One garbage "86 degrees" made Ted go limp (15 Dec 2026)."""
        if rid == GYRO:
            g = [x / 512 for x in v]
            if max(abs(x) for x in g) > 15:                       # 860 deg/s: not Ted
                self.rejects.append(("gyro", v))
                return False
            self.gyro = g
            return True
        n = math.sqrt(sum(x * x for x in v)) / 256                # gravity always measures 9.8: a free checksum
        if not 9.3 < n < 10.3:
            self.rejects.append(("gravity size", v))
            return False
        up = [x / 256 / n for x in v]
        if self.up and time.time() - self.t < 0.1 and self._jump < 3:
            turn = math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(up, self.up)))))
            if turn > 0.35:                                       # over 20 degrees in one reading; believe it only if it repeats
                self._jump += 1
                self.rejects.append(("gravity jump", v))
                return False
        self._jump = 0
        self.up = up
        return True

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
                quiet = time.time() - self.t
                if quiet > 0.1 and time.time() - last_fix > (0.1 if quiet < 1.5 else 2.0):     # went quiet: ask again, then restart it
                    self.quiet += 1
                    if quiet < 1.5:
                        self.enable()
                    else:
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
              f"{(b.count - n0) / (time.time() - t0):.0f} reports/s, errors {b.errors}, restarts {b.restarts}, rejected {len(b.rejects)} {b.rejects[-3:]}")
