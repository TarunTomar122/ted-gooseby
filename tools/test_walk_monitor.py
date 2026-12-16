"""Offline tests of the opt-in motor monitor (TED_WALK_MONITOR=1) in calib_server.py. No serial port, no robot.

The walks here take the REAL path (s.MOCK is False): the real SDK packet handler and GroupSyncRead/Write talk to a pretend
wire that answers byte for byte like ten STS3215 servos.

    TED_MOCK=1 python tools/test_walk_monitor.py"""
import unittest
from unittest import mock

import test_calib_server as base                       # sets up the mock and forbids serial ports, before calib_server
from test_calib_server import s, tearDownModule        # noqa: F401  (removes the temporary folder)
from scservo_sdk import protocol_packet_handler

TWO_BYTES = {s.ADDR_POS, s.ADDR_GOAL, s.ADDR_SPEED, s.ADDR_TORQUE_LIMIT, s.ADDR_LOAD, s.ADDR_OFS, s.ADDR_MIN, s.ADDR_MAX, 58}
TEMP, STATUS = s.ADDR_TEMP, 65


class Wire:
    """The SDK's port: what is written is decoded, and the answers of the pretend servos (m.t) are queued to be read."""

    def __init__(self, m):
        self.m, self.is_using, self.out, self.ser = m, False, bytearray(), self
        self.sync, self.lost, self.before = [], set(), lambda n: None      # (address, length) of every sync read

    reset_input_buffer = lambda self: self.out.clear()
    clearPort = setPacketTimeout = lambda self, *a: None

    def isPacketTimeout(self):
        return not self.out

    def readPort(self, n):
        got = list(self.out[:n])
        del self.out[:n]
        return got

    def regs(self, i, a, n):
        mem = [0] * 128
        for k, v in self.m.t[i].items():
            if k != "raw":
                mem[k] = v & 0xFF
                if k in TWO_BYTES:
                    mem[k + 1] = v >> 8
        return mem[a:a + n]

    def answer(self, i, data=()):
        if i not in self.lost:
            p = [i, len(data) + 2, self.m.t[i].get(STATUS, 0), *data]
            self.out += bytes([255, 255, *p, ~sum(p) & 255])

    def put(self, i, a, data):
        if a in TWO_BYTES:
            self.m.write1ByteTxRx(None, i, a, data[0] | data[1] << 8)
        else:
            self.m.write1ByteTxRx(None, i, a, data[0])

    def writePort(self, p):
        assert p[-1] == ~sum(p[2:-1]) & 255
        i, what, d = p[2], p[4], p[5:-1]
        if what == 2:
            self.answer(i, self.regs(i, d[0], d[1]))
        elif what == 3:
            self.put(i, d[0], d[1:])
            self.answer(i)
        elif what == 130:
            self.sync.append((d[0], d[1]))
            self.before(len(self.sync))
            for i in d[2:]:
                self.answer(i, self.regs(i, d[0], d[1]))
        elif what == 131:
            for k in range(2, len(d), d[1] + 1):
                self.put(d[k], d[0], d[k + 1:k + 1 + d[1]])
        else:
            raise AssertionError(f"unexpected instruction {what}")
        return len(p)


class Monitor(base.Walk):
    locals().update({n: None for n in dir(base.Walk) if n.startswith("test_")})    # only its helpers, not its tests

    def setUp(self):
        super().setUp()
        self.w = Wire(self.m)
        sdk = protocol_packet_handler()
        for name, v in {"MOCK": False, "WALK_MONITOR": True, "port": self.w, "ph": sdk, "mount_yaw": 0.0, "sync": None, "HOT_LEN": 1,
                        "body_imu": lambda: ([0.0] * 3, list(s.mock_up), 0.0)}.items():
            p = mock.patch.object(s, name, v)
            p.start()
            self.addCleanup(p.stop)
        for i in s.IDS:
            self.m.t[i].update({TEMP: 30 + i, STATUS: 0, s.ADDR_TORQUE_LIMIT: 300})

    def at_tick(self, n, do):
        """do() just before the motors answer the first sync read after n policy targets."""
        done = []

        def before(_):
            if len(self.sent) >= n and not done:
                done.append(1)
                do()
        self.w.before = before

    def walk(self):
        self.start()
        return self.finish()

    def assertRefused(self, words):
        self.assertIn("did not start: " + words, self.walk())
        self.assertEqual((self.m.writes, self.ramps, self.sent), ([], [], []), "something was written")
        d = self.logs()[1]
        self.assertIn(words, d["fault"])
        return d

    def assertAllLoose(self, words, targets):
        note = self.walk()
        self.assertIn(words, note)
        self.assertEqual(self.torque(), [0] * 10)
        self.assertEqual(self.ramps, [2.5], "there was a move back to the crouch")
        self.assertEqual(len(self.sent), targets, "a target was sent after the bad sample")
        self.assertEqual([w[1:] for w in self.m.writes[-10:]], [(s.ADDR_TORQUE, 0)] * 10)
        self.assertEqual(s.goal, {})
        d = self.logs()[1]
        self.assertIn(words, d["fault"])
        return d

    def test_healthy_walk(self):
        self.m.t[4][TEMP] = 50                           # exactly 50 may start
        self.at_tick(5, lambda: self.m.t[4].update({TEMP: 59}))
        self.start(.6)
        self.assertIn("time is up", self.finish())
        self.assertEqual(self.ramps, [2.5, 1.0])
        self.assertIn((56, 10), self.w.sync)
        _, d, npy = self.logs()
        self.assertIsNone(d["fault"])
        self.assertEqual(d["monitor"], {"max_temp_c": {s.TED_IDS[i]: 59 if i == 4 else 30 + i for i in s.IDS}})
        self.assertEqual(base.np.load(npy[0]).shape[1], 41)

    def test_refuses_to_start(self):
        for reg, v, words in ((TEMP, 51, "is too hot (51 C)"), (TEMP, 0, "gives an invalid temperature (0)"),
                              (TEMP, 255, "gives an invalid temperature (255)"), (STATUS, 32, "reports overload"),
                              (STATUS, 4, "reports overheating"), (STATUS, 8, "reports too much current"),
                              (STATUS, 2, "reports an angle sensor fault"), (STATUS, 64, "reports an unknown fault")):
            for i in (1, 9, 10):
                with self.subTest(words, motor=i):
                    self.setUp()
                    self.m.t[i][reg] = v
                    self.assertRefused(f"{s.label(i)} {words}")
                    self.assertEqual(len(self.w.sync), 1, "a bad sample was asked for again")

    def test_refuses_without_a_temperature(self):
        for i in (1, 10):
            with self.subTest(motor=i):
                self.setUp()
                self.w.lost.add(i)
                self.assertRefused(f"{s.label(i)} did not give its temperature")

    def test_refusal_leaves_held_motors_alone(self):
        self.m.t[9][TEMP] = 55
        for i in s.IDS:
            self.m.t[i][s.ADDR_TORQUE] = 1
            s.goal[i] = self.m.t[i][s.ADDR_GOAL]
        self.assertRefused("right knee (motor 9) is too hot (55 C)")
        self.assertEqual(self.torque(), [1] * 10)

    def test_one_lost_reply_at_the_start_is_asked_again(self):
        self.w.before = lambda n: self.w.lost.add(4) if n == 1 else self.w.lost.clear()
        self.start(.2)
        self.assertIn("time is up", self.finish())

    def test_trouble_in_the_walk_makes_all_loose_at_once(self):
        for reg, v, words in ((TEMP, 60, "is too hot (60 C)"), (TEMP, 70, "is too hot (70 C)"), (TEMP, 0, "invalid temperature"),
                              (STATUS, 32, "reports overload"), (STATUS, 4, "reports overheating"),
                              (STATUS, 8, "reports too much current")):
            with self.subTest(words):
                self.setUp()
                self.at_tick(7, lambda: self.m.t[9].update({reg: v}))
                d = self.assertAllLoose(words, 7)
                got, = d["monitor"]["trouble"].values()
                self.assertEqual(got["temp_c" if reg == TEMP else "status"], v)
                if v in (60, 70):
                    self.assertEqual(d["monitor"]["max_temp_c"][s.TED_IDS[9]], v)

    def test_one_false_temperature_does_not_stop_a_walk(self):
        for v in (84, 0, 255):
            with self.subTest(v), mock.patch.object(s, "HOT_LEN", 5):
                self.setUp()
                s.HOT_LEN = 5
                old, hot = self.m.t[9][TEMP], []

                def before(_):                              # 4 bad readings, a good one, 4 bad ones, then good
                    if len(self.sent) >= 3:
                        hot.append(1)
                        self.m.t[9][TEMP] = v if len(hot) in (1, 2, 3, 4, 6, 7, 8, 9) else old
                self.w.before = before
                self.start(.6)
                self.assertIn("time is up", self.finish())
                self.assertEqual(self.logs()[1]["monitor"]["odd_temps"], [[s.TED_IDS[9], v]] * 2)

    def test_a_motor_that_stays_hot_stops_the_walk(self):
        s.HOT_LEN = 5
        self.at_tick(7, lambda: self.m.t[9].update({TEMP: 70}))
        self.assertAllLoose("right knee (motor 9) is too hot (70 C)", 11)

    def test_hot_motor_counts_when_a_later_one_is_silent(self):
        self.at_tick(7, lambda: (self.m.t[4].update({TEMP: 65}), self.w.lost.add(9)))
        self.start()
        self.wait(lambda: len(self.sent) == 7 and 9 in self.w.lost)
        note = self.finish()
        self.assertIn("left knee (motor 4) is too hot (65 C)", note)
        self.assertEqual((len(self.sent), self.torque()), (7, [0] * 10))

    def test_hot_before_the_first_step(self):
        self.w.before = lambda n: self.m.t[4].update({TEMP: 61}) if n > 1 and (56, 10) == self.w.sync[-1] else None
        self.assertAllLoose("left knee (motor 4) is too hot (61 C)", 0)

    def test_fault_in_the_settings_check_makes_all_loose(self):
        real = s.read_settings
        with mock.patch.object(s, "read_settings", lambda i: {**real(i), "status": 32 if i == 4 else 0}):
            self.assertAllLoose("did not start walking: left knee (motor 4) reports overload", 0)

    def test_no_targets_on_lost_replies(self):
        self.at_tick(7, lambda: self.w.lost.add(4))
        self.assertIn("left knee (motor 4) stopped answering", self.walk())
        self.assertEqual((len(self.sent), self.torque()), (7, [0] * 10))

    def test_voltage_bit_is_left_to_the_battery_check(self):
        for i in s.IDS:
            self.m.t[i][STATUS] = 1
        self.start(.2)
        self.assertIn("time is up", self.finish())

    def test_stop_relax_all_and_tilt_as_before(self):
        for what in ("policy_stop", "relax_all", "tilt"):
            with self.subTest(what):
                self.setUp()
                self.start()
                self.wait(lambda: len(self.sent) > 5)
                if what == "tilt":
                    s.mock_up[:] = [1.0, 0.0, 0.0]
                else:
                    self.assertEqual(self.post(cmd=what), {"ok": True})
                self.assertIn("tipped over" if what == "tilt" else "stopped", self.finish())
                self.assertEqual(self.torque(), [int(what == "policy_stop")] * 10)
                self.assertIsNone(self.logs()[1]["fault"])

    def test_off_is_the_old_read(self):
        with mock.patch.object(s, "WALK_MONITOR", False):
            self.m.t[4].update({TEMP: 90})
            self.start(.2)
            self.assertIn("time is up", self.finish())
        self.assertEqual(set(self.w.sync), {(56, 2), (56, 4)})
        self.assertNotIn("monitor", self.logs()[1])

    def test_mapped_motor_numbers(self):
        with mock.patch.dict(s.bus_map, {4: 9, 9: 4}):
            self.m.t[9][TEMP] = 52
            with self.assertRaisesRegex(s.MotorTrouble, r"^left knee \(motor 9\) is too hot"):
                s.read_pos_speed(51)

    def test_pretend_ted_is_watched_too(self):
        with mock.patch.object(s, "MOCK", True), mock.patch.object(s, "ph", self.m):
            self.m.t[4][TEMP] = 60
            self.assertRaises(s.MotorTrouble, s.read_pos_speed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
