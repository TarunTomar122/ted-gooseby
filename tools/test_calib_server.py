"""Offline tests of the walking safety checks in calib_server.py. Pretend motors only: no serial port, no network, no robot.

    TED_MOCK=1 python tools/test_calib_server.py"""
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="ted_test_"))
os.environ["TED_MOCK"] = "1"                          # before the import: never look for a servo board
os.environ["TED_CAL"] = str(TMP / "cal.json")
os.environ.pop("TED_TORQUE", None)
os.environ.pop("TED_POLICIES", None)
SIGN = {i: 1 if i % 2 else -1 for i in range(1, 11)}
CAL_TEXT = json.dumps({"offsets_stored": "test", "raw_zero": {
    str(i): {"raw": 2048, "offset": 0, "sign": SIGN[i]} for i in range(1, 11)}})
(TMP / "cal.json").write_text(CAL_TEXT)
sys.path.insert(0, str(HERE))
import serial                                          # noqa: E402

serial.Serial = mock.Mock(side_effect=AssertionError("a test tried to open a serial port"))
import numpy as np                                     # noqa: E402

import calib_server as s                               # noqa: E402

CROUCH = [0, 0, -31.5, 63, -31.5] * 2
REAL_RAMP, REAL_SEND = s.ramp, s.send_targets


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class Motors(s.MockPH):
    """Pretend motors that can go wrong, and that remember every write."""

    def __init__(self):
        super().__init__()
        self.writes, self.deaf, self.dead, self.stuck, self.status, self.after_read = [], set(), set(), {}, {}, None
        for i, deg in zip(s.IDS, CROUCH):
            self.t[i].update({"raw": s.MID + round(SIGN[i] * deg * s.STEPS / 360), s.ADDR_MAX_ACC: s.FULL_ACC})
            self.t[i][s.ADDR_POS] = self.t[i]["raw"]

    def write1ByteTxRx(self, port, i, a, v):
        self.writes.append((i, a, v))
        if i in self.dead:
            return -6, 0
        if (i, a, v) in self.deaf:
            return 0, 0                                # says yes, changes nothing
        super().write1ByteTxRx(port, i, a, v)
        return 0, 0

    write2ByteTxRx = write1ByteTxRx

    def read1ByteTxRx(self, port, i, a):
        return (0, -6, 0) if i in self.dead else super().read1ByteTxRx(port, i, a)

    read2ByteTxRx = read1ByteTxRx

    def readTxRx(self, port, i, a, n):
        if self.after_read:
            self.after_read(i)
        if i in self.dead:
            return [], -6, 0
        d, c, _ = super().readTxRx(port, i, a, n)
        return d, c, self.status.get(i, 0)

    def freeze(self, i):
        """Joint i jams where it is now (its raw position can no longer change)."""
        class Jam(dict):
            def __setitem__(self, k, v):
                if k != "raw":
                    super().__setitem__(k, v)
        self.t[i] = Jam(self.t[i])

    def drag(self, i, share):
        """Joint i still answers, but makes only this share of the movement it is asked for. Returns a function that ends it."""
        class Slow(dict):
            def __setitem__(self, k, v):
                super().__setitem__(k, around + share * (v - around) if k == s.ADDR_GOAL else v)
        around = self.t[i][s.ADDR_GOAL]
        self.t[i] = Slow(self.t[i])

        def free():
            self.t[i] = dict(self.t[i])
        return free


class Walk(unittest.TestCase):
    def setUp(self):
        (TMP / "cal.json").write_text(CAL_TEXT)
        s.mount_yaw = None
        s.goal.clear()
        s.owner.clear()
        s.load_signs()
        s.mock_up[:] = [0.0, 0.0, 1.0]
        s.run.clear()
        s.run.update(on=False, limp=False, cmd=(0.0, 0.0, 0.0), note="", hz=0.0)
        s.ph = self.m = Motors()
        self.ramps, self.sent, self.faster = [], [], 10

        def ramp(targets, seconds, *a, **k):
            self.ramps.append(seconds)
            return REAL_RAMP(targets, seconds / self.faster, *a, **k)

        def send(rad):
            self.sent.append([float(v) for v in rad])
            REAL_SEND(rad)
        for name, f in (("ramp", ramp), ("send_targets", send)):
            p = mock.patch.object(s, name, f)
            p.start()
            self.addCleanup(p.stop)
        shutil.rmtree(TMP / "runs", ignore_errors=True)

    def start(self, seconds=0.0, name="clock_walk", vx=0.08):
        """Balance, and with vx also a forward key that is held from the first moment it counts until the walk ends."""
        s.run.update(on=True, busy=True, limp=False, policy=name, cmd=s.STAND)
        self.th = th = threading.Thread(target=s.policy_thread, args=(seconds, name), daemon=True)
        th.start()

        def hold():
            while th.is_alive():
                run = dict(s.run)
                if run.get("steer_id"):
                    self.post(cmd="policy_keys", steer_id=run["steer_id"], seq=run["steer_seq"] + 1, vx=vx, wz=0)
                time.sleep(.05)
        if vx:
            threading.Thread(target=hold, daemon=True).start()

    def finish(self, t=25):
        self.th.join(t)
        self.assertFalse(self.th.is_alive(), "the walk never ended")
        self.assertFalse(s.run["on"] or s.run["busy"])
        return s.run["note"]

    def wait(self, f, t=8):
        end = time.time() + t
        while not f():
            self.assertLess(time.time(), end, "waited too long")
            time.sleep(0.01)

    def post(self, meanwhile=lambda: None, **req):
        """The real web handler, without a socket. meanwhile: happens after the request came in, before it has the lock."""
        h, out = object.__new__(s.H), []
        body = json.dumps(req).encode()

        def read(n):
            meanwhile()
            return body
        h.headers, h.rfile, h.send = {"Content-Length": len(body)}, mock.Mock(read=read), lambda o, *a: out.append(o)
        h.do_POST()
        return out[0]

    def logs(self):
        txt, = (TMP / "runs").glob("*.txt")
        line, details = txt.read_text().splitlines()
        return line, json.loads(details.removeprefix("details ")), list((TMP / "runs").glob("*.npy"))

    def torque(self):
        return [self.m.t[i][s.ADDR_TORQUE] for i in s.IDS]

    def assertHeldStill(self):
        """Still holding (not limp), posing speed, and no move back to the crouch."""
        self.assertEqual(self.torque(), [1] * 10)
        self.assertEqual(self.ramps, [2.5], "there was a corrective move")

    def assertLoose(self):
        """Every motor let go, and no move after the one into the crouch."""
        self.assertEqual(self.torque(), [0] * 10)
        self.assertEqual(self.ramps, [2.5], "there was a corrective move")

    def assertNeverStarted(self, *words, loose=False):
        note = self.finish()
        for w in words:
            self.assertIn(w, note)
        self.assertEqual(self.sent, [], "a policy target was sent")
        self.assertLoose() if loose else self.assertHeldStill()
        line, details, npy = self.logs()
        self.assertTrue(details["fault"])
        self.assertEqual(npy, [])
        return details

    # ---- healthy
    def test_healthy_walks(self):
        for name in ("clock_walk", "r5_best"):
            with self.subTest(name):
                self.setUp()
                self.start(3.0, name)
                self.assertIn("time is up", self.finish())
                self.assertGreater(len(self.sent), 100)
                self.assertEqual(self.ramps, [2.5, 1.0])            # ends in the crouch as before
                line, details, npy = self.logs()
                self.assertIn(f"policy {name};", line)               # was overwritten by the file name
                self.assertIsNone(details["fault"])
                self.assertEqual(details["settings"]["4"]["speed"], 0)
                self.assertEqual(details["settings after"]["4"]["speed"], s.SPEED)
                a = np.load(npy[0])
                self.assertEqual((a.shape[1], a.dtype), (41, np.float32))   # t, gyro, up, cmd, q, qd, targets, volt

    def test_normal_lag_is_not_a_fault(self):
        f, hist = s.Follow(), [[0.0] * 10] * 4                        # 80 ms late, 60 % of the movement
        for k in range(500):
            self.assertIsNone(f.check([.6 * v for v in hist[-4]]))
            t = [.5 * math.sin(2 * math.pi * k * .02 / .45 + j) for j in range(10)]
            hist.append(t)
            f.sent(t)

    # ---- settings
    def test_wrong_settings_stop_the_walk(self):
        for what, addr, v, kept in (("speed", s.ADDR_SPEED, 0, s.SPEED), ("acceleration", s.ADDR_ACC, s.FULL_ACC, s.ACC),
                                    ("torque limit", s.ADDR_TORQUE_LIMIT, s.POLICY_TORQUE, s.TORQUE_LIMIT)):
            with self.subTest(what):
                self.setUp()
                self.m.deaf.add((4, addr, v))
                self.start()
                self.assertNeverStarted("left knee (motor 4)", f"{what} is {kept}, not {v}")
                self.assertEqual(self.m.writes.count((4, addr, v)), 3)      # bounded
                self.assertEqual(self.m.writes.count((5, addr, v)), 1)      # good motors are not written again
                self.assertEqual({w[2] for w in self.m.writes if w[1] == s.ADDR_TORQUE_LIMIT}, {s.TORQUE_LIMIT, s.POLICY_TORQUE})
                for i in s.IDS:                                              # back to what held the crouch
                    self.assertEqual([self.m.t[i][a] for a in (s.ADDR_SPEED, s.ADDR_ACC, s.ADDR_TORQUE_LIMIT)], [s.SPEED, s.ACC, s.TORQUE_LIMIT])

    def test_one_lost_write_is_repeated(self):
        self.m.deaf.add((4, s.ADDR_SPEED, 0))
        self.m.after_read = lambda i: self.m.deaf.clear()
        self.start(0.5)
        self.assertIn("time is up", self.finish())
        self.assertEqual(self.m.writes.count((4, s.ADDR_SPEED, 0)), 2)

    def test_old_acceleration_cap_stops_the_walk_and_is_not_written(self):
        self.m.t[9][s.ADDR_MAX_ACC] = 50
        self.start()
        self.assertNeverStarted("right knee (motor 9)", "acceleration cap is 50, not 254")
        self.assertFalse([w for w in self.m.writes if w[1] in (s.ADDR_MAX_ACC, s.ADDR_LOCK)])

    def test_protection_is_respected(self):
        self.m.status[4] = 32
        self.start()
        details = self.assertNeverStarted("left knee (motor 4) reports overload", loose=s.WALK_MONITOR)    # monitored: let go
        if s.WALK_MONITOR:
            self.assertIn("left knee (motor 4) reports overload", details["fault"])
            self.assertNotIn("no answer when relaxed", details)
        self.assertEqual(self.m.writes.count((4, s.ADDR_TORQUE_LIMIT, s.POLICY_TORQUE)), 1)

    def test_motor_silent_during_the_check(self):
        self.m.after_read = lambda i: self.m.dead.add(7)
        self.start()
        note = self.assertNeverStarted("right hip roll (motor 7) did not answer", "not slowed down again")
        self.assertIsNone(note["settings"]["7"])

    def test_motor_silent_before_the_crouch_never_jumps(self):
        with mock.patch.object(s, "positions", lambda: {i: None if i == 4 else s.MID for i in s.IDS}):
            self.start()
            note = self.finish()
        self.assertIn("left knee (motor 4) did not answer", note)
        self.assertFalse([w for w in self.m.writes if w[1] == s.ADDR_GOAL])

    # ---- while walking
    def test_jammed_joint_holds_still(self):
        self.start()
        self.wait(lambda: len(self.sent) > 75)
        self.m.freeze(4)
        n, w = len(self.sent), len(self.m.writes)
        note = self.finish(6)
        self.assertIn("left knee (motor 4) is not following", note)
        self.assertLess((len(self.sent) - n) * .02, 1.5)
        self.assertHeldStill()
        self.assertEqual(self.m.t[4][s.ADDR_GOAL], self.m.t[4][s.ADDR_POS])     # no longer pushing
        self.assertFalse([x for x in self.m.writes[w:] if x[1:] == (s.ADDR_TORQUE, 0)])
        self.assertEqual({self.m.t[i][s.ADDR_SPEED] for i in s.IDS}, {s.SPEED})
        line, details, npy = self.logs()
        self.assertIn("left knee", details["fault"])
        self.assertIn("load", details["stuck motor"])
        self.assertEqual(np.load(npy[0]).shape[1], 41)

    def drag_knee(self):
        """Walk with a left knee that makes a tenth of its movement, until the warning is up."""
        self.start()
        self.wait(lambda: len(self.sent) > 75)
        free = self.m.drag(4, .1)
        self.wait(lambda: "warning" in s.run["note"])
        return free

    def test_slow_joint_is_a_warning_and_the_walk_goes_on(self):
        import policy
        steps, real = [], policy.Policy.step

        def step(*a):
            steps.append(1)
            return real(*a)
        with mock.patch.object(policy.Policy, "step", step), mock.patch("builtins.print") as out:
            free = self.drag_knee()
            self.assertIn("running; warning: left knee (motor 4) moves less than asked", s.run["note"])
            n, k, w = len(self.sent), len(steps), len(self.m.writes)
            self.wait(lambda: len(self.sent) >= n + 150)                        # 3 s more, far past the jam limit
            self.assertGreaterEqual(len(steps), k + 150)
            self.assertGreater(np.ptp([t[3] for t in self.sent[n:]]), math.radians(15))     # the real targets, not held ones
            self.assertFalse([x for x in self.m.writes[w:] if x[1] != s.ADDR_GOAL])         # same torque, speed, acceleration
            free()
            self.wait(lambda: s.run["note"] == "running")                       # he recovers: the warning goes
            n = len(self.sent)
            self.wait(lambda: len(self.sent) > n + 20)
            self.post(cmd="policy_stop")
            note = self.finish(6)
        self.assertIn("Last run: stopped; warning: left knee (motor 4)", note)
        self.assertEqual(self.ramps, [2.5, 1.0])
        self.assertEqual(sum("Warning" in str(c) for c in out.mock_calls), 1)
        line, details, npy = self.logs()
        self.assertIsNone(details["fault"])
        self.assertEqual(list(details["slow_joints"]), ["left knee (motor 4)"])
        bad = details["slow_joints"]["left knee (motor 4)"]
        self.assertGreater(bad["asked_deg"], 15)
        self.assertLess(bad["moved_deg"], .2 * bad["asked_deg"])
        self.assertGreater(bad["readings"], 100)
        self.assertGreater(bad["first_s"], 1)
        self.assertEqual(np.load(npy[0]).shape, (len(self.sent), 41))

    def test_slow_joint_that_then_jams_still_stops(self):
        self.drag_knee()
        n = len(self.sent)
        self.m.freeze(4)
        self.assertIn("left knee (motor 4) is not following", self.finish(6))
        self.assertLess((len(self.sent) - n) * .02, 1.5)
        self.assertHeldStill()
        self.assertEqual(self.m.t[4][s.ADDR_GOAL], self.m.t[4][s.ADDR_POS])

    def test_relax_all_works_during_a_warning(self):
        self.drag_knee()
        self.assertEqual(self.post(cmd="relax_all"), {"ok": True})
        self.finish(6)
        self.assertEqual(self.torque(), [0] * 10)

    def follow(self, knee, n=400):
        """Knee asked for 16 degrees every 0.6 s; knee(k, target) is where it is. Returns (reading, fault) at the stop, and Follow."""
        f, t = s.Follow(), 0.0
        for k in range(n):
            hit = f.check([0.0] * 3 + [math.radians(knee(k, t))] + [0.0] * 6)
            if hit:
                return (k, hit), f
            t = 8 * math.sin(2 * math.pi * k * .02 / .6)
            f.sent([0.0] * 3 + [math.radians(t)] + [0.0] * 6)
        return None, f

    def test_slow_or_jammed(self):
        rng = np.random.default_rng(0)
        hit, f = self.follow(lambda k, t: t / 8)                                # the r6_gentle run: 2 of 16 degrees
        self.assertIsNone(hit)
        self.assertEqual((f.slow, f.worst[4]["times"]), ({4}, 1))
        self.assertAlmostEqual(f.worst[4]["moved_deg"], 2, delta=.3)
        jams = {"still": lambda k, t: 0,
                "noise": lambda k, t: rng.uniform(-.5, .5),
                "flicker": lambda k, t: .5 * (-1) ** k,
                "odd readings": lambda k, t: 20 * (k % 10 == 0),                # each one alone looks like 20 degrees
                "noise and odd readings": lambda k, t: rng.uniform(-.3, .3) + 20 * (k % 12 == 0)}
        for name, knee in jams.items():
            with self.subTest(name):
                hit, f = self.follow(knee)
                self.assertIsNotNone(hit)
                self.assertEqual(hit[1][0], 4)
                self.assertLess(hit[0], 70)
        for name, before in (("slow", .125), ("healthy", .9)):                  # old movement does not count for long
            with self.subTest(name):
                hit, f = self.follow(lambda k, t: before * t if k < 200 else 0)
                self.assertIsNotNone(hit)
                self.assertLess(hit[0], 200 + 55)

    def test_slow_joint_far_off_still_stops(self):
        hit, f = self.follow(lambda k, t: t / 8 + (35 if k >= 200 else 0))      # it still moves, but somewhere else
        self.assertEqual(hit[1][0], 4)
        self.assertIn("asked for", hit[1][1])
        self.assertLess(hit[0], 215)

    def test_joint_pushed_away_is_caught(self):
        f = s.Follow()
        hits = []
        for k in range(40):
            hits.append(f.check([0.0] * 9 + [0.5 if k >= 15 else 0.0]))         # 29 degrees off and staying there
            f.sent([0.0] * 10)
        first = next(k for k, h in enumerate(hits) if h)
        self.assertEqual((first, hits[first][0]), (24, 10))

    def test_lost_motor_still_goes_loose(self):
        self.start()
        self.wait(lambda: len(self.sent) > 20)
        with mock.patch.object(s, "read_pos_speed", lambda: s.run.update(lost=6)):
            note = self.finish(5)
        self.assertIn("right hip yaw (motor 6) stopped answering", note)
        self.assertEqual(self.torque(), [0] * 10)

    def test_a_few_lost_readings_are_fine(self):
        self.start(1.0)
        self.wait(lambda: len(self.sent) > 10)
        real, left = s.read_pos_speed, [4]

        def flaky():
            left[0] -= 1
            return None if left[0] >= 0 else real()
        with mock.patch.object(s, "read_pos_speed", flaky):
            self.assertIn("time is up", self.finish())
        details = self.logs()[1]
        self.assertEqual((details["missed_reads"], details["steps"]), (4, len(self.sent)))      # no made-up rows

    def miss(self, n):
        """Lose the next n readings. Returns [(when, targets sent so far, policy steps so far)] of each reading from then on."""
        import policy
        seen, real, step, steps = [], s.read_pos_speed, policy.Policy.step, []

        def flaky():
            seen.append((time.perf_counter(), len(self.sent), len(steps)))
            if len(seen) > n:
                return real()
            s.run["lost"] = 6

        def counted(*a):
            steps.append(1)
            return step(*a)
        for p in (mock.patch.object(policy.Policy, "step", counted), mock.patch.object(s, "read_pos_speed", flaky)):
            p.start()
            self.addCleanup(p.stop)
        return seen

    def test_no_step_and_no_targets_without_a_reading(self):
        self.start(1.0, "r5_best")
        self.wait(lambda: len(self.sent) > 10)
        with s.lock:
            seen = self.miss(5)                             # the most that is allowed
        self.assertIn("time is up", self.finish())
        self.assertEqual(len({r[1] for r in seen[:6]}), 1, "a target was sent without a reading")
        self.assertEqual([r[2] for r in seen[:8]], [0] * 6 + [1, 2])
        self.assertGreater(seen[5][0] - seen[0][0], .08)    # still 50 Hz, not a busy loop
        self.assertEqual(self.logs()[1]["missed_reads"], 5)

    def test_the_sixth_lost_reading_in_a_row_still_goes_loose(self):
        self.start()
        self.wait(lambda: len(self.sent) > 10)
        with s.lock:
            n, seen = len(self.sent), self.miss(99)
        self.assertIn("right hip yaw (motor 6) stopped answering", self.finish(5))
        self.assertEqual((len(seen), len(self.sent)), (6, n))
        self.assertEqual(self.torque(), [0] * 10)
        self.assertEqual(self.logs()[1]["missed_reads"], 6)

    def test_fall_goes_loose_even_if_one_motor_raises(self):
        self.start()
        self.wait(lambda: len(self.sent) > 20)
        real = self.m.write1ByteTxRx

        def bad(port, i, a, v):
            if i == 2 and a == s.ADDR_TORQUE:
                raise IndexError("short reply")
            return real(port, i, a, v)
        self.m.write1ByteTxRx = bad
        s.mock_up[:] = [1.0, 0.0, 0.0]
        note = self.finish(5)
        self.assertIn("tipped over", note)
        self.assertIn("SWITCH THE POWER OFF, no answer from left hip roll (motor 2)", note)
        self.assertEqual(self.torque(), [0, 1] + [0] * 8)
        self.assertEqual(self.ramps, [2.5])

    # ---- the person steps in
    def test_stop_goes_back_to_the_crouch(self):
        self.start()
        self.wait(lambda: len(self.sent) > 20)
        self.assertEqual(self.post(cmd="policy_stop"), {"ok": True})
        self.assertIn("stopped", self.finish(6))
        self.assertEqual(self.ramps, [2.5, 1.0])
        self.assertEqual(self.torque(), [1] * 10)

    def test_stop_during_the_check_sends_nothing(self):
        self.m.after_read = lambda i: s.run.update(on=False)
        self.start()
        self.assertIn("stopped", self.finish(6))
        self.assertEqual(self.sent, [])
        self.assertEqual({self.m.t[i][s.ADDR_SPEED] for i in s.IDS}, {s.SPEED})

    def test_relax_all_wins_at_every_stage(self):
        stages = {"crouch": lambda: self.ramps and s.goal, "check": lambda: s.run["note"] == "checking the motors", "walk": lambda: len(self.sent) > 20,
                  "end": lambda: self.ramps[-1:] == [1.0]}
        for name, ready in stages.items():
            with self.subTest(name):
                self.setUp()
                if name == "check":
                    self.m.after_read = lambda i: time.sleep(.02)
                self.start(0.3 if name == "end" else 0)
                self.wait(ready)
                t = time.time()
                self.assertEqual(self.post(cmd="relax_all"), {"ok": True})
                self.assertLess(time.time() - t, .3)
                n = len(self.m.writes)
                self.finish(6)
                time.sleep(.1)
                self.assertEqual(self.torque(), [0] * 10)
                self.assertFalse([w for w in self.m.writes[n:] if w[1] in (s.ADDR_TORQUE, s.ADDR_GOAL)])

    def test_waiting_ramp_cannot_undo_relax_all(self):
        with s.lock:                                        # the ramp is now waiting for the lock
            th = threading.Thread(target=REAL_RAMP, args=({4: 10.0}, 1.0))
            s.goal[4] = s.MID
            th.start()
            time.sleep(.05)
        time.sleep(.12)
        s.lock.acquire()
        time.sleep(.08)                                     # past its sleep, waiting again
        s.halt_now(True)
        s.relax_every()
        s.lock.release()
        th.join(3)
        self.assertEqual(self.torque(), [0] * 10)

    def test_stop_on_the_way_to_the_crouch_stays_there(self):
        for stage, faster in (("moving", 1), ("arriving", 10)):      # while the goals still move, and after that
            with self.subTest(stage):
                self.setUp()
                self.faster = faster
                for i in s.IDS:
                    self.m.t[i].update({"raw": s.MID, s.ADDR_POS: s.MID})
                self.start()
                self.wait(lambda: abs(self.m.t[4]["raw"] - s.MID) > 60)
                t = time.time()
                self.assertEqual(self.post(cmd="policy_stop"), {"ok": True})
                self.assertIn("stopped", self.finish(2))
                self.assertLess(time.time() - t, 1)
                self.assertEqual((self.sent, self.ramps), ([], [2.5]))
                self.assertEqual(self.torque(), [1] * 10)
                at = self.m.t[4]["raw"]
                time.sleep(.2)
                self.assertLess(abs(self.m.t[4]["raw"] - at), 15)
                self.assertLess(abs(at - s.MID), 400)                # nowhere near the crouch (717 steps)
                self.assertIsNone(self.logs()[1]["fault"])

    # ---- who may move the motors
    def worker(self, **req):
        """Send a request, but keep its worker thread from starting. Returns the worker, to run when the test likes."""
        with mock.patch.object(s.threading, "Thread") as T:
            self.assertEqual(self.post(**req), {"ok": True})
        (_, k), = T.call_args_list
        return lambda: k["target"](*k["args"], **k.get("kwargs", {}))

    def moves(self, since):
        return [w for w in self.m.writes[since:] if w[1] in (s.ADDR_TORQUE, s.ADDR_GOAL)]

    MOVES = {"test": dict(id=4), "pose": dict(targets={"4": 10}, seconds=.1)}
    REQUESTS = {**MOVES, "policy": dict(name="clock_walk"), "store_offsets": {}, "hold": dict(id=4), "hold_all": {}, "relax": dict(id=4),
                "set": dict(id=4, deg=5), "goto": dict(id=4, deg=5), "nudge": dict(id=4, deg=1), "set_zero": dict(id=4),
                "shift_zero": dict(id=4, deg=1), "match": dict(corr={"4": 1}), "undo_match": {}, "set_motors": dict(found={}),
                "sign": dict(id=4, sign=-1), "imu_yaw": dict(deg=90)}

    def test_only_one_of_many_walk_requests_wins(self):
        real, ran, out, gate, done = s.policy_ready, [], [], threading.Barrier(8), threading.Event()

        def slow():
            r = real()
            time.sleep(.02)                                 # plenty of time for the others to get in between
            return r

        def ask():
            gate.wait()
            out.append(self.post(cmd="policy", name="clock_walk"))
        with mock.patch.object(s, "policy_ready", slow), mock.patch.object(s, "policy_thread", lambda *a: (ran.append(a), done.wait(5))):
            ths = [threading.Thread(target=ask) for _ in range(8)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(5)
            done.set()
        self.assertEqual((out.count({"ok": True}), len(out), len(ran)), (1, 8, 1))

    def test_everything_else_is_refused_until_the_walk_is_over(self):
        cal = (TMP / "cal.json").read_text()
        for on in (True, False):
            s.run.update(on=on, busy=True)
            for cmd, req in self.REQUESTS.items():
                with self.subTest(cmd, on=on):
                    self.assertIn("running" if on else "still stopping", self.post(cmd=cmd, **req)["error"])
        self.assertEqual((self.m.writes, (TMP / "cal.json").read_text(), s.mount_yaw), ([], cal, None))
        s.run["cmd"] = (.05, 0.0, 0.0)
        self.assertEqual(self.post(cmd="policy_cmd", vx=0, wz=0), {"ok": True})
        self.assertEqual(s.run["cmd"], s.STAND)

    def test_refused_during_the_last_crouch(self):
        self.faster = 1
        self.start(.1)
        self.wait(lambda: self.ramps[-1:] == [1.0])
        self.assertTrue(s.run["busy"] and not s.run["on"])
        for cmd in ("test", "pose", "hold_all", "store_offsets", "policy"):
            self.assertIn("still stopping", self.post(cmd=cmd, **self.REQUESTS[cmd])["error"])
        self.finish(6)
        self.assertEqual(self.torque(), [1] * 10)
        self.assertEqual(self.post(cmd="hold", id=4), {"ok": True})       # and free again afterwards

    def test_relax_all_beats_a_worker_that_has_not_started(self):
        for cmd in ("test", "pose", "policy"):
            with self.subTest(cmd):
                self.setUp()
                go = self.worker(cmd=cmd, **self.REQUESTS[cmd])
                self.assertEqual(self.post(cmd="relax_all"), {"ok": True})
                n = len(self.m.writes)
                go()
                self.assertEqual((self.moves(n), self.torque(), s.goal), ([], [0] * 10, {}))
                self.assertFalse(s.run["on"] or s.run.get("busy"))

    def test_relax_all_beats_a_sleeping_test(self):
        go, n = self.worker(cmd="test", id=4), []

        def sleep(t):
            if t == 2.5:
                self.assertEqual(self.torque()[3], 1)
                self.post(cmd="relax_all")
                n.append(len(self.m.writes))
            else:
                time.sleep(t)
        with mock.patch.object(s, "time", types.SimpleNamespace(**{**vars(time), "sleep": sleep})):
            go()
        self.assertEqual((self.moves(n[0]), self.torque()), ([], [0] * 10))

    def test_a_request_that_was_waiting_cannot_undo_a_stop(self):
        for cmd, req in self.REQUESTS.items():
            if cmd != "relax":
                with self.subTest(cmd):
                    self.setUp()
                    self.assertIn("stopped just now", self.post(lambda: self.post(cmd="relax_all"), cmd=cmd, **req)["error"])
                    self.assertEqual((self.torque(), s.goal), ([0] * 10, {}))
        self.setUp()
        self.assertIn("stopped just now", self.post(lambda: self.post(cmd="policy_stop"), cmd="policy")["error"])
        self.assertFalse(s.run.get("busy"))

    def test_a_request_that_was_waiting_cannot_undo_a_fall(self):
        self.start()
        self.wait(lambda: len(self.sent) > 5)

        def fall():
            s.mock_up[:] = [1.0, 0.0, 0.0]
            self.finish(5)
        self.assertIn("stopped just now", self.post(fall, cmd="hold_all")["error"])
        self.assertEqual(self.torque(), [0] * 10)

    def test_the_newest_move_of_a_joint_wins(self):
        for first in self.MOVES:
            for then in ("hold", "goto", "set_zero", "store_offsets", "policy"):
                with self.subTest(first, then=then):
                    self.setUp()
                    go = self.worker(cmd=first, **self.REQUESTS[first])
                    (self.worker if then == "policy" else self.post)(cmd=then, **self.REQUESTS[then])
                    n = len(self.m.writes)
                    go()
                    self.assertEqual(self.moves(n), [])
        self.setUp()
        go = self.worker(cmd="test", id=4)                  # another joint's move does not end it
        self.post(cmd="hold", id=5)
        with mock.patch.object(s, "TEST_DEG", 0), mock.patch.object(s, "time", types.SimpleNamespace(**{**vars(time), "sleep": lambda t: time.sleep(min(t, .02))})):
            go()
        self.assertEqual(self.m.writes.count((4, s.ADDR_GOAL, s.MID)), 2)

    def test_a_walk_that_cannot_start_gives_the_motors_back(self):
        with mock.patch.object(s.threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
            self.assertIn("could not start", self.post(cmd="policy")["error"])
        self.assertFalse(s.run["on"] or s.run["busy"])

    BAD = (math.nan, math.inf, -math.inf, "x", "nan", None, [], True, 10 ** 400)

    def test_a_start_and_a_button_can_only_ask_for_balance(self):
        for ask in ({}, dict(vx=0, wz=0), dict(vx=-0.0, wz="0")):
            for path in ("policy", "policy_cmd"):
                with self.subTest(path, **ask):
                    self.setUp()
                    s.run["cmd"] = (.05, 0.0, .05)
                    (self.worker if path == "policy" else self.post)(cmd=path, **ask)
                    self.assertEqual(s.run["cmd"], s.STAND)

    def test_an_old_page_cannot_start_or_latch_a_walk(self):
        self.post(cmd="hold", id=4)
        for ask in (dict(vx=.08), dict(vx=-.06, wz=0), dict(wz=.6), dict(vx=0, wz=-.6), dict(vx=1e-9), dict(vx=".05"), dict(vx=9, wz=9)):
            for path in ("policy", "policy_cmd"):
                with self.subTest(path, **ask), mock.patch.object(s.threading, "Thread") as T:
                    was = dict(s.run), dict(s.owner), dict(s.goal), list(self.m.writes)
                    self.assertIn("Press Balance first", self.post(cmd=path, **ask)["error"])
                    self.assertEqual((s.run, s.owner, s.goal, self.m.writes), was)
                    T.assert_not_called()

    def test_the_time_limit_reaches_the_walk(self):
        for ask, seconds in (({}, 0), (dict(seconds=0), 0), (dict(seconds=2.5), 2.5)):
            with self.subTest(**ask), mock.patch.object(s, "policy_thread") as walk:
                self.setUp()
                self.worker(cmd="policy", name="clock_walk", **ask)()
                walk.assert_called_once_with(seconds, "clock_walk")

    def test_a_bad_number_is_refused_and_changes_nothing(self):
        self.post(cmd="hold", id=4)
        asks = [(path, k, v) for path, keys in (("policy", ("vx", "wz", "seconds")), ("policy_cmd", ("vx", "wz"))) for k in keys for v in self.BAD]
        for path, k, v in asks + [("policy", "seconds", -1), ("policy", "seconds", -.001)]:
            with self.subTest(path, key=k, value=str(v)[:9]), mock.patch.object(s.threading, "Thread") as T:
                s.run["cmd"] = (.05, 0.0, .05)
                was = dict(s.run), dict(s.owner), dict(s.goal), list(self.m.writes)
                self.assertIn(f"{k} ", self.post(cmd=path, **{k: v})["error"])
                self.assertEqual((s.run, s.owner, s.goal, self.m.writes), was)
                T.assert_not_called()

    def test_relax_all_needs_no_calibration_file(self):
        self.post(cmd="hold_all")
        with mock.patch.object(s, "load_cal", side_effect=ValueError("half-written file")):
            self.assertEqual(self.post(cmd="relax_all"), {"ok": True})
        self.assertEqual(self.torque(), [0] * 10)

    def test_no_second_walk_while_the_first_is_stopping(self):
        s.run.update(on=False, busy=True)
        self.assertIn("still stopping", self.post(cmd="policy")["error"])

    def test_posts_work_over_real_http(self):
        """Through the real request parser, which sets the handler's `command` to "POST": no method may have that name."""
        srv = ThreadingHTTPServer(("127.0.0.1", 0), s.H)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def post(**req):
            url = f"http://127.0.0.1:{srv.server_port}/cmd"
            with opener.open(urllib.request.Request(url, json.dumps(req).encode()), timeout=5) as r:
                self.assertEqual(r.status, 200)
                return json.loads(r.read())
        self.assertIn("error", post(cmd="policy_cmd", vx=.05))
        self.assertEqual(post(cmd="policy_cmd", vx=0, wz=0), {"ok": True})
        self.assertEqual(s.run["cmd"], s.STAND)
        self.assertEqual(post(cmd="hold_all"), {"ok": True})
        self.assertEqual(self.torque(), [1] * 10)
        self.assertEqual(post(cmd="relax_all"), {"ok": True})
        self.assertEqual(self.torque(), [0] * 10)
        self.assertEqual(post(cmd="no_such_thing"), {"error": "unknown no_such_thing"})


class StaleReads(unittest.TestCase):
    """The real SDK's sync read, fed by a pretend packet handler."""

    def test_old_numbers_are_never_returned(self):
        class PH:
            fail, val = None, 1000

            def syncReadTx(self, *a):
                return 0

            def readRx(self, port, i, n):
                if i == self.fail:
                    return [], -6, 0
                d = [self.val & 255, self.val >> 8] + [0] * (n - 2)
                if n == s.MONITOR_LEN:
                    d[7] = 30                           # the monitored read includes the temperature: a healthy one
                return d, 0, 0
        ph, port = PH(), mock.Mock()
        s.run.clear()
        s.load_signs()
        with mock.patch.multiple(s, MOCK=False, ph=ph, port=port, sync=None):
            self.assertEqual(set(s.positions().values()), {1000})
            self.assertIsNotNone(s.read_pos_speed())
            ph.fail, ph.val = 4, 2000
            self.assertEqual(s.positions(), {i: 2000 if i < 4 else None for i in s.IDS})
            self.assertIsNone(s.read_pos_speed())
            self.assertEqual(s.run["lost"], 4)
            ph.fail = None
            self.assertEqual(set(s.positions().values()), {2000})
            self.assertIsNotNone(s.read_pos_speed())


if __name__ == "__main__":
    unittest.main(verbosity=2)
