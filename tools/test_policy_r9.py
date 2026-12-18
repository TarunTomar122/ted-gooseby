"""Offline tests of what round 9 added to policy.py: heading hold, short presses walked out, memory, and that nothing else changed."""
import unittest
from pathlib import Path

import numpy as np
from policy import Heading, Policy, mirror_joints, mirror_obs

R = Path(__file__).resolve().parent.parent / "policies"
UP, Z, FWD, STAND = np.array([0, 0, -1.]), np.zeros(3), np.array([.08, 0, 0]), np.zeros(3)


class Seen(Policy):
    """Remembers the command the network was really given."""
    def net(self, x):
        self.cmd = np.atleast_2d(x)[0][6:9].copy(); return super().net(x)


class T(unittest.TestCase):
    def go(self, P, cmds, gyro=Z):
        out = []
        for c in cmds: P.step(gyro, UP, c, P.default, np.zeros(10)); out.append(P.cmd)
        return np.array(out)

    def test_heading_turns_back_and_is_capped(self):
        h = Heading(1.0)                                     # gravity (0,0,-1), gyro +z = turning left
        for _ in range(50): c = h.step(np.array([0, 0, .2]), UP, FWD)
        self.assertAlmostEqual(c[2], -.2, places=2); self.assertEqual(c[0], .08)
        for _ in range(2000): c = h.step(np.array([0, 0, 2.]), UP, FWD)
        self.assertGreaterEqual(c[2], -.5)

    def test_heading_does_nothing_while_standing_and_starts_afresh(self):
        h = Heading(1.0)
        for _ in range(50): h.step(np.array([0, 0, 1.]), UP, FWD)
        self.assertTrue((h.step(np.array([0, 0, 1.]), UP, STAND) == 0).all()); self.assertEqual(h.err, 0)

    def test_short_press_is_walked_out_then_stops(self):
        c = self.go(Seen(R / "r9_steady/policy.npz"), [FWD] * 10 + [STAND] * 60)[:, 0]
        self.assertEqual(int((c > 0).sum()), 45)             # 0.9 s
        self.assertTrue((c[45:] == 0).all())

    def test_long_press_stops_at_once(self):
        c = self.go(Seen(R / "r9_steady/policy.npz"), [FWD] * 60 + [STAND] * 5)[:, 0]
        self.assertTrue((c[60:] == 0).all())

    def test_reset_forgets_everything(self):
        P = Policy(R / "r9_steady/policy.npz"); r = np.random.default_rng(0); X = [(r.normal(0, .3, 3), r.normal(0, .1, 10)) for _ in range(40)]
        def run(): P.reset(); return np.array([P.step(g, UP, FWD, P.default + q, q) for g, q in X])
        self.assertTrue((run() == run()).all())

    def test_mirror_twice_is_the_same(self):
        o = np.random.default_rng(1).normal(size=73)
        np.testing.assert_allclose(mirror_obs(mirror_obs(o)), o); np.testing.assert_allclose(mirror_joints(mirror_joints(o[:10])), o[:10])

    def test_old_styles_have_none_of_it(self):
        for n in ("walk_r4b", "r8_quiet"):
            P = Policy(R / n / "policy.npz"); self.assertEqual((P.sym, P.nh, P.tap, P.head), (False, 0, 0.0, None))


if __name__ == "__main__": unittest.main()
