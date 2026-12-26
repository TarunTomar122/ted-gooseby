"""Ted V2's first walk (26 Dec 2026): the searched joint-space gait + heading hold from reports/v2walk_1219 (round 2, "knee
gait, PI hold, 100 mm sole"), as one class for the real Ted and the twin. No network and no balance reflex: it repeats a
rhythm and steers with the hip yaws to keep his heading. Forward and turning only; it cannot walk backward.
Same maths as reports/v2walk_1219/{cpg.py targets(), walk.py Teacher}; tools/test_v2_walk.py checks they agree.
One difference: while he stands (gait faded out) the heading memory restarts, so turning him by hand is not "corrected".

Load through rl_forward.load_policy. The .npz has kind = "v2_cpg_v1", gait (json), lo, hi, dt, vmax, hold (K, limit, step, I)."""
import json

import numpy as np


def targets(p, ph, v=0.0, w=0.0):
    """Ten joint targets (rad) at stride phase ph. The left foot swings around 0.25, the right around 0.75."""
    ph = float(ph) % 1.0
    step = float(np.clip(p["step0"] + p["sv"] * v, -.40, .40)); yaw = float(np.clip(p["yw"] * w, -.40, .40))
    s = 2 * np.pi * (ph + p["roll_ph"])
    roll = p["roll_a"] * np.sin(s) + p["roll_h3"] * np.sin(3 * s)
    q = np.zeros(10)
    for k, (side, cc) in enumerate(((1, .25), (-1, .75))):
        u = (ph - cc - p["fold_ph"] + .5) % 1 - .5
        g = np.cos(np.pi * u / p["fold_w"]) ** 2 if abs(u) < p["fold_w"] / 2 else 0.0
        vv = (ph - cc - .5 - p["push_ph"] + .5) % 1 - .5
        push = p["push"] * (np.cos(2 * np.pi * vv) ** 2 if abs(vv) < .25 else 0.0)
        a = p["crouch"] + p["fold"] * g - push
        st = np.sin(2 * np.pi * (ph - cc - p["step_ph"]))
        q[5 * k:5 * k + 5] = (yaw * st, roll + side * p["splay"] + side * p["swr"] * g, -a - step * st + p["lean"], 2 * a,
                              -a + step * st + p["toe"] * g)
    return q


def _expm(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / th
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


class V2Walk:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.p = json.loads(str(f["gait"]))
            self.lo, self.hi, self.dt, self.vmax = f["lo"].astype(float), f["hi"].astype(float), float(f["dt"]), float(f["vmax"])
            self.K, self.wmax, self.wstep, self.Ki = (float(x) for x in f["hold"])
        still = dict(self.p, roll_a=0.0, roll_h3=0.0, fold=0.0, push=0.0, step0=0.0, swr=0.0, toe=0.0)
        self.default = targets(still, 0.0).astype(np.float32)
        self.period = float(self.p["T"])
        self.reset()

    def reset(self, q=None):
        self.target = np.array(self.default if q is None else q, float)
        self.phase = self.alpha = self.I = self.H = self.v = self.w = 0.0
        self.R = self.yaw0 = self.turn = None
        self.goal = 0.0

    def heading(self, gyro, up):
        """Heading (rad) from the whole gyro rotation, with the tilt slowly pulled to gravity."""
        if self.R is None:
            x = np.array([1.0, 0.0, 0.0]) - up * up[0]; x /= np.linalg.norm(x)
            self.R = np.stack([x, np.cross(up, x), up], 0)
        self.R = self.R @ _expm(gyro * self.dt)
        self.R = self.R @ _expm(-0.02 * np.cross(self.R[2], up))
        u, _, vt = np.linalg.svd(self.R); self.R = u @ vt
        return float(np.arctan2(self.R[1, 0], self.R[0, 0]))

    def step(self, gyro, gravity, cmd, q=None, qd=None):
        """One 50 Hz step. gravity: unit vector, (0, 0, -1) when level. Returns the 10 joint targets (rad)."""
        gyro = np.asarray(gyro, float); up = -np.asarray(gravity, float); up = up / np.linalg.norm(up)
        v, w = max(0.0, float(cmd[0])), float(cmd[2])
        walking = v > 1e-4 or abs(w) > 1e-4
        yaw = self.heading(gyro, up)
        if self.yaw0 is None or (not walking and self.alpha == 0.0):
            self.yaw0 = self.goal = yaw; self.I = 0.0
        if walking:
            self.goal += w * self.dt; self.v, self.w = v, w
        self.H = float(np.clip((self.goal - yaw + np.pi) % (2 * np.pi) - np.pi, -.6, .6))
        tick = self.dt / self.period
        if walking:
            if self.Ki:
                self.I = float(np.clip(self.I + self.H * self.dt, -.3 / self.Ki, .3 / self.Ki))
            if self.turn is None or self.phase < tick:          # a new amount of turning is chosen once per stride
                u = float(np.clip(self.K * self.H + self.Ki * self.I, -self.wmax, self.wmax))
                self.turn = float(np.round(u / self.wstep) * self.wstep) + w
        else:
            self.turn = None
        self.alpha = float(np.clip(self.alpha + (tick if walking else -tick), 0.0, 1.0))
        if self.alpha == 0.0:
            self.phase = 0.0                                    # every walk starts at the same place in the stride
        t = self.default + self.alpha * (targets(self.p, self.phase, v, w if self.turn is None else self.turn) - self.default)
        self.phase = (self.phase + tick) % 1.0
        d = self.vmax * self.dt
        self.target = np.clip(np.clip(t, self.lo, self.hi), self.target - d, self.target + d)
        return self.target.astype(np.float32)
