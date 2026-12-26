"""Ted V2's learned walk (kind "v2_rl_v1"): a small network trained in train/ted2 (MJX, PPO) that walks forward, back, left, right and stands.
numpy only; one step takes about a millisecond. The network's answer is averaged with its mirror image, so he cannot prefer a side.
He remembers the last 4 sensor frames, keeps a stepping clock and steers back to his own heading (from the gyro).
Load through rl_forward.load_policy. cmd = (forward m/s, unused, turn rad/s, + = his own left)."""
import json

import numpy as np

NF, FRAMES, NC = 36, 4, 8
SWAP = np.r_[5:10, 0:5]; SIGN = np.array([-1, -1, 1, 1, 1] * 2, float)
_IDX = np.concatenate([k * NF + np.r_[0:6, 6 + SWAP, 16 + SWAP, 26 + SWAP] for k in range(FRAMES)] + [FRAMES * NF + np.arange(NC)])
_SG = np.concatenate([np.r_[-1, 1, -1, 1, -1, 1, SIGN, SIGN, SIGN]] * FRAMES + [np.array([1, -1, -1, 1, -1, -1, 1, 1.])])


def _expm(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12: return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / th
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def feed(ph, v, w, p):
    """Joint offsets (rad) of the stepping rhythm at stride phase ph: left foot up around .25, right around .75."""
    xp = np; step = xp.clip(p["sv"] * v, -.25, .25); yaw = xp.clip(p["yw"] * w, -.33, .33); s = 2 * np.pi * (ph + p["roll_ph"]); roll = p["roll_a"] * xp.sin(s) + p["roll_h3"] * xp.sin(3 * s); q = []
    for side, cc in ((1, .25), (-1, .75)):
        u = (ph - cc - p["fold_ph"] + .5) % 1 - .5; g = xp.where(xp.abs(u) < p["fold_w"] / 2, xp.cos(np.pi * u / p["fold_w"]) ** 2, 0.)
        vv = (ph - cc - .5 - p["push_ph"] + .5) % 1 - .5; push = p["push"] * xp.where(xp.abs(vv) < .25, xp.cos(2 * np.pi * vv) ** 2, 0.); a = p["fold"] * g - push; st = xp.sin(2 * np.pi * (ph - cc - p["step_ph"]))
        q += [yaw * st, roll + side * p["swr"] * g, -a - step * st, 2 * a, -a + step * st + p["toe"] * g]
    return xp.stack(q)


class V2RL:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        self.W = [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(int(z["layers"]))]
        self.mean, self.std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
        self.default, self.scale, self.lo, self.hi = z["default"].astype(np.float32), z["scale"].astype(float), z["lo"].astype(float), z["hi"].astype(float)
        self.dt, self.slew, self.T = float(z["dt"]), float(z["slew"]), float(z["T"]); self.period = self.T; self.gait = json.loads(str(z["gait"]))
        if self.W[0][0].shape[0] != FRAMES * NF + NC or not all(np.isfinite(a).all() for w in self.W for a in w): raise ValueError("bad network")
        self.march = tuple(float(x) for x in z["march"]) if "march" in z else None      # emote: (wait, tap, rest) seconds of quick steps on the spot, by itself
        self.script = np.array(z["script"], float).reshape(-1, 3) if "script" in z else None      # trick: rows (seconds, forward m/s, turn rad/s), played once by itself, then he stands
        # after the script: emotes one after the other (whole dance_v1 files kept inside this one, then0, then1, ...), once he stands still
        import io
        self.then = []
        while f"then{len(self.then)}" in z:
            from dance import Dance
            self.then.append(Dance(io.BytesIO(z[f"then{len(self.then)}"].tobytes())))
        self.reset()

    def reset(self, q=None):
        self.target = np.array(self.default if q is None else q, float); self.a1 = np.zeros(10); self.hist = None
        self.t = 0.0; self.part = -1; self.amp = 0.0; self.cmd = (0.0, 0.0); self.phase, self.on, self.err, self.goal, self.R = 0.0, False, 0.0, None, None

    def heading(self, gyro, up):
        if self.R is None:
            x = np.array([1.0, 0, 0]) - up * up[0]; x /= np.linalg.norm(x); self.R = np.stack([x, np.cross(up, x), up], 0)
        self.R = self.R @ _expm(gyro * self.dt); self.R = self.R @ _expm(-0.02 * np.cross(self.R[2], up))
        u, _, vt = np.linalg.svd(self.R); self.R = u @ vt
        return float(np.arctan2(self.R[1, 0], self.R[0, 0]))

    def net(self, o):
        x = np.stack([o, o[_IDX] * _SG]).astype(np.float32); x = (x - self.mean) / self.std
        for i, (w, b) in enumerate(self.W):
            x = x @ w + b
            if i < len(self.W) - 1: x = x / (1 + np.exp(-np.clip(x, -40, 40)))        # swish
        return np.tanh(.5 * (x[0, :10] + x[1, :10][SWAP] * SIGN)).astype(float)

    def step(self, gyro, gravity, cmd, q, qd):
        if self.march is not None:
            wait, tap, rest = self.march; self.t += self.dt; k = self.t - wait; cmd = (.0005 if k >= 0 and k % (tap + rest) < tap else 0.0, 0.0, 0.0)
        if self.then and self.t > self.script[:, 0].sum() and not self.on and self.amp <= 0:
            if self.part < 0 or (self.part < len(self.then) - 1 and self.then[self.part].k >= len(self.then[self.part].table) + 15):
                self.part += 1; self.then[self.part].reset(self.target)
            self.target = np.asarray(self.then[self.part].step(gyro, gravity, (0, 0, 0), q, qd), float); return self.target.astype(np.float32)
        if self.script is not None:
            self.t += self.dt; row = np.searchsorted(np.cumsum(self.script[:, 0]), self.t); cmd = (self.script[row, 1], 0.0, self.script[row, 2]) if row < len(self.script) else (0.0, 0.0, 0.0)
        gyro, gravity, q, qd = (np.asarray(v, float) for v in (gyro, gravity, q, qd)); gravity = gravity / np.linalg.norm(gravity)
        # what the network sees: sensors, clock and the command of the last tick (as in training)
        v, w = self.cmd; want = abs(v) + abs(w) > 1e-4; yaw = self.heading(gyro, -gravity); goal = yaw if self.goal is None else self.goal
        e = (goal + w * self.dt - yaw + np.pi) % (2 * np.pi) - np.pi; self.err = float(np.clip(e, -.45, .45)) if want else 0.0; self.goal = yaw + self.err
        f = np.r_[gyro * .25, gravity, q - self.default, qd * .05, self.a1]
        self.hist = [f] * FRAMES if self.hist is None else [f] + self.hist[:-1]
        on, p = float(self.on), 2 * np.pi * self.phase
        a = self.net(np.r_[np.concatenate(self.hist), v * 10, w, np.clip(self.err, -.5, .5) * 2, on, on * np.sin(p), on * np.cos(p), (self.T - .55) * 10, self.amp])
        if not np.isfinite(a).all(): return self.target.astype(np.float32)
        # the new command moves the clock; when it ends he finishes the step, then stands
        v, w = self.cmd = (float(cmd[0]), float(cmd[2])); want = abs(v) + abs(w) > 1e-4
        p1 = self.phase + self.dt / self.T; stop = self.on and not want and np.floor(p1 * 2) > np.floor(self.phase * 2)
        if want or (self.on and not stop): self.on, self.phase = True, p1 % 1.0
        elif stop: self.on, self.phase = False, (np.floor(p1 * 2) / 2) % 1.0
        self.amp = float(np.clip(self.amp + (1 if self.on else -1) * self.dt / .4, 0, 1)); self.a1 = a
        t = np.clip(self.default + self.amp * feed(self.phase, v, w, self.gait) + self.scale * a, self.lo, self.hi)
        self.target = np.clip(t, self.target - self.slew, self.target + self.slew)
        return self.target.astype(np.float32)
