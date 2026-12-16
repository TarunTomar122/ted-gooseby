"""Ted's walking policy in plain numpy. The same class drives the twin (tools/policy_sim.py) and the real Ted.

Inputs, all in the torso frame (x forward, y left, z up) and the simulation's joint order and signs:
gyro (rad/s), gravity (unit vector, (0, 0, -1) when level), command (forward m/s, 0, turn rad/s), joint angles and speeds."""
import numpy as np


# Mirror image of Ted (left <-> right). Joints: swap the legs; yaw and roll also change sign.
_SWAP = np.r_[5:10, 0:5]
_SIGN = np.array([-1, -1, 1, 1, 1] * 2, np.float32)


def mirror_joints(x):
    return x[..., _SWAP] * _SIGN


def mirror_obs(o):
    """The 73 inputs as a mirrored Ted would have them (half a stride later, so the other foot swings)."""
    m = o.copy()
    m[0:3] = o[0:3] * [-1, 1, -1]                     # gyro is a rotation: roll and yaw flip
    m[3:6] = o[3:6] * [1, -1, 1]
    m[6:9] = o[6:9] * [1, -1, -1]
    for a in range(9, 69, 10):                        # angles, speeds, 3 past actions, targets
        m[a:a + 10] = mirror_joints(o[a:a + 10])
    m[69:71] = -o[69:71]
    return m


class Heading:
    """Keeps Ted pointing the way he should: adds the gyro up into a heading and asks the policy to turn back by
    gain x error. A turn command moves the wanted heading. Standing (no command) it does nothing and starts afresh."""

    def __init__(self, gain, limit=0.5, dt=0.02):
        self.gain, self.limit, self.dt = gain, limit, dt
        self.err = 0.0

    def step(self, gyro, gravity, cmd):
        cmd = np.array(cmd, float)
        if np.abs(cmd).sum() < 1e-6:
            self.err = 0.0
            return cmd
        rate = -float(np.dot(gyro, gravity))          # turning speed about the true vertical
        self.err = float(np.clip(self.err + (cmd[2] - rate) * self.dt, -0.6, 0.6))
        cmd[2] = np.clip(cmd[2] + self.gain * self.err, -max(self.limit, abs(cmd[2])), max(self.limit, abs(cmd[2])))
        return cmd


class Policy:
    """Optional extras in the .npz: 'sym' (average of the net and its mirror image: cannot favour one side),
    'tap' (s: a shorter key press is walked out to this long, one step takes 0.45 s),
    'hist' (how many older readings are added to the input) with 'hist_every' (steps between them), 'heading' (gain)."""

    def __init__(self, path):
        p = np.load(path)
        self.p = {k: p[k] for k in p.files}
        self.sym, self.nh, self.he = bool(self.p.get("sym", 0)), int(self.p.get("hist", 0)), int(self.p.get("hist_every", 4))
        self.tap = float(self.p.get("tap", 0))
        self.head = Heading(float(self.p["heading"])) if float(self.p.get("heading", 0)) else None
        self.default, self.dt = self.p["default"], float(self.p["dt"])
        self.reset()

    def reset(self, q=None):
        self.acts = np.zeros((3, 10), np.float32)
        self.target = np.array(self.default if q is None else q, np.float32)
        self.phase = 0.0
        self.pressed, self.last_cmd = 0.0, np.zeros(3)
        self.past = None                           # readings of the last nh * he steps, newest first
        if self.head:
            self.head.err = 0.0
        self.w = np.zeros(5)                       # clockwork: how much of each walk is blended in right now

    def clockwork(self, cmd):
        """A fixed, repeating step: no network and no balance. The walk asked for fades in over about a second."""
        p = self.p
        vx, wz = float(cmd[0]), float(cmd[2])
        k = 0 if vx > .005 else 1 if vx < -.005 else 2 if wz > .05 else 3 if wz < -.05 else None
        want = np.zeros(5)
        if k is not None:
            want[k] = 1.0
        self.w += np.clip(want - self.w, -self.dt / 1.2, self.dt / 1.2)
        if self.w.max() < 1e-6:
            self.phase = 0.0
        n = p["clock"].shape[1]
        u = self.phase * n
        i, a = int(u) % n, u - int(u)
        pose = (1 - a) * p["clock"][:, i] + a * p["clock"][:, (i + 1) % n]
        t = self.default + (self.w[:4, None] * (pose - self.default)).sum(0)
        self.phase = (self.phase + self.dt / float(p["period"])) % 1.0
        self.target = np.clip(t, p["lo"], p["hi"]).astype(np.float32)
        return self.target

    def net(self, x):
        p = self.p
        x = np.clip((x - p["mean"]) / p["std"], -1e6, 1e6)
        for k in range(3):
            x = x @ p[f"w{k}"] + p[f"b{k}"]
            x = x / (1 + np.exp(-np.clip(x, -60, 60)))        # swish
        return np.tanh((x @ p["w3"] + p["b3"])[:10])

    def step(self, gyro, gravity, cmd, q, qd):
        """One 50 Hz step. Returns the 10 joint targets (rad)."""
        p = self.p
        if "clock" in p:
            return self.clockwork(cmd)
        if self.tap:
            cmd = np.array(cmd, float)
            if np.abs(cmd).sum() > 1e-6:
                self.last_cmd, self.pressed = cmd, self.pressed + self.dt
            elif 0 < self.pressed < self.tap:
                cmd, self.pressed = self.last_cmd, self.pressed + self.dt
            else:
                self.pressed = 0.0
        if self.head:
            cmd = self.head.step(gyro, gravity, cmd)
        ph = 2 * np.pi * self.phase
        obs = np.concatenate([gyro, gravity, cmd, np.asarray(q) - self.default, np.asarray(qd) * p["vel_scale"],
                              self.acts.ravel(), self.target - self.default,
                              [np.sin(ph), np.cos(ph), np.sin(2 * ph), np.cos(2 * ph)]]).astype(np.float32)
        if self.nh:                                    # gyro, gravity, joint angles, targets: 26 numbers per older reading
            now = np.r_[obs[:6], obs[9:19], obs[59:69]]
            if self.past is None:
                self.past = np.tile(now, (self.nh * self.he + 1, 1))
            self.past = np.vstack([now[None], self.past[:-1]])
            obs = np.r_[obs, self.past[self.he::self.he].ravel()].astype(np.float32)
        a = self.net(obs)
        if self.sym:
            m = mirror_obs(obs)
            for k in range(73, len(obs), 26):
                m[k:k + 6] = obs[k:k + 6] * [-1, 1, -1, 1, -1, 1]
                m[k + 6:k + 16], m[k + 16:k + 26] = mirror_joints(obs[k + 6:k + 16]), mirror_joints(obs[k + 16:k + 26])
            a = (a + mirror_joints(self.net(m))) / 2
        self.acts = np.vstack([a[None], self.acts[:2]])
        self.phase = (self.phase + self.dt / float(p["period"])) % 1.0
        t = np.clip(self.default + a * p["scale"], p["lo"], p["hi"])
        d = float(p["vmax"]) * self.dt
        self.target = np.clip(t, self.target - d, self.target + d)
        return self.target
