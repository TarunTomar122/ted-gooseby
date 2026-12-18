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
    'feed' (the example motion goes straight to the motors, the net only corrects it; same as _feed in train/.../biped/joystick.py),
    'steps' (forward is a searched motion of big real steps with balance reflexes; the net does everything else, also the standing after it),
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
        self.fu = None                             # how he leans when nothing is wrong
        self.fw, self.fc = 0.0, np.zeros(3)        # fed motion: how far faded in, and for which command
        self.sr = 0.0; self.si = 0.0; self.tu = 0.0; self.st = np.zeros(2); self.sw, self.sp, self.sh, self.su, self.sc = 0.0, 0.0, 0.0, None, 0.0      # big steps: faded in, place in the stride, heading error, usual lean, turn asked for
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

    def fed(self, cmd, gyro=None, gravity=None):
        """The example's motor targets for this command, as an action."""
        p = self.p; on = np.linalg.norm(cmd) > .01; goal = np.asarray(cmd, float) if on else self.fc; s = np.array([.008, 1., .04])
        self.fc = goal if self.fw <= 0 else self.fc + np.clip(goal - self.fc, -s, s)
        self.fw = float(np.clip(self.fw + (1. if on else -1.) * self.dt / .4, 0, 1)); out = 0.
        if "feed_gains" in p and (self.fu is None or self.fw < .9999): self.fu = -float(gravity[0]) if self.fu is None else .95 * self.fu - .05 * float(gravity[0])
        if self.fw == 0: return np.zeros(10, np.float32)
        T = p["feed_targets"]; K = np.zeros(10); n = T.shape[2]; u = (self.phase % 1) * n; i = int(u) % n; a = u - int(u); br = []
        for grid, x in ((p["feed_vx"], self.fc[0]), (p["feed_wz"], self.fc[2])):
            x = np.clip(x, grid[0], grid[-1]); k = int(np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)); br.append((k, (x - grid[k]) / (grid[k + 1] - grid[k])))
        (ix, wx), (it, wt) = br
        for x, y, w in ((ix, it, (1 - wx) * (1 - wt)), (ix + 1, it, wx * (1 - wt)), (ix, it + 1, (1 - wx) * wt), (ix + 1, it + 1, wx * wt)):
            out = out + w * ((1 - a) * T[x, y, i] + a * T[x, y, (i + 1) % n])
            if "feed_gains" in p: K = K + w * p["feed_gains"][x, y]
        if "feed_gains" in p:                          # balance reflexes searched together with the motion
            up = -np.asarray(gravity, float); hip, leg = K[0] * up[1] + K[1] * gyro[0], K[2] * up[1] + K[3] * gyro[0]
            ph, pa = K[6] * (up[0] - self.fu) + K[7] * gyro[1], K[8] * (up[0] - self.fu) + K[9] * gyro[1]
            out = out + np.array([0, hip, ph - leg, 2 * leg, pa - leg, 0, hip, ph + leg, -2 * leg, pa + leg])
        return self.fw * (out - self.default) / p["scale"]

    def big_steps(self, on, wz, gyro, gravity):
        """The searched forward walk (sim/step_search.py, class Walk). Returns its 10 joint targets and how far it is faded in."""
        p = self.p; tab, K, T = p["steps"], p["steps_gains"], float(p["steps_period"]); up, n = -np.asarray(gravity, float), len(tab)
        if self.sw < .999: self.su = up[0] if self.su is None else .95 * self.su + .05 * up[0]
        if "steps_rescue" in p:                        # tipping forward or back beyond c[0] (looking c[1] s ahead): the network, which is steadier, takes over for c[2] s, then the steps come back
            c = p["steps_rescue"]; tip = -(up[0] - (self.su or 0.0)) + c[1] * gyro[1]
            if self.sw > .5 and abs(tip) > c[0]: self.sr = float(c[2])
            self.sr = max(self.sr - self.dt, 0.0)
            if self.sr > 0: on = False
        self.sw = float(np.clip(self.sw + (self.dt / .8 if on else -self.dt / (float(p["steps_rescue"][3]) if self.sr > 0 else float(p.get("steps_fade", .8)))), 0, 1))
        if self.sw == 0: self.sp = self.si = self.sh = self.sc = self.tu = 0.0; return self.default, 0.0
        self.sc = float(wz) if on else 0.0
        a = self.sp * n; i = int(a) % n; a -= int(a); t = (1 - a) * tab[i] + a * tab[(i + 1) % n]
        rate = float(np.dot(gyro, up))
        if "steps_head" in p: rate = float((gyro[1] * up[1] + gyro[2] * up[2]) / max(1 - up[0] ** 2, .1))      # how fast his nose turns. Without this his rocking (roll and nod together) adds up to a false turn of about 1.5 deg/s
        self.sh = float(np.clip(self.sh + (self.sc - rate) * self.dt, -.6, .6)) if on and self.sw > .5 else .9 * self.sh          # key released: stop steering at once
        kh, most = p.get("steps_head", (0., .25))      # he always turns the same way on a real floor: the heading error is added up, so a steady pull is cancelled and not only resisted
        if on and self.sw > .5: self.si = float(np.clip(self.si + self.sh * self.dt, -.6, .6))
        y = float(np.clip(K[4] * self.sh + K[5] * (self.sc - rate) + kh * self.si, -most, most)) * np.cos(2 * np.pi * (self.sp + K[10]))
        if "steps_turn" in p:                          # a turn key gets its own hip-yaw swing (size per rad/s, moment in the stride), eased in and out over half a second; going straight is untouched
            self.tu += float(np.clip(self.sc - self.tu, -self.dt, self.dt)); y += float(np.clip(p["steps_turn"][0] * self.tu, -.21, .21)) * np.cos(2 * np.pi * (self.sp - p["steps_turn"][1]))
        hip, leg = K[0] * up[1] + K[1] * gyro[0], K[2] * up[1] + K[3] * gyro[0]
        ph, pa = K[6] * (up[0] - self.su) + K[7] * gyro[1], K[8] * (up[0] - self.su) + K[9] * gyro[1]
        kr, kp, ka = p.get("steps_trim", (0., 0., 0.))        # slow self-trim: the average sideways and forward lean of the last strides is cancelled
        if self.sw == 1 and on: self.st = np.clip(self.st + np.array([up[1], up[0] - self.su]) * self.dt, -.15, .15)
        if not on and self.sw < .02: self.st = np.zeros(2)
        hip, ph, pa = hip + kr * self.st[0], ph + kp * self.st[1], pa + ka * self.st[1]
        o = np.array([y, hip, ph - leg, 2 * leg, pa - leg, -y, hip, ph + leg, -2 * leg, pa + leg])
        if "steps_catch" in p:                         # catching step: the foot in the air (knee bent most) lands further out, the way he is tipping
            c, k = p["steps_catch"], tab[:, [3, 8]]; g = np.clip((t[[3, 8]] - np.median(k, 0)) / (k.max(0) - np.median(k, 0)), 0, 1)
            fp, fr = c[0] * (up[0] - self.su) + c[1] * gyro[1], c[2] * up[1] + c[3] * gyro[0]; fp, fr = np.clip(fp, -.35, .35), np.clip(fr, -.25, .25); o[[2, 7]] += g * fp; o[[4, 9]] -= g * fp; o[[1, 6]] += g * fr
        self.sp = (self.sp + self.dt / T) % 1
        return t + o, self.sw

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
        walk = None
        if "steps" in p:
            on = cmd[0] > .01; walk = self.big_steps(on, cmd[2], gyro, gravity); cmd = np.zeros(3) if on else cmd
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
        if "feed" in p:
            a = float(p["feed"]) * a + self.fed(cmd, gyro, gravity)
        self.acts = np.vstack([a[None], self.acts[:2]]).astype(np.float32)
        self.phase = (self.phase + self.dt / float(p["period"])) % 1.0
        t = self.default + a * p["scale"]
        if walk: t = (1 - walk[1]) * t + walk[1] * walk[0]
        t = np.clip(t, p["lo"], p["hi"])
        d = float(p["vmax"]) * self.dt
        self.target = np.clip(t, self.target - d, self.target + d)
        return self.target
