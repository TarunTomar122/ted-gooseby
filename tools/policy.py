"""Ted's walking policy in plain numpy. The same class drives the twin (tools/policy_sim.py) and the real Ted.

Inputs, all in the torso frame (x forward, y left, z up) and the simulation's joint order and signs:
gyro (rad/s), gravity (unit vector, (0, 0, -1) when level), command (forward m/s, 0, turn rad/s), joint angles and speeds."""
import numpy as np


class Policy:
    def __init__(self, path):
        p = np.load(path)
        self.p = {k: p[k] for k in p.files}
        self.default, self.dt = self.p["default"], float(self.p["dt"])
        self.reset()

    def reset(self, q=None):
        self.acts = np.zeros((3, 10), np.float32)
        self.target = np.array(self.default if q is None else q, np.float32)
        self.phase = 0.0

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
        ph = 2 * np.pi * self.phase
        obs = np.concatenate([gyro, gravity, cmd, np.asarray(q) - self.default, np.asarray(qd) * p["vel_scale"],
                              self.acts.ravel(), self.target - self.default,
                              [np.sin(ph), np.cos(ph), np.sin(2 * ph), np.cos(2 * ph)]]).astype(np.float32)
        a = self.net(obs)
        self.acts = np.vstack([a[None], self.acts[:2]])
        self.phase = (self.phase + self.dt / float(p["period"])) % 1.0
        t = np.clip(self.default + a * p["scale"], p["lo"], p["hi"])
        d = float(p["vmax"]) * self.dt
        self.target = np.clip(t, self.target - d, self.target + d)
        return self.target
