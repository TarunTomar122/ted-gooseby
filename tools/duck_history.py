"""D1 Duck History: the frozen history-MLP student from reports/duck_history_1218 (locked.npz), as a walking style.

numpy only. The arithmetic is reports/duck_history_1218/actor.py Student (noise None), copied so the robot needs
nothing from reports/. The checker reports/duck_history_1218/check_d1_package.py compares the two bit for bit.

Trained commands are only stand (0, 0, 0) and forward (0.10, 0, 0). Anything else is blocked: the student sees the
stand command instead and `blocked` counts it. Non-finite sensor input, or a non-finite network output, keeps the
last sent target (no history update) and is counted in `held`. Every target is finite, joint-limited and slew-limited.
"""
import json
from pathlib import Path

import numpy as np

KIND = "duck_history_v1"
LAGS = (0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 24, 28, 32)
F = 40
DIM = F * len(LAGS)
VEL = 0.05
KEYS = ("mean", "std", "w0", "b0", "w1", "b1", "w2", "b2", "ymean", "ystd")
FORWARD_VX = 0.10
CMD_TOL = 1e-3


def _swish(h):
    return h / (1 + np.exp(-np.clip(h, -60, 60)))


def infer(w, x):
    x = np.asarray(x, np.float32)
    h = (x - w["mean"]) / w["std"]
    h = _swish(h @ w["w0"] + w["b0"])
    h = _swish(h @ w["w1"] + w["b1"])
    return (h @ w["w2"] + w["b2"]) * w["ystd"] + w["ymean"]


def _vec(v, n, what):
    a = np.asarray(v, np.float64).reshape(-1)
    if a.shape != (n,):
        raise ValueError(f"{what} must have {n} numbers, got {a.shape}")
    return a


class DuckHistory:
    """Policy contract used by tools/calib_server.py: .default (10,), .dt, .reset(q), .step(gyro, gravity, cmd, q, qd)."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            if "kind" not in z.files or str(z["kind"]) != KIND:
                raise ValueError("not a duck_history_v1 file")
            self.weights = {k: z[k].astype(np.float32) for k in KEYS}
            lags = tuple(int(v) for v in z["lags"])
            default, lo, hi = (z[k].astype(np.float32) for k in ("default", "lo", "hi"))
            vmax, dt = float(z["vmax"]), float(z["dt"])
        if lags != LAGS:
            raise ValueError("lag layout mismatch")
        w = self.weights
        shapes = dict(mean=(DIM,), std=(DIM,), w0=(DIM, None), b0=(None,), w1=(None, None), b1=(None,), w2=(None, 10),
                      b2=(10,), ymean=(10,), ystd=(10,))
        for k, s in shapes.items():
            if w[k].ndim != len(s) or any(a is not None and a != b for a, b in zip(s, w[k].shape)):
                raise ValueError(f"bad shape for {k}: {w[k].shape}")
        h0, h1 = w["w0"].shape[1], w["w1"].shape[1]
        if w["b0"].shape != (h0,) or w["w1"].shape[0] != h0 or w["b1"].shape != (h1,) or w["w2"].shape[0] != h1:
            raise ValueError("hidden layer sizes do not chain")
        if not all(np.isfinite(v).all() for v in w.values()) or not (w["std"] > 0).all():
            raise ValueError("non-finite weights or non-positive input std")
        for name, a in (("default", default), ("lo", lo), ("hi", hi)):
            if a.shape != (10,) or not np.isfinite(a).all():
                raise ValueError(f"bad {name}")
        if not (lo < hi).all() or not ((default >= lo) & (default <= hi)).all():
            raise ValueError("bad joint limits")
        if abs(dt - 0.02) > 1e-6 or not (0 < vmax <= 10):
            raise ValueError(f"unexpected timing dt={dt} vmax={vmax}")
        self.default, self.lo, self.hi = default, lo, hi
        self.dt, self.vmax = round(dt, 6), round(vmax, 6)   # plain floats 0.02 and 5.2, as actor.py DT/VMAX
        self.blocked = self.held = self.steps = 0
        # opt-in (19 Dec, E3): info.json "heading": {"keep": true, "gain": 2}. keep = the heading memory keeps counting while
        # standing and is not cleared by a key release (shown to the net only while walking); gain = how strongly the net
        # sees it. Sim stop-go test: average turn 15.4 -> 7.0 deg. Without the key nothing changes (D1 and the others).
        h = {}
        try:
            h = json.loads((Path(path).parent / "info.json").read_text()).get("heading") or {}
        except (OSError, ValueError, AttributeError, TypeError):   # TypeError: D1+R10 passes an in-memory file
            pass
        self.keep = bool(h.get("keep", False))
        self.gain = float(h.get("gain", 1.0)) if np.isfinite(float(h.get("gain", 1.0))) else 1.0
        self.gain = min(max(self.gain, 0.0), 4.0)
        self.reset()

    def reset(self, q=None):
        if q is not None:
            q = _vec(q, 10, "q")
            if not np.isfinite(q).all():
                raise ValueError("reset q is not finite")
        self.sent = np.array(self.default if q is None else q, np.float32)
        self.buf = None; self.herr = 0.; self.H = 0.
        self.x = np.zeros(DIM, np.float32); self.mu = self.sent.copy()

    def command(self, cmd):
        """The trained command closest in meaning: (0.10, 0, 0) forward, else (0, 0, 0). Non-trained asks are blocked."""
        c = _vec(cmd, 3, "cmd")
        if np.isfinite(c).all():
            if np.abs(c).sum() < 1e-6:
                return np.zeros(3, np.float32), False
            if abs(c[0] - FORWARD_VX) <= CMD_TOL and abs(c[1]) < 1e-6 and abs(c[2]) < 1e-6:
                return np.array([FORWARD_VX, 0, 0], np.float32), False
        return np.zeros(3, np.float32), True

    def frame(self, gyro, gravity, cmd, q, qd):
        cmd = np.asarray(cmd, np.float32); gyro = np.asarray(gyro, np.float32); up = -np.asarray(gravity, np.float32)
        if self.keep:
            rate = float((gyro[1] * up[1] + gyro[2] * up[2]) / max(1. - up[0] ** 2, .1))
            self.H = float(np.clip(self.H + (cmd[2] - rate) * self.dt, -.6, .6))
            self.herr = self.H if np.abs(cmd).sum() >= 1e-6 else 0.
        elif np.abs(cmd).sum() < 1e-6: self.herr = 0.
        else:
            rate = float((gyro[1] * up[1] + gyro[2] * up[2]) / max(1. - up[0] ** 2, .1))
            self.herr = float(np.clip(self.herr + (cmd[2] - rate) * self.dt, -.6, .6))
        seen = float(np.clip(self.herr * self.gain, -.6, .6)) if self.keep or self.gain != 1.0 else self.herr
        return np.concatenate([gyro, gravity, cmd, np.asarray(q, np.float32) - self.default, np.asarray(qd, np.float32) * VEL,
                               self.sent - self.default, [seen]]).astype(np.float32)

    def step(self, gyro, gravity, cmd, q, qd):
        self.steps += 1
        c, blocked = self.command(cmd)
        self.blocked += blocked
        ins = [_vec(gyro, 3, "gyro"), _vec(gravity, 3, "gravity"), _vec(q, 10, "q"), _vec(qd, 10, "qd")]
        if not all(np.isfinite(a).all() for a in ins):
            self.held += 1
            return self.sent.copy()
        gyro, gravity, q, qd = ins
        f = self.frame(gyro, gravity, c, q, qd)
        buf = np.tile(f, (LAGS[-1] + 1, 1)) if self.buf is None else np.roll(self.buf, 1, 0)
        buf[0] = f
        x = buf[list(LAGS)].ravel()
        mu = infer(self.weights, x)
        if not np.isfinite(mu).all():
            self.held += 1
            return self.sent.copy()
        self.buf, self.x, self.mu = buf, x, mu
        d = self.vmax * self.dt
        out = np.clip(np.clip(mu, self.lo, self.hi), self.sent - d, self.sent + d).astype(np.float32)
        if not np.isfinite(out).all():
            self.held += 1
            return self.sent.copy()
        self.sent = out
        return out.copy()
