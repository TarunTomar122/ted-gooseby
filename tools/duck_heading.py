"""E4 Duck Heading controller (19 Dec pilot): the duck_history student with the KEEP heading memory and turns through it.
numpy only. The arithmetic is reports/heading_1219/heading_env.py HeadingStudent (noise None, no inject), copied so the
robot needs nothing from reports/; check_e4_package.py compares the two bit for bit.

Heading memory H (rad): every tick, standing included, H += (turn - gyro yaw rate) * dt, clipped +-0.6. turn = cmd wz while
walking forward, else 0. The net sees herr = H while walking and 0 while standing, and always cmd wz = 0. H is cleared only
by reset() (power-up / style select), never by a key release: a stop mid-wiggle no longer loses the heading.

Trained commands: stand (0, 0, 0) and forward (0.10, 0, wz) with |wz| <= 0.30 rad/s. Anything else (reverse, sideways,
turn without forward, other speeds) is blocked: the student sees the stand command and `blocked` counts it. Non-finite sensor
input or network output keeps the last sent target (no state update) and counts in `held`. Targets are finite, joint- and
slew-limited. Note: the memory also integrates gyro bias while standing; calibrate the gyro at boot as for every style.

NOT loaded by tools/rl_forward.load_policy (kind 'duck_heading_v1' is unknown there): installing it needs a one-line route.
"""
import numpy as np

KIND = "duck_heading_v1"
LAGS = (0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 24, 28, 32)
F = 40
DIM = F * len(LAGS)
VEL = 0.05
KEYS = ("mean", "std", "w0", "b0", "w1", "b1", "w2", "b2", "ymean", "ystd")
FORWARD_VX = 0.10
WZ_MAX = 0.30
HCLIP = 0.6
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


class DuckHeading:
    """Policy contract used by tools/calib_server.py: .default (10,), .dt, .reset(q), .step(gyro, gravity, cmd, q, qd)."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            if "kind" not in z.files or str(z["kind"]) != KIND:
                raise ValueError("not a duck_heading_v1 file")
            self.weights = {k: z[k].astype(np.float32) for k in KEYS}
            lags = tuple(int(v) for v in z["lags"])
            default, lo, hi = (z[k].astype(np.float32) for k in ("default", "lo", "hi"))
            vmax, dt = float(z["vmax"]), float(z["dt"])
        if lags != LAGS:
            raise ValueError("lag layout mismatch")
        w = self.weights
        if w["w0"].shape[0] != DIM or w["w2"].shape[1] != 10 or w["mean"].shape != (DIM,) or w["std"].shape != (DIM,):
            raise ValueError("bad weight shapes")
        if not all(np.isfinite(v).all() for v in w.values()) or not (w["std"] > 0).all():
            raise ValueError("non-finite weights or non-positive input std")
        if not (lo < hi).all() or not ((default >= lo) & (default <= hi)).all():
            raise ValueError("bad joint limits")
        if abs(dt - 0.02) > 1e-6 or not (0 < vmax <= 10):
            raise ValueError(f"unexpected timing dt={dt} vmax={vmax}")
        self.default, self.lo, self.hi = default, lo, hi
        self.dt, self.vmax = round(dt, 6), round(vmax, 6)
        self.blocked = self.held = self.steps = 0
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
        c = _vec(cmd, 3, "cmd")
        if np.isfinite(c).all():
            if abs(c[0]) < 1e-6 and abs(c[1]) < 1e-6:
                return np.zeros(3, np.float32), bool(abs(c[2]) >= 1e-6)    # turn without forward: blocked (not trained)
            if abs(c[0] - FORWARD_VX) <= CMD_TOL and abs(c[1]) < 1e-6 and abs(c[2]) <= WZ_MAX + 1e-9:
                return np.array([FORWARD_VX, 0, c[2]], np.float32), False
        return np.zeros(3, np.float32), True

    def frame(self, gyro, gravity, cmd, q, qd):
        cmd = np.asarray(cmd, np.float32); g = np.asarray(gyro, np.float32); up = -np.asarray(gravity, np.float32)
        walking = abs(float(cmd[0])) + abs(float(cmd[1])) > 1e-6
        rate = float((g[1] * up[1] + g[2] * up[2]) / max(1. - up[0] ** 2, .1))
        turn = float(cmd[2]) if walking else 0.
        H = float(np.clip(self.H + (turn - rate) * self.dt + 0., -HCLIP, HCLIP))
        herr = H if walking else 0.
        c = np.array([cmd[0], cmd[1], 0.], np.float32) if walking else np.zeros(3, np.float32)
        f = np.concatenate([g, gravity, c, np.asarray(q, np.float32) - self.default, np.asarray(qd, np.float32) * VEL,
                            self.sent - self.default, [herr]]).astype(np.float32)
        return f, H, herr

    def step(self, gyro, gravity, cmd, q, qd):
        self.steps += 1
        c, blocked = self.command(cmd)
        self.blocked += blocked
        ins = [_vec(gyro, 3, "gyro"), _vec(gravity, 3, "gravity"), _vec(q, 10, "q"), _vec(qd, 10, "qd")]
        if not all(np.isfinite(a).all() for a in ins):
            self.held += 1
            return self.sent.copy()
        gyro, gravity, q, qd = ins
        f, H, herr = self.frame(gyro, gravity, c, q, qd)
        buf = np.tile(f, (LAGS[-1] + 1, 1)) if self.buf is None else np.roll(self.buf, 1, 0)
        buf[0] = f
        x = buf[list(LAGS)].ravel()
        mu = infer(self.weights, x)
        if not np.isfinite(mu).all():
            self.held += 1
            return self.sent.copy()
        d = self.vmax * self.dt
        out = np.clip(np.clip(mu, self.lo, self.hi), self.sent - d, self.sent + d).astype(np.float32)
        if not np.isfinite(out).all():
            self.held += 1
            return self.sent.copy()
        self.buf, self.x, self.mu, self.H, self.herr = buf, x, mu, H, herr
        self.sent = out
        return out.copy()
