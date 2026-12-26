"""D1 Duck History forward + R10 Lift for everything else (18 Dec), as one walking style.

D1 only knows forward and standing. R10 Lift knows reverse and turning in place. This style runs both every step:
  - FORWARD held: D1 drives (its command is passed through unchanged, so D1's own rules still apply);
  - BACK or a TURN held: R10 Lift drives;
  - nothing held: whoever drove last keeps driving, so each one does its own stopping.
A change of driver is cross-faded over FADE seconds. Both networks are told what was really sent each step (D1's
`sent`, R10's `target`), so the one waiting sees the true recent motion and starts from where Ted really is.
Both weight sets are copied into one policy.npz (keys d1_* and r10_*), so the style needs no other folder.
"""
import io

import numpy as np

KIND = "duck_r10_v1"
FADE = 0.3


def _sub(z, prefix):
    buf = io.BytesIO()
    np.savez(buf, **{k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)})
    buf.seek(0)
    return buf


class DuckR10:
    def __init__(self, path):
        from duck_history import DuckHistory
        from policy import Policy
        with np.load(path, allow_pickle=False) as z:
            if "kind" not in z.files or str(z["kind"]) != KIND:
                raise ValueError("not a duck_r10_v1 file")
            self.duck, self.base = DuckHistory(_sub(z, "d1_")), Policy(_sub(z, "r10_"))
        d, b = self.duck, self.base.p
        for k in ("default", "lo", "hi"):
            if not np.allclose(getattr(d, k), b[k], atol=1e-6):
                raise ValueError(f"D1 and R10 disagree on {k}")
        if abs(d.dt - float(b["dt"])) > 1e-9:
            raise ValueError("D1 and R10 run at different rates")
        self.default, self.dt, self.lo, self.hi = d.default.copy(), d.dt, d.lo, d.hi
        self.d = d.vmax * self.dt                       # D1's own slew cap: forward stays bit-identical to plain D1
        self.reset()

    def reset(self, q=None):
        self.duck.reset(q); self.base.reset(q)
        self.sent = np.array(self.default if q is None else q, np.float32)
        self.mode, self.mix = "duck", 0.0               # mix = R10's share of the output

    def step(self, gyro, gravity, cmd, q, qd):
        cmd = np.asarray(cmd, float)
        if cmd[0] > .01: self.mode = "duck"
        elif cmd[0] < -.01 or abs(cmd[2]) > .01: self.mode = "r10"
        zero = np.zeros(3)
        a = self.duck.step(gyro, gravity, cmd if self.mode == "duck" else zero, q, qd)
        b = self.base.step(gyro, gravity, cmd if self.mode == "r10" else zero, q, qd)
        goal = 1.0 if self.mode == "r10" else 0.0
        self.mix = float(np.clip(self.mix + np.clip(goal - self.mix, -self.dt / FADE, self.dt / FADE), 0, 1))
        out = (1 - self.mix) * np.asarray(a, float) + self.mix * np.asarray(b, float)
        out = np.clip(np.clip(out, self.lo, self.hi), self.sent - self.d, self.sent + self.d).astype(np.float32)
        if not np.isfinite(out).all():
            return self.sent.copy()
        self.sent = out
        self.duck.sent = out.copy(); self.base.target = out.copy()
        return out.copy()
