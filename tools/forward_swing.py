"""R10 Lift + a frozen forward-only correction (R117, 18 Dec), as an opt-in walking style.
Same arithmetic as reports/r10_swing_1218/residual.py (Swing + ForwardSwing), with the base walk named by the style's
policy.npz ('swing_base', e.g. "r10_lift") instead of a fixed repo path. R10 Lift owns every nominal target and its own
target history; the correction is added to the outgoing stream on forward only, cleared on reverse, and slew-capped."""
from pathlib import Path
import numpy as np
import policy


class ForwardSwing(policy.Policy):
    def __init__(self, path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as f:
            base = str(f["swing_base"])
            W = f["W"].copy()
            pulse = f["pulse"].copy() if "pulse" in f.files else None
            stride = float(f["stride"]); bounds = f["bounds"].copy()
        if not base.replace("_", "").isalnum():
            raise ValueError("bad base style name")
        super().__init__(path.parent.parent / base / "policy.npz")
        self.period = float(self.p['period'])
        self.d = float(self.p['vmax']) * self.dt
        self.W = W; self.pulse = pulse
        assert self.W.shape == (3, 10) and np.isfinite(self.W).all()
        if self.pulse is not None:
            assert self.pulse.shape == (256, 10) and np.isfinite(self.pulse).all()
        self.stride, self.bounds = stride, bounds
        if not (.4 <= self.stride <= .66):
            raise ValueError('Unexpected forward stride')
        if (self.bounds.shape != (10,) or not np.isfinite(self.bounds).all()
                or np.any(self.bounds <= 0) or np.any(self.bounds > np.radians([4., 9., 20., 30., 16.] * 2))):
            raise ValueError('Invalid correction bounds')

    def reset(self, q=None):
        super().reset(q); self.mix = 0.; self.sent = self.target.copy()

    def step(self, gyro, gravity, cmd, q, qd):
        ph = 2 * np.pi * self.phase
        nominal = super().step(gyro, gravity, cmd, q, qd)
        if cmd[0] < 0: self.mix = 0.
        elif cmd[0] > .01: self.mix = min(1., self.mix + self.dt / .48)
        else: self.mix = max(0., self.mix - self.dt / .14)
        if self.mix:
            a = self.W[0] + self.W[1] * np.cos(ph) + self.W[2] * np.sin(ph)
            if self.pulse is not None:
                point = ph * (256 / (2 * np.pi)); k = int(point); t = point - k
                a = a + (1 - t) * self.pulse[k % 256] + t * self.pulse[(k + 1) % 256]
            offset = self.bounds * np.tanh(a / self.bounds)
            desired = np.clip(nominal + self.mix * offset, self.p['lo'], self.p['hi'])
            self.sent = np.clip(desired, self.sent - self.d, self.sent + self.d)
        elif np.all(np.abs(nominal - self.sent) <= self.d + 1.e-6):
            self.sent = nominal.copy()
        else: self.sent = np.clip(nominal, self.sent - self.d, self.sent + self.d)
        if cmd[0] > .01:
            self.phase = (self.phase + self.dt * (1 / self.stride - 1 / self.period)) % 1.
        return self.sent
