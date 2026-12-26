"""Ted V2 gets up from any lying pose (26 Dec 2026). One learned network (train/ted2/getup_env.py, simulation only), numpy only.
Same interface as getup_ted.py, so calib_server's get-up loop, its safety limits and its logs stay the same:
    ok, route, why = classify(up, gyro);  G = GetUp(npz);  G.start(route, q);  G.step(up, gyro, q, qd) -> targets;  G.phase, G.duration"""
import numpy as np

NF, FRAMES, DT = 36, 4, .02


def classify(up, gyro=None, still=0.6):
    if up is None or len(up) != 3 or not np.all(np.isfinite(up)):
        return False, None, "The balance sensor is not answering."
    ux, uy, uz = (float(v) for v in up)
    if gyro is not None and np.all(np.isfinite(gyro)) and float(np.linalg.norm(gyro)) > still:
        return False, None, "Ted is still moving. Let him lie still, then try again."
    if uz > 0.82:
        return False, None, "Ted is not lying down. Use Balance to stand."
    a = max(((-ux, "front", "face-down"), (ux, "back", "on his back"), (-uy, "left", "on his left side"), (uy, "right", "on his right side"), (-uz, "head", "upside down")))
    return True, a[1], a[2]


class GetUp:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        if str(z["kind"]) not in ("v2_getup_v1", "v2_getup_v2"): raise ValueError("not a V2 get-up")
        self.ways = str(z["kind"]) == "v2_getup_v2"            # v2: follows a found way up per lying side, the network corrects (train/ted2/getup_track.py)
        self.W = [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(int(z["layers"]))]
        self.mean, self.std, self.default = z["mean"].astype(np.float32), z["std"].astype(np.float32), z["default"].astype(float)
        self.scale, self.lo, self.hi, self.slew, self.duration = z["scale"].astype(float), z["lo"].astype(float), z["hi"].astype(float), float(z["slew"]), float(z["duration"])
        if self.ways: self.rt, self.ru, self.rn, self.first, self.lead, self.look = z["rt"].astype(float), z["ru"].astype(float), z["rn"].astype(int), z["first"].astype(float), int(z["lead"]), int(z["look"]); self.T = self.rt.shape[1]
        if self.W[0][0].shape[0] != NF * FRAMES + 30 * self.ways or not all(np.isfinite(a).all() for w in self.W for a in w): raise ValueError("bad get-up network")
        self.phase = 0.0

    def start(self, route, q0):
        self.target = np.asarray(q0, float).copy(); self.a1 = np.zeros(10); self.hist = None; self.phase = 0.0; self.route = route
        if self.ways: self.q0 = self.target.copy(); self.t = -self.lead; self.tries, self.lost, self.quiet = 1, 0, 0; self.s = {"front": 0, "back": 1, "left": 2, "right": 3}.get(route, 0)

    @property
    def may_finish(self):          # upright only counts at the end: he also sits upright halfway
        return not self.ways or self.t > self.rn[self.s] + 110

    TRIES = 3
    max_time = property(lambda s: s.duration * (s.TRIES if s.ways else 1) + 3)

    def again(self, up, gyro):     # off the way for 0.8 s: keep the legs where they are, wait until he lies still, then start over from the side he is on now
        u = up / np.linalg.norm(up); off = self.t > 0 and ((u - self.ru[self.s, min(self.t, self.T - 1)]) ** 2).sum() > .8; self.lost = self.lost + 1 if off or self.lost >= 40 else 0
        if self.lost < 40 or self.tries >= self.TRIES: return False
        self.quiet = self.quiet + 1 if np.linalg.norm(gyro) < .5 else 0
        if self.quiet >= 15 or self.lost > 150: self.tries += 1; self.lost = self.quiet = 0; self.t = -self.lead; self.q0 = self.target.copy(); self.s = int(np.argmax([-u[0], u[0], -u[1], u[1]])); self.phase = 0.0; self.hist = None; self.a1 = np.zeros(10); return False
        return True

    def base(self, t):             # the found way: legs to the standing pose, look which side he lies on, first pose, way up, stand
        if t >= 0: return self.rt[self.s, min(t, self.T - 1)]
        if t < -self.look: return self.q0 + min(max((t + self.lead) / 45, 0), 1) * (self.default - self.q0)
        return self.default + min(max((t + self.look) / 35, 0), 1) * (self.first[self.s] - self.default)

    done = property(lambda s: s.phase >= 1)

    def step(self, up, gyro, q, qd, load=None):
        for v in (up, gyro, q, qd):
            if not np.all(np.isfinite(v)): raise ValueError("non-finite sensor reading")
        up = np.asarray(up, float)
        if self.ways and self.again(up, np.asarray(gyro, float)): return self.target.copy()
        f = np.r_[np.asarray(gyro, float) * .25, -up / np.linalg.norm(up), np.asarray(q, float) - self.default, np.asarray(qd, float) * .05, self.a1]
        self.hist = [f] * FRAMES if self.hist is None else [f] + self.hist[:-1]
        x = np.concatenate(self.hist)
        if self.ways:
            t = self.t; x = np.r_[x, self.base(t + 1) - self.default, self.base(t + 6) - self.default, self.ru[self.s, min(max(t + 1, 0), self.T - 1)], np.eye(4)[self.s], t / 200, float(t < 0), float(t > self.rn[self.s])]
            if t == -self.look: self.s = int(np.argmax([-up[0], up[0], -up[1], up[1]]))
        x = ((x - self.mean) / self.std).astype(np.float32)
        for i, (w, b) in enumerate(self.W):
            x = x @ w + b
            if i < len(self.W) - 1: x = x / (1 + np.exp(-np.clip(x, -40, 40)))
        a = np.tanh(x[:10]).astype(float)
        if not np.isfinite(a).all(): raise ValueError("non-finite target")
        self.a1 = a; self.target = np.clip(np.clip((self.base(self.t) + min(max((self.t + 15) / 15, 0), 1) * self.scale * a if self.ways else self.default + self.scale * a), self.lo, self.hi), self.target - self.slew, self.target + self.slew); self.phase = min(self.phase + DT / self.duration, 1.0)
        if self.ways: self.t += 1
        return self.target.copy()
