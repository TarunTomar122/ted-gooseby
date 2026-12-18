"""Ted's experimental get-up: the scripted face-down / side motion plus the bounded residual policy, in plain numpy.
Trained and examined in simulation only (reports/getup_1218/residual). Same joint order, signs and units as the server's
read_pos_speed / send_targets: sim radians, l_hip_yaw..l_ankle, r_hip_yaw..r_ankle; IMU in the torso frame
(x forward, y left, z up).

    G = GetUp("getup/getup_ted.npz")             # + getup/getup_back.npz next to it for the back route
    ok, route, why = classify(up, gyro)           # "front", "left", "right" or "back"
    G.start(route, q_now)
    target = G.step(up, gyro, q, qd)              # 50 Hz, radians; G.done says the base motion is over

Back route (18 Dec evening, reports/getup_1218/back): a second policy rocks him from his back into a V-sit and tips him
onto a side or face-down; when he lies still there (0.2 s), the module switches by itself to that trained route. The
server needs no change: it calls start("back") and step() as for the other routes.

The policy was trained with servo load as an input. Ted's load register has an unknown sign and scale, so it is fed the
training average instead (neutral); the sim exam with neutral load is in deploy/README.md.
"""
import numpy as np

DT = 0.02
# How far each joint reading is from its true angle (deg), reading = true + this: twin.html READS_OFF (17 Dec estimate,
# hip rolls 0 since the 18 Dec 08:10 re-zero). The get-up undoes it: the policy sees true angles and the servos get
# targets that put the true angle where the policy wants it. In the sim exam this matters on side starts (right side
# 12/30 -> 29/30 at 75 % torque) and is harmless if the estimate is wrong (opposite error: 29-30/30). See deploy/README.md.
READS_OFF_DEG = {"l_hip_yaw": 0.34, "l_hip_roll": 0, "l_hip_pitch": -2.6, "l_knee": 3.17, "l_ankle": -1.36,
                 "r_hip_yaw": -2.2, "r_hip_roll": 0, "r_hip_pitch": 0.2, "r_knee": -2.02, "r_ankle": -1.25}
JOINTS = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
UPRIGHT_COS = np.cos(np.radians(15))
# the back route exists only when its weights sit next to this file (no file: the old untested side-roll guess)
BACK_READY = __import__("pathlib").Path(__file__).with_name("getup_back.npz").exists()


def _targets(q0, keys_q, keys_t):
    """Keyframes -> per-tick targets, linear from the previous key (getup_env.targets)."""
    out, prev = [], np.asarray(q0, float)
    for q, dur in zip(keys_q, keys_t):
        q = np.asarray(q, float)
        n = max(1, int(round(float(dur) / DT)))
        for i in range(1, n + 1):
            out.append(prev + (q - prev) * i / n)
        prev = q
    return np.array(out).reshape(-1, 10)


def classify(up, gyro=None, still=0.35):
    """(ok, route, message) from the IMU's up vector in the torso frame. Starts only face-down or on a side."""
    if up is None or len(up) != 3 or not np.all(np.isfinite(up)):
        return False, None, "The balance sensor is not answering."
    ux, uy, uz = (float(v) for v in up)
    if gyro is not None and np.all(np.isfinite(gyro)) and float(np.linalg.norm(gyro)) > still:
        return False, None, "Ted is still moving. Let him lie still, then try again."
    if uz > 0.82:
        return False, None, "Ted is not lying down. Use Balance to stand."
    if ux < -0.75:
        return True, "front", "face-down"
    if uy < -0.75:
        return True, "left", "on his left side"
    if uy > 0.75:
        return True, "right", "on his right side"
    # 18 Dec 16:20, Tarun: no blocks, try from any lying pose. These routes were NOT trained or tested from these poses.
    side = "left" if uy <= 0 else "right"
    if ux > 0.6:
        if BACK_READY:
            return True, "back", "on his back (rock to a side, then get up)"
        return True, side, f"on his back (untested: trying the {side}-side roll)"
    if uz > 0.4:
        return True, "front", "sitting or kneeling (untested: trying the face-down get-up)"
    if uz < -0.6:
        return True, "front", "upside down (untested: trying the face-down get-up)"
    if ux < 0 and abs(ux) >= abs(uy):
        return True, "front", "tilted, mostly face-down (untested)"
    return True, side, f"tilted, mostly on his {side} side (untested)"


def handover(up, gyro, uz_max=.4, gyro_max=1.0):
    """Back route: the trained route that takes over from this lying orientation, or None (back_env.handover; the
    thresholds come with the weights in getup_back.npz)."""
    ux, uy, uz = (float(v) for v in up)
    if uz > uz_max or float(np.linalg.norm(gyro)) > gyro_max:
        return None
    if ux < -.6:
        return "front"
    if abs(uy) > .8 and ux < .35:
        return "left" if uy < 0 else "right"
    return None


def _mlp(p, x):
    h = np.tanh(x @ p["p0w"] + p["p0b"]); h = np.tanh(h @ p["p1w"] + p["p1b"])
    return np.clip(h @ p["p2w"] + p["p2b"], -1, 1)


class GetUp:
    def __init__(self, path, reads_off=True):
        self.cal = np.radians([READS_OFF_DEG[j] for j in JOINTS]) if reads_off else np.zeros(10)
        with np.load(path, allow_pickle=False) as f:
            self.p = {k: f[k] for k in f.files}
        p = self.p
        for k in ("p0w", "p0b", "p1w", "p1b", "p2w", "p2b", "mu", "var"):
            if not np.all(np.isfinite(p[k])):
                raise ValueError(f"get-up weights: {k} is not finite")
        if p["p0w"].shape != (73, 256) or p["p2w"].shape != (256, 11):
            raise ValueError("get-up weights have the wrong shape")
        self.lo, self.hi = p["lo"].astype(float), p["hi"].astype(float)
        self.res, self.rate_on, self.swing = float(p["res"]), bool(p["rate"]), float(p["rate_swing"])
        self.load_neutral = p["mu"][46:56].astype(float)        # training average of the servo-load inputs
        self.plan = None
        self.back = None
        bp = __import__("pathlib").Path(path).with_name("getup_back.npz")
        if bp.exists():
            with np.load(bp, allow_pickle=False) as f:
                self.back = {k: f[k] for k in f.files}
            for k in ("p0w", "p0b", "p1w", "p1b", "p2w", "p2b", "mu", "var", "v_q", "v_t"):
                if not np.all(np.isfinite(self.back[k])):
                    raise ValueError(f"back get-up weights: {k} is not finite")
            if self.back["p0w"].shape != (73, 256) or self.back["p2w"].shape != (256, 11):
                raise ValueError("back get-up weights have the wrong shape")
        self.mode = None

    def start(self, route, q0):
        p = self.p
        if route == "back":
            if self.back is None:
                raise ValueError("no back get-up installed (getup_back.npz)")
            b = self.back
            self.plan = _targets(np.asarray(q0, float) - self.cal, b["v_q"], b["v_t"])
            self.route, self.mode = "back", "back"
            self.onehot = np.zeros(4)
            self.phase, self.prev_a, self.t, self.quiet, self.handed = 0.0, np.zeros(11), 0, 0, None
            self.duration = float(b["duration"])            # back phase + the slowest trained route (server time limit)
            return self.plan
        self.mode = "route"
        if route == "front":
            kq, kt = [p["getup_q"]], [p["getup_t"]]
        elif route in ("left", "right"):
            s = "L" if route == "left" else "R"
            kq = [p[f"roll{s}_q"], p["relax"][None], p["relax"][None], p["getup_q"]]
            kt = [p[f"roll{s}_t"], [.6], [1.0], p["getup_t"]]
        else:
            raise ValueError(f"no get-up from {route}")
        kq = np.concatenate(kq + [p["crouch"][None]]); kt = np.concatenate([np.asarray(t, float) for t in kt] + [[.6]])
        self.plan = _targets(np.asarray(q0, float) - self.cal, kq, kt)
        self.route = route
        self.onehot = np.array([route == "front", route == "left", route == "right", False], float)
        self.phase, self.prev_a, self.t = 0.0, np.zeros(11), 0
        self.duration = len(self.plan) * DT
        return self.plan

    @property
    def done(self):
        return self.plan is not None and self.phase >= len(self.plan) - 1

    def base(self, ph=None):
        ph = self.phase if ph is None else ph
        i = min(int(ph), len(self.plan) - 1); j = min(i + 1, len(self.plan) - 1); f = ph - int(ph)
        return self.plan[i] * (1 - f) + self.plan[j] * f

    def obs(self, up, gyro, q, qd, load=None):
        neutral = load is None
        load = self.load_neutral if neutral else np.asarray(load, float)
        b = self.base()
        prog = min(self.phase / max(len(self.plan) - 1, 1), 1.0)
        q = np.asarray(q, float)
        o = np.concatenate([np.asarray(up, float), np.asarray(gyro, float) * .2, q, np.asarray(qd, float) * .1, b, b - q,
                            load, self.onehot, [prog, 0.0], self.prev_a])
        return o, neutral

    def act(self, o, neutral_load, p=None):
        p = self.p if p is None else p
        x = (o - p["mu"]) / np.sqrt(p["var"] + 1e-8)
        if neutral_load:
            x[46:56] = 0.0
        x = np.clip(x, -5, 5)
        h = np.tanh(x @ p["p0w"] + p["p0b"]); h = np.tanh(h @ p["p1w"] + p["p1b"])
        return np.clip(h @ p["p2w"] + p["p2b"], -1, 1)

    def step(self, up, gyro, q, qd, load=None):
        """One 50 Hz step: the targets to send now (rad). Raises ValueError on non-finite input or output."""
        for v in (up, gyro, q, qd):
            if not np.all(np.isfinite(v)):
                raise ValueError("non-finite sensor reading")
        if self.mode == "back":
            r = handover(up, gyro, float(self.back["uz_max"]), float(self.back["gyro_max"]))
            self.quiet = self.quiet + 1 if r is not None else 0
            if self.quiet >= int(self.back["still_ticks"]):  # lying still on a side / face-down: the trained route
                t_back = self.t
                self.handed = (r, t_back)
                self.start(r, q)
                self.t = t_back
            else:
                return self._step_back(up, gyro, q, qd)
        o, neutral = self.obs(up, gyro, np.asarray(q, float) - self.cal, qd, load)
        a = self.act(o, neutral)
        goal = np.clip(self.base() + self.res * a[:10], self.lo, self.hi) + self.cal     # true angle -> what the servo reads
        rate = 1 + self.swing * a[10] if self.rate_on else 1.0
        self.phase = min(self.phase + rate, len(self.plan) - 1)
        self.prev_a = a; self.t += 1
        if not np.all(np.isfinite(goal)):
            raise ValueError("non-finite target")
        self.last_a = a
        return goal


    def _step_back(self, up, gyro, q, qd):
        b = self.back
        o, _ = self.obs(up, gyro, np.asarray(q, float) - self.cal, qd, None)
        a = self.act(o, True, b)
        goal = np.clip(self.base() + float(b["res"]) * a[:10], self.lo, self.hi) + self.cal
        self.phase = min(self.phase + 1 + float(b["rate_swing"]) * a[10], len(self.plan) - 1)
        self.prev_a = a; self.t += 1; self.last_a = a
        if not np.all(np.isfinite(goal)):
            raise ValueError("non-finite target")
        return goal


def upright(up):
    return up is not None and float(up[2]) > UPRIGHT_COS
