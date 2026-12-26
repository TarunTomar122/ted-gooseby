"""Excited Tippy-Taps emote (kind 'taps_v1', 19 Dec): quick alternating little foot taps on the spot. numpy only.

Hold any arrow key (or the page's hold button) and Ted taps; let go and he eases back to his standing crouch.

Three layers, all in this file:
1. Reference: a mirror-symmetric joint-space cycle of period T. Both hip rolls rock the body over one foot, then the
   other (Ted has no ankle roll, so a foot can only lift once the weight is off it). A cos^2 pulse bends the unloaded
   leg's knee and takes the same angle back out of its hip and ankle pitch, so the sole lifts nearly flat. A smaller
   pulse can stretch the stance leg and splay the swing hip. Left taps are centred at phase 0.25, right at 0.75.
2. Balance reflexes (like feed_gains in policy.py): tilt and tilt rate beyond what the cycle itself plans go to both hip
   rolls and to the legs' length (sideways), and to hip and ankle pitch (fore-aft). The heading kept since the start
   goes to the hip yaws in the stance half of each tap, so he does not wander round.
3. Optional residual: a small network may add at most `res_bound` rad per joint on top (trained with PPO in the twin,
   reports/taps_1219). Without it (no res_w0 in the file) only layers 1 and 2 run.

Contract used by tools/calib_server.py: .default (10,), .dt, .p['period'], .phase, .reset(q=None),
.step(gyro, gravity, cmd, q, qd) -> (10,) targets. Non-finite sensor input keeps the last target."""
import numpy as np

KIND = "taps_v1"
# names of the reference numbers, in the order of the 'ref' array of the .npz
NAMES = ("T", "rock", "rock_ph", "lift", "lift_w", "lift_hip", "toe", "stance", "splay", "crouch", "lean",
         "leg1", "leg_ph", "pump", "pump_ph", "lock", "lock_ph", "width", "k_flat", "k_swing",
         "plan_roll", "plan_ph", "k_roll", "k_rollrate", "k_leg", "k_legrate", "k_pitch", "k_pitchrate", "k_ank", "k_ankrate",
         "k_yaw", "fade_in", "fade_out")
_SWAP = np.r_[5:10, 0:5]
_SIGN = np.array([-1, -1, 1, 1, 1] * 2, np.float32)


def mirror_joints(x):
    return x[..., _SWAP] * _SIGN


def bump(x, w):
    """cos^2 pulse of full width w (cycle fraction) centred at 0; x is a phase difference, wrapped."""
    x = (x + .5) % 1. - .5
    return np.where(np.abs(x) < w / 2, np.cos(np.pi * x / w) ** 2, 0.)


def cycle(r, ph):
    """The reference offsets from the crouch (10,) at phase ph, full amplitude, no reflexes."""
    pl, pr = bump(ph - .25, r["lift_w"]), bump(ph - .75, r["lift_w"])
    o = np.zeros(10)
    roll = r["rock"] * np.sin(2 * np.pi * (ph - r["rock_ph"]))
    o[[1, 6]] += roll
    for b, p, s in ((0, pl, pr), (5, pr, pl)):              # leg b swings with pulse p and stands with pulse s
        c = r["lift_hip"]
        o[b + 3] += r["lift"] * p - r["stance"] * s
        o[b + 2] += -r["lift"] * c * p + .5 * r["stance"] * s
        o[b + 4] += -r["lift"] * (1 - c) * p + .5 * r["stance"] * s + r["toe"] * p
    o[1] += r["splay"] * pl; o[6] -= r["splay"] * pr          # roll flips sign in the mirror
    leg = r["leg1"] * np.sin(2 * np.pi * (ph - r["leg_ph"]))   # smooth push/pull: left leg shorter (+), right longer
    o += np.array([0, 0, -leg, 2 * leg, -leg, 0, 0, leg, -2 * leg, leg])
    pump = r["pump"] * np.sin(4 * np.pi * (ph - r["pump_ph"]))  # both legs bob twice a cycle
    o += np.array([0, 0, -pump, 2 * pump, -pump] * 2)
    return o


class Taps:
    def __init__(self, path=None, params=None):
        if path is not None:
            with np.load(path, allow_pickle=False) as z:
                if "kind" not in z.files or str(z["kind"]) != KIND:
                    raise ValueError("not a taps_v1 file")
                d = {k: z[k] for k in z.files}
        else:
            d = dict(params)
        f32 = lambda k: np.asarray(d[k], np.float32)
        self.default, self.lo, self.hi = f32("default"), f32("lo"), f32("hi")
        ref = np.asarray(d["ref"], float)
        if ref.shape != (len(NAMES),) or not np.isfinite(ref).all():
            raise ValueError("bad reference numbers")
        self.r = dict(zip(NAMES, map(float, ref)))
        self.dt, self.vmax = float(d["dt"]), float(d["vmax"])
        self.res = {k[4:]: np.asarray(d[k], np.float32) for k in d if k.startswith("res_") and k not in ("res_bound",)}
        self.bound = np.asarray(d.get("res_bound", np.zeros(10)), np.float32).reshape(-1)
        if self.res:
            n = int(self.res["w0"].shape[0])
            if self.res["w0"].shape[0] != len(self.mean_std(n)[0]) or self.res["w2"].shape[1] != 10:
                raise ValueError("bad residual shapes")
        if self.default.shape != (10,) or not (self.lo < self.hi).all() or abs(self.dt - .02) > 1e-6 or not (0 < self.vmax <= 10):
            raise ValueError("bad joint limits or timing")
        if not (.2 <= self.r["T"] <= 2.) or not (0 < self.r["lift_w"] <= .6) or float(self.bound.max(initial=0)) > .2:
            raise ValueError("bad cycle")
        self.p = {"period": self.r["T"]}
        self.reset()

    def mean_std(self, n=None):
        return self.res.get("mean", np.zeros(n or 0)), self.res.get("std", np.ones(n or 0))

    def reset(self, q=None):
        q0 = self.default if q is None else np.asarray(q, np.float32).reshape(10)
        if not np.isfinite(q0).all():
            raise ValueError("reset q is not finite")
        self.sent = np.clip(q0, self.lo, self.hi).astype(np.float32)
        self.q0 = self.sent.copy()
        self.k = 0
        self.phase = 0.0
        self.e = 0.0                     # how far the tapping is faded in (0..1)
        self.ub = None                   # this Ted's usual up vector while standing
        self.head = 0.0                  # heading turned since the taps began (rad, from the gyro)
        self.last = np.zeros(10, np.float32)
        self.ref_now = np.zeros(10, np.float32)
        self.held = 0
        self.rate = 1.0

    def obs(self, g, up, q, qd):
        ph = 2 * np.pi * self.phase
        return np.concatenate([g * .25, up, [np.sin(ph), np.cos(ph), np.sin(2 * ph), np.cos(2 * ph), self.e, self.head],
                               (np.asarray(q) - self.default) * 2, np.asarray(qd) * .05, self.last / np.maximum(self.bound, 1e-6),
                               self.ref_now * 2]).astype(np.float32)

    def residual(self, x):
        m, s = self.mean_std(len(x)); z = (x - m) / s
        z = np.tanh(z @ self.res["w0"] + self.res["b0"])
        z = np.tanh(z @ self.res["w1"] + self.res["b1"])
        return np.tanh(z @ self.res["w2"] + self.res["b2"])

    def plan(self, g, up, on):
        """Reference + reflexes for this tick (offsets from the crouch) and the phase bookkeeping."""
        r = self.r
        if self.ub is None:
            self.ub = up.copy()
        elif self.e < 1e-6:
            self.ub = .97 * self.ub + .03 * up            # learn his usual lean while standing still
        self.e = float(np.clip(self.e + (self.dt / r["fade_in"] if on else -self.dt / r["fade_out"]), 0, 1))
        if self.e == 0:
            self.phase, self.head = 0.0, 0.0
        e = self.e * self.e * (3 - 2 * self.e)
        o = e * cycle(r, self.phase)
        o[[2, 7]] += e * r["lean"]
        o[1] += e * r["width"]; o[6] -= e * r["width"]
        o[[3, 8]] += 2 * e * r["crouch"]; o[[2, 7]] -= e * r["crouch"]; o[[4, 9]] -= e * r["crouch"]
        eu = up - self.ub
        eu1 = eu[1] - e * r["plan_roll"] * np.sin(2 * np.pi * (self.phase - r["plan_ph"]))
        hip = r["k_roll"] * eu1 + r["k_rollrate"] * g[0]
        leg = r["k_leg"] * eu1 + r["k_legrate"] * g[0]
        ph_ = r["k_pitch"] * eu[0] + r["k_pitchrate"] * g[1]
        pa = r["k_ank"] * eu[0] + r["k_ankrate"] * g[1]
        fb = np.array([0, hip, ph_ - leg, 2 * leg, pa - leg, 0, hip, ph_ + leg, -2 * leg, pa + leg])
        # per leg: the standing leg's hip roll follows the side tilt so its sole stays flat while the body tips over it,
        # and the tapping leg's hip roll may level its own sole (k_swing)
        wl, wr = bump(self.phase - .75, .5) * e, bump(self.phase - .25, .5) * e            # left stands while the right taps
        fb[1] += (r["k_flat"] * wl + r["k_swing"] * wr) * eu[1]
        fb[6] += (r["k_flat"] * wr + r["k_swing"] * wl) * eu[1]
        fb = np.clip(fb, -.25, .25)
        if self.e > 0:                                    # heading: turn back during each foot's stance half
            self.head = float(np.clip(self.head + float(np.dot(g, up)) * self.dt, -.5, .5))
            y = np.clip(-r["k_yaw"] * self.head, -.12, .12) * e
            sl, sr = bump(self.phase - .75, .5), bump(self.phase - .25, .5)     # left stands while the right taps
            o[0] += y * sl; o[5] += y * sr
        self.ref_now = o.astype(np.float32)
        # phase lock (Morimoto 2006): the clock is pulled towards the phase of the body's own measured side-to-side rock,
        # so each foot is lifted when the weight has really come off it. The clock may run 30 % slow or fast at most.
        w0 = 2 * np.pi / r["T"]
        th = np.arctan2(eu[1], g[0] / w0)          # up[1] grows at the roll rate g[0]
        amp = np.hypot(eu[1], g[0] / w0)
        pull = r["lock"] * np.sin(th - 2 * np.pi * (self.phase - r["lock_ph"])) * min(amp / .02, 1.) * (self.e > .5)
        self.rate = float(np.clip(1. + pull, .7, 1.3))
        return o + fb

    def step(self, gyro, gravity, cmd, q, qd):
        g, gr = np.asarray(gyro, float).reshape(3), np.asarray(gravity, float).reshape(3)
        c = np.asarray(cmd, float).reshape(-1)
        if not (np.isfinite(g).all() and np.isfinite(gr).all() and np.isfinite(c).all()):
            self.held += 1
            return self.sent.copy()
        up = -gr
        on = bool(np.abs(c).sum() > 1e-6)
        o = self.plan(g, up, on)
        if self.res and self.e > 0:
            x = self.obs(g, up, q, qd)
            a = self.residual(x) * self.bound
            o = o + self.e * a
            self.last = a.astype(np.float32)
        else:
            self.last = np.zeros(10, np.float32)
        w = min(self.k * self.dt / .3, 1.)                # ease out of wherever reset() found him
        tgt = (1 - w) * self.q0 + w * (self.default + o)
        d = self.vmax * self.dt
        out = np.clip(np.clip(tgt, self.lo, self.hi), self.sent - d, self.sent + d).astype(np.float32)
        if not np.isfinite(out).all():
            self.held += 1
            return self.sent.copy()
        self.sent = out
        self.k += 1
        if self.e > 0:
            self.phase = (self.phase + self.rate * self.dt / self.r["T"]) % 1.0
        return out.copy()


def save(path, ref, default, lo, hi, res=None, bound=None, vmax=5.2, extra=None):
    d = dict(kind=np.array(KIND), ref=np.asarray([ref[n] for n in NAMES], np.float32) if isinstance(ref, dict) else np.asarray(ref, np.float32),
             default=np.asarray(default, np.float32), lo=np.asarray(lo, np.float32), hi=np.asarray(hi, np.float32),
             dt=np.float32(.02), vmax=np.float32(vmax))
    if res:
        d.update({"res_" + k: np.asarray(v, np.float32) for k, v in res.items()})
        d["res_bound"] = np.asarray(bound, np.float32)
    if extra:
        d.update(extra)
    with open(path, "wb") as f:
        np.savez(f, **d)
