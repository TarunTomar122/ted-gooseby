"""Hand-animated dances (kind 'dance_v1', 19 Dec): a keyframed joint loop with gentle balance reflexes. numpy only.

The motion is a table of joint offsets from the standing crouch, one row per 20 ms tick, made by
reports/dance_1219/make_dance.py (inverse kinematics on the twin so both soles stay flat and in place). It plays while the
policy runs, whatever the command: the arrow keys do nothing. After the last row it jumps back to row `loop_from`.

Start: the targets fade from where Ted stands (reset(q)) to the table over `fade` s with an eased curve. The first rows of
the table are still, so the fade ends in the crouch and the dance starts from rest.

Balance: the table also holds the torso tilt the dance itself makes (`plan_up`, the up vector seen by the IMU in the twin).
While the dance fades in, the usual lean of this Ted is learnt (`bias`). After that, any tilt beyond plan and lean goes to
  both ankle pitches:  ka_p * forward-tilt error + kd_p * pitch rate
  both hip rolls:      ka_r * side-tilt error    + kd_r * roll rate
  leg lengths:         kl_r * side-tilt error    + kld_r * roll rate, as policy.py's 'leg' term: one knee bends by 2x, its
                       hip and ankle pitch by -1x (sole stays flat), the other leg the opposite way
like the feed_gains reflexes in policy.py, each clipped to `fb_max` rad and faded in with the dance.
Tilt error and rates are smoothed (`reflex`[0]: share of the new reading per tick) and each axis only acts once its tilt
error passes a deadband (`reflex`[1] rad), reaching full strength at twice that: while he dances normally the reflexes stay
quiet (in the twin any steady trembling makes the soles creep), after a bump they push back. Their output changes by at
most `reflex`[2] rad/s, so the targets stay within what the servos can accelerate to.

Optional (files without these keys behave exactly as before):
  level = (rate 1/s, most rad, smoothing, delay ticks): foot levelling. The ankle servo deflection (target sent `delay`
          ticks ago minus the reading) shows the load; when one sole stands on its toe and the other on its heel the two
          ankles are loaded in opposite directions. The smoothed left-right difference is integrated into opposite ankle
          offsets (left +x/2, right -x/2), faded in with the dance, so both soles come down flat.
  margin = rad: targets never come closer than this to a joint limit.
  level_w = (n,) in [0, 1]: per row, a weight on the levelling rate (0 holds the offset, e.g. while a toe taps).

Contract used by tools/calib_server.py: .default (10,), .dt, .reset(q=None), .step(gyro, gravity, cmd, q, qd) -> (10,).
Non-finite input keeps the last target (counted in `held`). Targets are clipped to the joint limits and slew-limited."""
import numpy as np

KIND = "dance_v1"
ANKLES, ROLLS = [4, 9], [1, 6]
LEG = np.array([0, 0, -1, 2, -1, 0, 0, 1, -2, 1], np.float64)
LEVEL = np.array([0, 0, 0, 0, .5, 0, 0, 0, 0, -.5], np.float64)


class Dance:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            if "kind" not in z.files or str(z["kind"]) != KIND:
                raise ValueError("not a dance_v1 file")
            f32 = lambda k: z[k].astype(np.float32)
            self.default, self.lo, self.hi = f32("default"), f32("lo"), f32("hi")
            self.table, self.plan_up = f32("table"), f32("plan_up")
            self.gains = f32("gains")                       # ka_p, kd_p, ka_r, kd_r, kl_r, kld_r
            self.dt, self.vmax = float(z["dt"]), float(z["vmax"])
            self.fade, self.fb_max = float(z["fade"]), float(z["fb_max"])
            self.loop_from = int(z["loop_from"])
            self.lp, self.db, self.fb_rate = (float(v) for v in z["reflex"])
            # optional foot levelling: rate (1/s), most offset (rad), smoothing (share per tick), delay (ticks)
            self.level = tuple(float(v) for v in z["level"]) if "level" in z.files else None
            self.margin = float(z["margin"]) if "margin" in z.files else 0.     # targets stay this far (rad) inside the limits
            self.level_w = z["level_w"].astype(np.float64) if "level_w" in z.files else None   # per row: levelling rate weight
        n = len(self.table)
        if self.default.shape != (10,) or self.table.shape != (n, 10) or self.plan_up.shape != (n, 3) or self.gains.shape != (6,):
            raise ValueError("bad shapes")
        if not all(np.isfinite(v).all() for v in (self.default, self.lo, self.hi, self.table, self.plan_up, self.gains)):
            raise ValueError("non-finite numbers")
        if not (self.lo < self.hi).all() or not ((self.default >= self.lo) & (self.default <= self.hi)).all():
            raise ValueError("bad joint limits")
        if not (((self.default + self.table) >= self.lo) & ((self.default + self.table) <= self.hi)).all():
            raise ValueError("the dance leaves the joint limits")
        if abs(self.dt - .02) > 1e-6 or not (0 < self.vmax <= 10) or not (0 <= self.loop_from < n) or not (0 < self.fade <= 5) \
                or not (0 <= self.fb_max <= .2) or not (0 < self.lp <= 1) or not (0 <= self.db <= .2) \
                or not (0 < self.fb_rate <= 2):
            raise ValueError("bad timing or limits")
        if self.level is not None and not (len(self.level) == 4 and 0 <= self.level[0] <= 20 and 0 <= self.level[1] <= .2
                                           and 0 < self.level[2] <= 1 and 1 <= self.level[3] <= 5):
            raise ValueError("bad levelling settings")
        if self.level_w is not None and (self.level_w.shape != (n,) or not np.isfinite(self.level_w).all()
                                         or (self.level_w < 0).any() or (self.level_w > 1).any()):
            raise ValueError("bad levelling weights")
        if not (0 <= self.margin <= .1) or not (((self.default + self.table) >= self.lo + self.margin - 1e-6)
                                                & ((self.default + self.table) <= self.hi - self.margin + 1e-6)).all():
            raise ValueError("the dance comes closer to the joint limits than its margin")
        self.p = {"period": n * self.dt}                    # twin runners read p['period'] and set .phase; neither is used here
        self.phase = 0.
        self.held = self.steps = 0
        self.reset()

    def reset(self, q=None):
        q0 = self.default if q is None else np.asarray(q, np.float32).reshape(10)
        if not np.isfinite(q0).all():
            raise ValueError("reset q is not finite")
        self.q0 = np.clip(q0, self.lo, self.hi).astype(np.float32)
        self.sent = self.q0.copy()
        self.k = 0                                          # ticks since start
        self.i = 0                                          # row of the table
        self.bias = None                                    # this Ted's usual up vector minus the plan (learnt while fading in)
        self.fb = np.zeros(10, np.float32)
        self.ef = np.zeros(3); self.gf = np.zeros(3)       # smoothed tilt error and body rates
        self.hist = [self.sent.copy()] * 6                  # last targets sent, for the servo deflection
        self.dev = 0.; self.lev = 0.                        # smoothed left-right ankle deflection difference, levelling offset

    def step(self, gyro, gravity, cmd, q, qd):
        self.steps += 1
        g, gr = np.asarray(gyro, np.float64).reshape(3), np.asarray(gravity, np.float64).reshape(3)
        if not (np.isfinite(g).all() and np.isfinite(gr).all()):
            self.held += 1
            return self.sent.copy()
        up = -gr
        t = self.k * self.dt
        w = min(t / self.fade, 1.)
        w = w * w * (3 - 2 * w)                             # eased fade-in
        err = up - self.plan_up[self.i]
        if self.bias is None:
            self.bias = err
        elif t < self.fade:
            self.bias = .95 * self.bias + .05 * err
        self.ef += self.lp * (err - self.bias - self.ef)
        self.gf += self.lp * (g - self.gf)
        e, gf = self.ef, self.gf
        on = np.clip(np.abs(e) / self.db - 1, 0, 1) if self.db > 0 else np.ones(3)    # 0 inside the deadband, 1 beyond twice it
        kap, kdp, kar, kdr, klr, kldr = self.gains
        fb = np.zeros(10)
        fb[ANKLES] = on[0] * np.clip(kap * e[0] + kdp * gf[1], -self.fb_max, self.fb_max)
        fb[ROLLS] = on[1] * np.clip(kar * e[1] + kdr * gf[0], -self.fb_max, self.fb_max)
        fb += on[1] * LEG * np.clip(klr * e[1] + kldr * gf[0], -self.fb_max / 2, self.fb_max / 2)
        r = self.fb_rate * self.dt
        self.fb = np.clip(w * fb, self.fb - r, self.fb + r).astype(np.float32)
        if self.level is not None:                          # foot levelling (see the docstring)
            kl, ml, ll, dl = self.level
            qq = np.asarray(q, np.float64).reshape(10)
            if np.isfinite(qq).all():
                n_ = int(dl); a_ = dl - n_
                old = (1 - a_) * self.hist[-1 - n_] + a_ * self.hist[-2 - n_]
                e_ = old[ANKLES] - qq[ANKLES]
                self.dev += ll * ((e_[0] - e_[1]) - self.dev)
                lw = 1. if self.level_w is None else float(self.level_w[self.i])
                self.lev = float(np.clip(self.lev - w * lw * kl * self.dev * self.dt, -ml, ml))
        pose = self.default + self.table[self.i]
        tgt = (1 - w) * self.q0 + w * pose + self.fb
        if self.level is not None:
            tgt = tgt + LEVEL * self.lev
        d = self.vmax * self.dt
        out = np.clip(np.clip(tgt, self.lo + self.margin, self.hi - self.margin), self.sent - d, self.sent + d).astype(np.float32)
        if not np.isfinite(out).all():
            self.held += 1
            return self.sent.copy()
        self.sent = out
        self.hist = self.hist[1:] + [out.copy()]
        self.k += 1
        self.i += 1
        if self.i >= len(self.table):
            self.i = self.loop_from
        return out.copy()
