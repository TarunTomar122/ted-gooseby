"""Ted V2 gets up by following a found way up (explore.py/pick.py) while a small network corrects the targets. One way per lying side.
Clock t: -90..-40 legs move to the standing pose while he lies, -40 look which side he lies on, -40..0 to that way's first pose, 0..n the way up, then small catching steps and standing still."""
from pathlib import Path
import jax, jax.numpy as jp, mujoco, numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
import env as W, getup_env as G

SIDES = ("front", "back", "left", "right"); DEFAULT, LO, HI, DT = W.DEFAULT, W.LO, W.HI, .02; RES = np.array([.2, .25, .4, .4, .4] * 2); LEAD, LOOK = 90, 40


def default_config():
    c = G.default_config(); c.episode_length = 520
    with c.unlocked():
        c.p_lying = .35; c.w = config_dict.create(up=1.5, z=1.0, q=.8, stand=3.0, still=.5, rate=-.01, acc=-.003, torque=-.01, sat=-.3, limit=-.2, near=-5., res=-.02); c.dr.light = 0.; c.stop = 1.0
    return c


class Track(G.GetUp):
    def __init__(self, config=None, config_overrides=None):
        super().__init__(config or default_config(), config_overrides)
        z = [np.load(Path(__file__).with_name(f"ref_{s}.npz")) for s in SIDES]; self.T = T = max(len(a["q"]) for a in z); pad = lambda x: np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)])
        self.rq, self.rv, self.rt = (jp.array(np.stack([pad(a[k]) for a in z]), jp.float32) for k in ("q", "v", "tr")); self.rn = jp.array([int(a["n"]) for a in z]); self.rlen = jp.array([len(a["q"]) for a in z]); self.first = jp.array(np.stack([a["start_tr"] for a in z]), jp.float32)
        R = np.zeros((4, T, 3))
        for i in range(4):
            for t in range(T): m = np.zeros(9); mujoco.mju_quat2Mat(m, np.asarray(self.rq[i, t, 3:7], float)); R[i, t] = m.reshape(3, 3)[2]
        self.ru = jp.array(R, jp.float32)

    def base(self, i, dt=0):            # the followed target dt ticks ahead
        t = i["t"] + dt; s = i["s"]; a = jp.clip((t + LEAD) / 45., 0, 1); b = jp.clip((t + LOOK) / 35., 0, 1); lead = jp.where(t < -LOOK, i["q0"] + a * (DEFAULT - i["q0"]), DEFAULT + b * (self.first[s] - DEFAULT))
        return jp.where(t < 0, lead, self.rt[s, jp.clip(t, 0, self.T - 1)])

    def reset(self, rng):
        c = self._config; rng, k1, k2, k3, k4, k5, k6, k7 = jax.random.split(rng, 8); lie = jax.random.uniform(k1) < c.p_lying; ql = self.bank[jax.random.randint(k2, (), 0, len(self.bank))]
        s = jax.random.randint(k3, (), 0, 4); t = (jax.random.uniform(k4) * (self.rn[s] + 40)).astype(jp.int32); e = jax.random.normal(k5, (16,)).clip(-2, 2); q = self.rq[s, t]; yaw = jax.random.uniform(k6, minval=-jp.pi, maxval=jp.pi)
        dq = jp.array([1., .02 * e[0], .02 * e[1], 0.]); w, x, y, z_ = q[3], q[4], q[5], q[6]; a, b, cc, _ = dq; qt = jp.array([w * a - x * b - y * cc, w * b + x * a - z_ * cc, w * cc + y * a + z_ * b, x * cc - y * b + z_ * a]); qt /= jp.linalg.norm(qt)
        q = jp.concatenate([jp.zeros(2), q[2:3] + .002, qt, q[7:] + .03 * e[4:14]]); v = self.rv[s, t] * (1 + .1 * e[14]); q = jp.where(lie, ql, q); v = jp.where(lie, 0., v); t = jp.where(lie, -LEAD, t)
        data = mjx_env.init(self.mjx_model, qpos=q, qvel=v, ctrl=q[7:]); info = self.luck(k7); sp = jp.where(lie, q[7:], q[7:] + jp.clip(self.rt[s, jp.maximum(t, 0)] - q[7:], -.12, .12))
        info.update(rng=rng, sp=sp, q3=jp.tile(sp, (3, 1)), tgt=sp, hist=jp.zeros((G.FRAMES, G.NF)), imu1=jp.array([0, 0, 0, 0, 0, -1.]), qd1=jp.zeros(10), t=t, s=s, t0=t, s0=s, q0=q[7:], sp0=sp)
        info["hist"] = jp.tile(self.frame(data, info, rng)[0], (G.FRAMES, 1)); met = {f"r/{k}": jp.zeros(()) for k in c.w.keys()} | {k: jp.zeros(()) for k in ("standing", "late", "follow")}
        return mjx_env.State(data, self.obs(data, info), jp.zeros(()), jp.zeros(()), met, info)

    def obs(self, d, i):
        t = jp.clip(i["t"], 0, self.T - 1); s = i["s"]; ref = jp.concatenate([self.base(i, 1) - DEFAULT, self.base(i, 6) - DEFAULT, self.ru[s, jp.clip(t + 1, 0, self.T - 1)], jax.nn.one_hot(s, 4), jp.array([i["t"] / 200., jp.where(i["t"] < 0, 1., 0.), jp.where(i["t"] > self.rn[s], 1., 0.)])])
        o = super().obs(d, dict(i, k=i["t"])); return {"state": jp.concatenate([o["state"], ref]), "privileged_state": jp.concatenate([o["privileged_state"], ref, d.xmat[self.torso][2] - self.ru[s, t], (d.qpos[2:3] - self.rq[s, t, 2]) * 10])}

    def step(self, state, action):
        i = dict(state.info); d = state.data; cfg = self._config; fresh = (i["steps"] == 0) if "steps" in i else (i["k"] == 0)
        rng, k1, k3, k4 = jax.random.split(i["rng"], 4); i["rng"] = rng; new = self.luck(k1); new.update(sp=i["sp0"], q3=jp.tile(i["sp0"], (3, 1)), tgt=i["sp0"], t=i["t0"], s=i["s0"])
        for a, b in new.items(): i[a] = jp.where(fresh, b, i[a])
        u = d.xmat[self.torso][2]; i["s"] = jp.where(i["t"] == -LOOK, jp.argmax(jp.array([-u[0], u[0], -u[1], u[1]])), i["s"])
        t = jp.clip(self.base(i) + jp.clip((i['t'] + 15) / 15., 0, 1) * RES * action, LO, HI); sl = cfg.slew * DT; t = jp.clip(t, i["tgt"] - sl, i["tgt"] + sl); i["tgt"] = t; i["q3"] = jp.concatenate([(t - i["zero"])[None], i["q3"][:2]])
        kick = i["next_push"] <= 0; un = jax.random.uniform(k4, (4,), minval=-1, maxval=1); i["next_push"] = jp.where(kick, 100, i["next_push"] - 1); d = d.replace(qvel=d.qvel.at[:2].add(jp.where(kick, 1., 0.) * un[:2] * cfg.dr.push)); h = .004; m = self.mjx_model

        def sub(c, l):
            d, sp, sv = c; back = jp.clip(-(-(i["lag"] - l) // G.NSUB), 0, 2); e = i["q3"][back] - sp
            v = jp.sign(e) * jp.minimum(jp.minimum(jp.sqrt(2 * i["acc"] * jp.abs(e)), i["vmax"]), jp.abs(e) / h); sv = jp.clip(v, sv - i["acc"] * h, sv + i["acc"] * h); sp = sp + sv * h
            d = mjx.step(m, d.replace(ctrl=sp)); return (d, sp, sv), d.actuator_force
        (d, i["sp"], i["sv"]), tq = jax.lax.scan(sub, (d, i["sp"], i["sv"]), jp.arange(G.NSUB))
        i["t"] = i["t"] + 1; s = i["s"]; k = jp.clip(i["t"], 0, self.T - 1); on = i["t"] >= 0; R = d.xmat[self.torso]; up = R[2, 2]; z = d.qpos[2]; q = d.qpos[7:]; fz = d.site_xpos[self.fs, 2]; flat = d.geom_xmat[self.fg][:, 2, 2]; near = jp.linalg.norm(d.site_xpos[self.fs[0], :2] - d.site_xpos[self.fs[1], :2])
        du = ((R[2] - self.ru[s, k]) ** 2).sum(); dz = z - self.rq[s, k, 2]; X = lambda x: jp.exp(-x); lim = m.actuator_forcerange[:, 1]; act = action - i["a1"]; ac = action - 2 * i["a1"] + i["a2"]
        on_feet = jp.clip((up - .6) / .3, 0, 1) * jp.clip((z - fz.max() - .09) / .05, 0, 1) * jp.clip((flat.min() - .85) / .12, 0, 1); end = i["t"] > self.rn[s] - 10
        r = dict(up=jp.where(on, X(du / .12), .5), z=jp.where(on, X((dz / .025) ** 2), .5), q=jp.where(on, X(((q - self.rq[s, k, 7:]) ** 2).sum() / .6), .5), stand=on_feet * end, still=on_feet * (i["t"] > self.rn[s] + 100) * X(((q - DEFAULT) ** 2).sum() / .1 + (d.qvel[:6] ** 2 * jp.array([20, 20, 10, 1, 1, 1])).sum()),
                 rate=(act ** 2).sum(), acc=(ac ** 2).sum(), torque=(tq ** 2).mean(0).sum(), sat=(jp.maximum(jp.abs(tq) / lim - .8, 0)).mean(0).sum(), limit=(jp.maximum(self.base(i) + RES * action - HI, 0) + jp.maximum(LO - self.base(i) - RES * action, 0)).sum(), near=jp.maximum(.085 - near, 0.) * end + jp.maximum(.08 - jp.linalg.norm(d.site_xpos[self.fs[0]] - d.site_xpos[self.fs[1]]), 0.), res=(action ** 2).sum())
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all() | (jp.abs(d.qvel).max() > 200) | (on & ((du > cfg.stop) | (jp.abs(dz) > .07))); w = cfg.w; rew = {a: jp.nan_to_num(w[a] * r[a]) for a in w}; total = jp.clip(sum(rew.values()), 0, 20) * DT
        i["a2"], i["a1"] = i["a1"], action; i["k"] = i["k"] + 1; f, sn = self.frame(d, i, k3); i["imu1"], i["qd1"] = sn[:6], sn[6:]; i["hist"] = jp.where(fresh, jp.tile(f, (G.FRAMES, 1)), jp.concatenate([f[None], i["hist"][:-1]]))
        met = dict(state.metrics); met.update({f"r/{a}": v for a, v in rew.items()}); met.update(standing=(on_feet > .8).astype(float), late=((on_feet > .8) & (i["t"] > self.rn[s] + 100)).astype(float), follow=(du < .1).astype(float)); i = {a: i[a] for a in state.info}
        return state.replace(data=d, obs=jax.tree.map(jp.nan_to_num, self.obs(d, i)), reward=total, done=bad.astype(float), metrics=met, info=i)

