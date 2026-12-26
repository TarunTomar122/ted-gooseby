"""Ted V2 gets up from any lying pose, then stands. Same body randomisation and servo model as env.py; learning order after Microduck/HoST:
one goal pose, loose costs first, some robots lighter than real so standing is found early (dr.light), then all at full weight."""
from pathlib import Path
import jax, jax.numpy as jp, mujoco, numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
import env as W

XML = Path(__file__).with_name("ted2_getup.xml"); DT, NSUB = .02, 5; NF, FRAMES = 36, 4; DEFAULT = W.DEFAULT; LO, HI = W.LO, W.HI
SCALE = np.array([.35, .39, 1.3, 1.07, 1.45] * 2)


def default_config():
    return config_dict.create(ctrl_dt=DT, sim_dt=.004, episode_length=350, slew=5.2, start_up=.12, start_tumble=.3, start_lean=1.0, start_mid=.0, start_way=.0, start_near=.0,
        w=config_dict.create(up=1.0, height=1.5, stand=2.5, rise=0., pose=1.5, still=.6, feet=.6, rate=-.015, acc=-.004, torque=-.02, speed=-.0008, limit=-.3, hit=-.0, sat=-.0, near=-10., over=0., yaw=0., prog=0.),
        dr=config_dict.create(on=True, grav=0.0, light=.35, light_min=.45, light_max=1.0, push=.15), noise=1.0)


class GetUp(mjx_env.MjxEnv):
    def __init__(self, config=None, config_overrides=None):
        super().__init__(config or default_config(), config_overrides)
        m = self._mj_model = mujoco.MjModel.from_xml_path(str(XML)); self._mjx_model = mjx.put_model(m); assert m.opt.timestep == .004
        self.torso = m.body("torso").id; self.imu = m.site("imu").id; self.fg = np.array([m.geom("l_foot_col").id, m.geom("r_foot_col").id]); self.fs = np.array([m.site("l_foot_site").id, m.site("r_foot_site").id])
        d = mujoco.MjData(m); d.qpos[7:] = DEFAULT; mujoco.mj_forward(m, d); self.z0 = float(d.qpos[2] - d.site_xpos[self.fs[0], 2]); self.gyro = m.sensor_adr[m.sensor("gyro").id]
        self.bank = jp.array(np.load(XML.with_name("getup_bank.npz"))["q"]); self.box = jp.array(m.geom_size[self.fg[0]]); self.bank2 = jp.array(np.load(XML.with_name("getup_bank2.npz"))["x"])
        z3 = np.load(XML.with_name("getup_bank3.npz")); self.bank3 = jp.array(z3["x"]); self.near = jp.array(z3["near"]); self.kneel = jp.array(z3["kneel"])       # places passed on the found way up; the stable half-kneels
    xml_path = property(lambda s: str(XML)); action_size = property(lambda s: 10); mj_model = property(lambda s: s._mj_model); mjx_model = property(lambda s: s._mjx_model)

    def luck(self, k):
        on = float(self._config.dr.on); K = jax.random.split(k, 9); U = lambda i, a, b, n=(): jax.random.uniform(K[i], n, minval=a, maxval=b)
        return dict(lag=jp.round(U(0, .5, 7.4)).astype(jp.int32), acc=44. + on * U(1, -8, 4) * jp.ones(10), vmax=4.5 + on * U(2, -.6, .5), zero=on * jp.radians(1.6) * jax.random.normal(K[3], (10,)).clip(-2, 2),
                    tilt=on * jp.radians(jp.array([U(4, -2, 2), U(5, -3, 2)])), gbias=on * .004 * jax.random.normal(K[6], (3,)), imulag=jax.random.bernoulli(K[7]), qdlag=jax.random.bernoulli(jax.random.fold_in(K[7], 1), .85), next_push=(U(8, 3., 6.) / DT).astype(jp.int32),
                    a1=jp.zeros(10), a2=jp.zeros(10), sv=jp.zeros(10), k=jp.array(0))

    def reset(self, rng):
        c = self._config; rng, k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 7)
        q = self.bank[jax.random.randint(k1, (), 0, len(self.bank))]; u = jax.random.uniform(k2)
        # some start upright, some start falling: tilted by a random angle just above the floor
        w = jax.random.normal(k3, (4,)); w /= jp.linalg.norm(w); tum = q.at[3:7].set(w).at[2].set(.14)
        yaw = jax.random.uniform(k4, minval=-jp.pi, maxval=jp.pi); th = .15 * jax.random.normal(k5, (2,)).clip(-2, 2); ld0 = jax.random.uniform(jax.random.fold_in(k5, 2), minval=-.35, maxval=1.0) * c.start_lean; qt = jp.array([1., th[0] / 2, th[1] / 2 + jp.tan(ld0 / 2), 0.]); qt /= jp.linalg.norm(qt); a, b = jp.cos(yaw / 2), jp.sin(yaw / 2)
        s_ = jax.random.uniform(jax.random.fold_in(k5, 1), minval=.2, maxval=.72); ld = jax.random.uniform(jax.random.fold_in(k5, 2), minval=-.35, maxval=1.0) * c.start_lean      # squats, some bent far forward (the way up from the floor)
        sq = jp.tile(jp.array([0, 0, -s_ - ld, 2 * s_, -s_]), 2) + .06 * (q[7:] - DEFAULT); zq = self.z0 + .113 * (jp.cos(s_) - np.cos(.45)) - .05 * (1 - jp.cos(ld)) + .012
        upr = jp.concatenate([jp.array([0, 0, zq]), jp.array([a * qt[0], a * qt[1] - b * qt[2], a * qt[2] + b * qt[1], b * qt[0]]), sq])
        q = jp.where(u < c.start_up, upr, jp.where(u < c.start_up + c.start_tumble, tum, q))
        mid = self.bank2[jax.random.randint(jax.random.fold_in(k1, 1), (), 0, len(self.bank2))]; use = (u > 1 - c.start_mid); q = jp.where(use, mid[:17], q); v0 = jp.where(use, mid[17:], 0.)
        way = self.bank3[jax.random.randint(jax.random.fold_in(k1, 2), (), 0, len(self.bank3))]; use = jax.random.uniform(jax.random.fold_in(k2, 1)) < c.start_way; q = jp.where(use, way[:17], q); v0 = jp.where(use, way[17:], v0)
        way = self.near[jax.random.randint(jax.random.fold_in(k1, 3), (), 0, len(self.near))]; use = jax.random.uniform(jax.random.fold_in(k2, 2)) < c.start_near; q = jp.where(use, way[:17], q); v0 = jp.where(use, way[17:], v0)
        data = mjx_env.init(self.mjx_model, qpos=q, qvel=v0, ctrl=q[7:]); info = self.luck(k6)
        info.update(rng=rng, sp=q[7:], q3=jp.tile(q[7:], (3, 1)), tgt=q[7:], hist=jp.zeros((FRAMES, NF)), imu1=jp.array([0, 0, 0, 0, 0, -1.]), qd1=jp.zeros(10), ph=jp.zeros(()))
        info["hist"] = jp.tile(self.frame(data, info, rng)[0], (FRAMES, 1)); met = {f"r/{k}": jp.zeros(()) for k in c.w.keys()} | {"standing": jp.zeros(()), "late": jp.zeros(())}
        return mjx_env.State(data, self.obs(data, info), jp.zeros(()), jp.zeros(()), met, info)

    frame = W.Ted2.frame

    def obs(self, d, i):
        o = i["hist"].reshape(-1); m = self._mjx_model; R = d.xmat[self.torso]
        pr = jp.concatenate([o, d.qvel[:3], d.qvel[3:6] * .2, R[2], d.qpos[2:3] * 10, d.site_xpos[self.fs, 2] * 10, d.geom_xmat[self.fg][:, 2, 2], d.actuator_force * .4, i["sp"] - DEFAULT, i["zero"] * 10, i["tilt"] * 10,
                             jp.array([i["lag"] / 4., m.geom_friction[self.fg[0], 0], m.geom_friction[self.fg[1], 0], (m.actuator_gainprm[0, 0] - 27) / 10, m.opt.gravity[2] / 4 + 2, i["k"] / 200.])])
        return {"state": o, "privileged_state": pr}

    def phi(self, d, on_feet):          # 0..1 how far along the way: near a half-kneel up to .5, on both feet up to 1
        x = jp.concatenate([d.xmat[self.torso][2] * 1.5, d.qpos[2:3] / .04, .6 * d.qpos[7:]]); k = jp.sqrt(((self.kneel - x) ** 2).sum(-1).min() + 1e-6)
        R = d.xmat[self.torso]; fz = d.site_xpos[self.fs, 2]; fl = d.geom_xmat[self.fg][:, 2, 2]; sole = jp.clip((fl - .7) / .25, 0, 1) * jp.exp(-jp.maximum(fz, 0) / .015)      # from there the reward climbs with every bit he rises
        rise = jp.clip((d.qpos[2] - .085) / .085, 0, 1) * jp.clip((R[2, 2] - .4) / .5, 0, 1) * (.5 + .25 * sole.sum()); return jp.maximum(.45 * jp.exp(-k / 1.2), rise)

    def step(self, state, action):
        i = dict(state.info); d = state.data; cfg = self._config; fresh = (i["steps"] == 0) if "steps" in i else (i["k"] == 0)
        rng, k1, k3, k4 = jax.random.split(i["rng"], 4); i["rng"] = rng; new = self.luck(k1); q = d.qpos[7:]; new.update(sp=q, q3=jp.tile(q, (3, 1)), tgt=q)
        for a, b in new.items(): i[a] = jp.where(fresh, b, i[a])
        t = jp.clip(DEFAULT + SCALE * action, LO, HI); sl = cfg.slew * DT; t = jp.clip(t, i["tgt"] - sl, i["tgt"] + sl); i["tgt"] = t; i["q3"] = jp.concatenate([(t - i["zero"])[None], i["q3"][:2]])
        kick = i["next_push"] <= 0; u = jax.random.uniform(k4, (4,), minval=-1, maxval=1); i["next_push"] = jp.where(kick, 100, i["next_push"] - 1)
        d = d.replace(qvel=d.qvel.at[:2].add(jp.where(kick, 1., 0.) * u[:2] * cfg.dr.push)); h = .004; m = self.mjx_model

        def sub(c, l):
            d, sp, sv = c; back = jp.clip(-(-(i["lag"] - l) // NSUB), 0, 2); g = i["q3"][back]; e = g - sp
            v = jp.sign(e) * jp.minimum(jp.minimum(jp.sqrt(2 * i["acc"] * jp.abs(e)), i["vmax"]), jp.abs(e) / h); sv = jp.clip(v, sv - i["acc"] * h, sv + i["acc"] * h); sp = sp + sv * h
            d = mjx.step(m, d.replace(ctrl=sp)); return (d, sp, sv), (d.actuator_force, d.qacc[:3])
        (d, i["sp"], i["sv"]), (tq, qa) = jax.lax.scan(sub, (d, i["sp"], i["sv"]), jp.arange(NSUB))
        R = d.xmat[self.torso]; up = R[2, 2]; fz = d.site_xpos[self.fs, 2]; flat = d.geom_xmat[self.fg][:, 2, 2]; z = d.qpos[2]; q = d.qpos[7:]
        near = jp.linalg.norm(d.site_xpos[self.fs[0], :2] - d.site_xpos[self.fs[1], :2])
        on_feet = jp.clip((up - .6) / .3, 0, 1) * jp.clip((z - fz.max() - .09) / .05, 0, 1) * jp.clip((flat.min() - .85) / .12, 0, 1)       # 0..1: standing on both soles
        lim = m.actuator_forcerange[:, 1]; act = action - i["a1"]; acc = action - 2 * i["a1"] + i["a2"]; X = lambda x: jp.exp(-x)
        r = dict(up=.5 + .5 * up, height=jp.clip((z - .04) / (self.z0 - .04), 0, 1), stand=on_feet, rise=self.phi(d, on_feet), pose=on_feet * X(((q - DEFAULT) ** 2).sum() / .25), still=on_feet * X((d.qvel[:6] ** 2 * jp.array([20, 20, 10, 1, 1, 1])).sum()), feet=.5 * (jp.clip(flat, 0, 1) * X(jp.maximum(fz, 0) / .02)).sum(),
                 rate=(act ** 2).sum(), acc=(acc ** 2).sum(), torque=(tq ** 2).mean(0).sum(), speed=(d.qvel[6:] ** 2).sum(), limit=(jp.maximum(DEFAULT + SCALE * action - HI, 0) + jp.maximum(LO - DEFAULT - SCALE * action, 0)).sum(),
                 hit=jp.maximum(jp.linalg.norm(qa, axis=-1) - 30., 0).mean() / 30., sat=(jp.maximum(jp.abs(tq) / lim - .8, 0)).mean(0).sum(), near=jp.maximum(.085 - near, 0.), over=jp.clip(flat, 0, 1).min() * X(jp.maximum(fz.max(), 0) / .015) * X(jp.linalg.norm(d.subtree_com[1][:2] - d.site_xpos[self.fs, :2].mean(0)) / .04), yaw=d.qvel[5] ** 2)
        ph = self.phi(d, on_feet); r['prog'] = jp.where(fresh, 0., (ph - i['ph']) / DT); i['ph'] = ph
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all() | (jp.abs(d.qvel).max() > 200); w = cfg.w; rew = {k: jp.nan_to_num(w[k] * r[k]) for k in w}; total = jp.clip(sum(rew.values()), -20, 20) * DT
        i["a2"], i["a1"] = i["a1"], action; i["k"] = i["k"] + 1; f, sn = self.frame(d, i, k3); i["imu1"], i["qd1"] = sn[:6], sn[6:]; i["hist"] = jp.where(fresh, jp.tile(f, (FRAMES, 1)), jp.concatenate([f[None], i["hist"][:-1]]))
        met = dict(state.metrics); met.update({f"r/{k}": v for k, v in rew.items()}); met.update(standing=(on_feet > .8).astype(float), late=(on_feet > .8) * (i["k"] > 250) * 3.5); i = {k: i[k] for k in state.info}
        return state.replace(data=d, obs=jax.tree.map(jp.nan_to_num, self.obs(d, i)), reward=total, done=bad.astype(float), metrics=met, info=i)


def randomizer(mj_model, dr):
    base = W.randomizer(mj_model, {"on": True, "grav": 0.0}); balls = np.array([g for g in range(mj_model.ngeom) if (mj_model.geom(g).name or "").startswith("ball")])
    def fn(model, rng):
        m, ax = base(model, rng); n = rng.shape[0]; k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3); k1 = jax.random.fold_in(rng[0], 3); k2 = jax.random.fold_in(rng[0], 4); k3 = jax.random.fold_in(rng[0], 5)
        light = jax.random.bernoulli(k1, dr["light"], (n,)); s = jp.where(light, jax.random.uniform(k2, (n,), minval=dr["light_min"], maxval=dr["light_max"]), 1.); mu = jp.exp(jax.random.uniform(k3, (n, 1), minval=np.log(.2), maxval=np.log(.6)))
        g = jp.stack([0 * s, 0 * s, -9.81 * s], -1); return m.tree_replace({"opt.gravity": g, "geom_friction": m.geom_friction.at[:, balls, 0].set(jp.tile(mu, (1, len(balls))))}), ax
    return fn
