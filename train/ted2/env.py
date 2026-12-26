"""Ted V2 walking in MJX: forward, back, left, right, stand. 50 Hz joint targets, 4 ms physics, the fitted servo ramp, no backlash hinges.
Bodies are drawn around the ones that reproduce the two real V2 walks of 26 Dec 2026 (reports/v2walk_1226/posterior.json)."""
from pathlib import Path
import jax, jax.numpy as jp, mujoco, numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

XML = Path(__file__).with_name("ted2.xml")
LO = np.radians([-20, -22, -100, -10, -55] * 2); HI = np.radians([20, 22, 15, 85, 57.5] * 2)
A0 = .45
DEFAULT = np.array([0, 0, -A0, 2 * A0, -A0] * 2)
SCALE = np.array([.3, .36, .6, .9, .6] * 2)
SWAP = np.r_[5:10, 0:5]; SIGN = np.array([-1, -1, 1, 1, 1] * 2)
# the searched open-loop gait (reports/v2walk_1226) stood upright: lean 0, side lift x1.4. The network adds to it.
GAIT = {'roll_a': 0.03821, 'roll_ph': -0.18533, 'roll_h3': -0.10176, 'fold': 0.12089, 'fold_ph': -0.15845, 'fold_w': 0.76476, 'push': -0.06153, 'push_ph': 0.13593, 'toe': -0.0157, 'crouch': 0.52963, 'step_ph': 0.18021, 'swr': 0.23496, 'sv': -1.5, 'yw': -0.15}
DT, NSUB, SLEW = .02, 5, 5.2 * .02
NF, FRAMES = 36, 4                                    # one frame: gyro 3, gravity 3, q 10, dq 10, last action 10
NC = 8                                                # vx, wz, heading error, on, sin, cos, tempo, spare


def feed(ph, v, w, xp=jp):
    """Joint offsets (rad) of the stepping rhythm at stride phase ph: left foot up around .25, right around .75."""
    p = GAIT; step = xp.clip(p["sv"] * v, -.25, .25); yaw = xp.clip(p["yw"] * w, -.33, .33); s = 2 * np.pi * (ph + p["roll_ph"]); roll = p["roll_a"] * xp.sin(s) + p["roll_h3"] * xp.sin(3 * s); q = []
    for side, cc in ((1, .25), (-1, .75)):
        u = (ph - cc - p["fold_ph"] + .5) % 1 - .5; g = xp.where(xp.abs(u) < p["fold_w"] / 2, xp.cos(np.pi * u / p["fold_w"]) ** 2, 0.)
        vv = (ph - cc - .5 - p["push_ph"] + .5) % 1 - .5; push = p["push"] * xp.where(xp.abs(vv) < .25, xp.cos(2 * np.pi * vv) ** 2, 0.); a = p["fold"] * g - push; st = xp.sin(2 * np.pi * (ph - cc - p["step_ph"]))
        q += [yaw * st, roll + side * p["swr"] * g, -a - step * st, 2 * a, -a + step * st + p["toe"] * g]
    return xp.stack(q)


def default_config():
    return config_dict.create(
        ctrl_dt=DT, sim_dt=.004, episode_length=1000,
        T=[.46, .60], swing=.42, lift=.022, stance_soft=1.0,
        cmd=config_dict.create(stand=.15, fwd=.30, back=.17, spin=.20, vf=[.03, .11], vb=[.02, .07], w=[.3, .9], len=[2.0, 6.0]),
        w=config_dict.create(vx=2.0, vy=.6, head=1.2, wz=.8, up=1.6, roll=.4, clock=1.5, height=1.8, lift=2.0, still=0.0, sat=0.0, pose=.8, alive=.6,
                             slip=-6., flat=-3., rate=-.12, acc=-.04, angv=-.04, torque=-.03, land=-6., yawpose=-.5, limit=-2., vz=-1.0, near=-40.),
        dr=config_dict.create(on=True, push=.2, spin=.6, bias=.35, twist=.03, grav=.2),
        noise=1.0, feed=1.0, scale=.5)


def rotz(a): return jp.array([[jp.cos(a), -jp.sin(a)], [jp.sin(a), jp.cos(a)]])


class Ted2(mjx_env.MjxEnv):
    def __init__(self, config=None, config_overrides=None):
        super().__init__(config or default_config(), config_overrides)
        m = self._mj_model = mujoco.MjModel.from_xml_path(str(XML)); assert m.opt.timestep == .004
        self._mjx_model = mjx.put_model(m)
        self.torso = m.body("torso").id; self.imu = m.site("imu").id
        self.fg = np.array([m.geom("l_foot_col").id, m.geom("r_foot_col").id]); self.fs = np.array([m.site("l_foot_site").id, m.site("r_foot_site").id])
        self.fb = np.array([m.body("l_foot").id, m.body("r_foot").id]); self.box = jp.array(m.geom_size[self.fg[0]])
        d = mujoco.MjData(m); d.qpos[7:] = DEFAULT; mujoco.mj_forward(m, d)
        self.z0 = float(d.qpos[2] - d.site_xpos[self.fs[0], 2])
        self.gyro = m.sensor_adr[m.sensor("gyro").id]

    xml_path = property(lambda s: str(XML)); action_size = property(lambda s: 10)
    mj_model = property(lambda s: s._mj_model); mjx_model = property(lambda s: s._mjx_model)

    # ---------------------------------------------------------------- commands and per-episode luck
    def command(self, k):
        c = self._config.cmd; k = jax.random.split(k, 6); u = jax.random.uniform(k[0]); U = lambda i, r: jax.random.uniform(k[i], minval=r[0], maxval=r[1])
        sg = jp.where(jax.random.bernoulli(k[3]), 1., -1.); w = U(4, c.w) * sg; f, b = U(1, c.vf), -U(2, c.vb)
        a1 = c.stand; a2 = a1 + c.fwd; a3 = a2 + c.back; a4 = a3 + c.spin
        any_v = jp.where(jax.random.bernoulli(k[5], .65), f, b)
        vx = jp.where(u < a1, 0., jp.where(u < a2, f, jp.where(u < a3, b, jp.where(u < a4, 0., any_v))))
        return jp.array([vx, jp.where((u > a3), w, 0.)])

    def luck(self, k, yaw):
        dr = self._config.dr; on = float(dr.on); K = jax.random.split(k, 20); U = lambda i, a, b, n=(): jax.random.uniform(K[i], n, minval=a, maxval=b)
        T = U(0, *self._config.T); lift = self._config.lift
        return dict(cmd=self.command(K[1]), cmd_left=(U(2, *self._config.cmd.len) / DT).astype(jp.int32), T=T, phase=jp.where(jax.random.bernoulli(K[3]), .5, 0.), amp=jp.zeros(()), on=jp.array(False),
                    goal=yaw + jp.where(jax.random.bernoulli(K[4]), U(5, -.4, .4), 0.), vema=jp.zeros(3), k=jp.array(0),
                    lag=jp.round(U(6, .5, 7.4) if on else jp.array(4.)).astype(jp.int32), acc=44. + on * U(7, -8, 4) * jp.ones(10), vmax=4.5 + on * U(8, -.5, .6),
                    zero=on * jp.radians(2.0) * jax.random.normal(K[9], (10,)).clip(-2, 2) * .8, tilt=on * jp.radians(jp.array([U(10, -2, 2), U(11, -3, 2)])), gbias=on * .004 * jax.random.normal(K[12], (3,)),
                    imulag=jax.random.bernoulli(K[13]) & (on > 0), qdlag=jax.random.bernoulli(K[19], .85) & (on > 0), force=on * dr.bias * jp.where(jax.random.bernoulli(K[14], .5), 1., 0.) * U(15, -1, 1, (2,)),
                    twist=on * dr.twist * jp.where(jax.random.bernoulli(K[16], .5), 1., 0.) * U(17, -1, 1), next_push=(U(18, .5, 4.) / DT).astype(jp.int32),
                    a1=jp.zeros(10), a2=jp.zeros(10), sv=jp.zeros(10), drift=jp.zeros(()))

    def yaw(self, d): R = d.xmat[self.torso]; return jp.arctan2(R[1, 0], R[0, 0])

    def reset(self, rng):
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        yaw = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi); q = jp.array(DEFAULT) + .04 * jax.random.normal(k2, (10,)).clip(-2, 2)
        tilt = .03 * jax.random.normal(k3, (2,)).clip(-2, 2); qz = jp.array([jp.cos(yaw / 2), 0, 0, jp.sin(yaw / 2)]); qt = jp.array([1., tilt[0] / 2, tilt[1] / 2, 0.]); qt /= jp.linalg.norm(qt)
        qw = jp.array([qz[0] * qt[0], qz[0] * qt[1] - qz[3] * qt[2], qz[0] * qt[2] + qz[3] * qt[1], qz[3] * qt[0]])
        qpos = jp.concatenate([jp.array([0., 0., self.z0 + .001]), qw, q]); qvel = jp.concatenate([.08 * jax.random.normal(k4, (3,)).clip(-2, 2) * jp.array([1, 1, 0.]), jp.zeros(13)])
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=q)
        info = self.luck(k5, yaw); info.update(rng=rng, sp=q, q3=jp.tile(q, (3, 1)), tgt=q, hist=jp.zeros((FRAMES, NF)), imu1=jp.array([0, 0, 0, 0, 0, -1.]), qd1=jp.zeros(10))
        info["hist"] = jp.tile(self.frame(data, info, rng)[0], (FRAMES, 1))
        met = {f"r/{k}": jp.zeros(()) for k in self._config.w.keys()} | {"lift": jp.zeros(()), "verr": jp.zeros(()), "herr": jp.zeros(()), "lean": jp.zeros(()), "fall": jp.zeros(())}
        return mjx_env.State(data, self.obs(data, info, jp.zeros(2)), jp.zeros(()), jp.zeros(()), met, info)

    # ---------------------------------------------------------------- what he feels
    def frame(self, d, i, rng):
        n = self._config.noise; k = jax.random.split(rng, 4); R = d.site_xmat[self.imu]
        a, b = i["tilt"]; S = jp.array([[1, 0, b], [0, 1, -a], [-b, a, 1]])
        gy = S @ d.sensordata[self.gyro:self.gyro + 3] + i["gbias"] + n * .03 * jax.random.normal(k[0], (3,)); gr = S @ (R.T @ jp.array([0, 0, -1.])) + n * .006 * jax.random.normal(k[1], (3,))
        now = jp.concatenate([gy, gr]); use = jp.where(i["imulag"], i["imu1"][:6], now)
        q = d.qpos[7:] + i["zero"] + n * .004 * jax.random.normal(k[2], (10,)); qn = d.qvel[6:] + n * .15 * jax.random.normal(k[3], (10,)); qd = jp.where(i["qdlag"], i["qd1"], qn) if "qd1" in i else qn      # the real servos report speed one tick late (logs of 26 Dec)
        return jp.concatenate([use[:3] * .25, use[3:], q - DEFAULT, qd * .05, i["a1"]]), jp.concatenate([now, qn])

    def herr(self, d, i): return (i["goal"] - self.yaw(d) + jp.pi) % (2 * jp.pi) - jp.pi

    def ctl(self, i, h):
        on = i["on"].astype(float); p = 2 * jp.pi * i["phase"]
        return jp.array([i["cmd"][0] * 10, i["cmd"][1], jp.clip(h, -.5, .5) * 2, on, on * jp.sin(p), on * jp.cos(p), (i["T"] - .55) * 10, i["amp"]])

    def obs(self, d, i, contact):
        h = self.herr(d, i) + i["drift"]; o = jp.concatenate([i["hist"].reshape(-1), self.ctl(i, h)])
        c, z, v, wz = self.feet(d); R = self.yaw(d); vb = rotz(R).T @ d.qvel[:2]; m = self._mjx_model
        pr = jp.concatenate([o, vb * 5, d.qvel[2:3] * 5, d.qvel[3:6] * .25, d.site_xmat[self.imu][2], jp.array([self.herr(d, i) * 2]), (d.qpos[2:3] - self.z0) * 20, z * 40, v.reshape(-1) * 3, contact,
                             d.actuator_force * .4, i["sp"] - DEFAULT, i["vema"] * 5, i["zero"] * 10, i["tilt"] * 10, i["force"] * 3, jp.array([i["twist"] * 30, i["lag"] / 4., m.geom_friction[self.fg[0], 0], m.geom_friction[self.fg[1], 0],
                              (m.actuator_gainprm[0, 0] - 27) / 10, m.opt.gravity[2] + 9.81]), (m.body_ipos[self.torso] - self._mj_model.body_ipos[self.torso]) * 50])
        return {"state": o, "privileged_state": pr}

    def feet(self, d):
        R, p = d.geom_xmat[self.fg], d.geom_xpos[self.fg]; low = p[:, 2] - jp.abs(R[:, 2, :]) @ self.box
        v = d.cvel[self.fb]; r = d.site_xpos[self.fs] - d.subtree_com[1]; lin = v[:, 3:] + jp.cross(v[:, :3], r)
        return R, low, lin, v[:, 2]

    # ---------------------------------------------------------------- one 50 Hz tick
    def step(self, state, action):
        i = dict(state.info); d = state.data; cfg = self._config
        fresh = (i["steps"] == 0) if "steps" in i else (i["k"] == 0)
        rng, k1, k2, k3, k4, k5 = jax.random.split(i["rng"], 6); i["rng"] = rng
        new = self.luck(k1, self.yaw(d)); q = d.qpos[7:]
        new.update(sp=q, q3=jp.tile(q, (3, 1)), tgt=q)
        for a, b in new.items(): i[a] = jax.tree.map(lambda x, y: jp.where(fresh, y, x), i[a], b)
        # a new key press
        end = i["cmd_left"] <= 0; c2 = self.command(k2); i["cmd"] = jp.where(end, c2, i["cmd"])
        i["cmd_left"] = jp.where(end, (jax.random.uniform(k3, minval=cfg.cmd.len[0], maxval=cfg.cmd.len[1]) / DT).astype(jp.int32), i["cmd_left"] - 1)
        want = jp.abs(i["cmd"]).sum() > 0; p0 = i["phase"]; p1 = p0 + DT / i["T"]; cross = jp.floor(p1 * 2) > jp.floor(p0 * 2)
        stop = i["on"] & ~want & cross                                          # finish the step, then stand
        on = want | (i["on"] & ~stop); i["phase"] = jp.where(on, p1 % 1., jp.where(stop, (jp.floor(p1 * 2) / 2) % 1., p0)); i["on"] = on
        # what the servos are told
        i["amp"] = jp.clip(i["amp"] + jp.where(on, 1., -1.) * DT / .4, 0., 1.); raw = DEFAULT + cfg.feed * i["amp"] * feed(i["phase"], i["cmd"][0], i["cmd"][1]) + cfg.scale * SCALE * action
        t = jp.clip(raw, LO, HI); t = jp.clip(t, i["tgt"] - SLEW, i["tgt"] + SLEW); i["tgt"] = t
        i["q3"] = jp.concatenate([(t - i["zero"])[None], i["q3"][:2]])
        # pushes: sudden kick in speed and spin; steady side force and twist (a tether, a sloped floor, uneven soles)
        kick = (i["next_push"] <= 0) & (cfg.dr.push > 0); u = jax.random.uniform(k4, (4,), minval=-1, maxval=1)
        i["next_push"] = jp.where(kick, (1. + 4. * jp.abs(u[3])) / DT, i["next_push"] - 1).astype(jp.int32)
        dv = jp.where(kick, 1., 0.) * jp.array([u[0] * cfg.dr.push, u[1] * cfg.dr.push, 0, 0, 0, u[2] * cfg.dr.spin])
        F = jp.zeros((self._mj_model.nbody, 6)).at[self.torso].set(jp.concatenate([i["force"], jp.zeros(3), i["twist"][None]]))
        d = d.replace(qvel=d.qvel.at[:6].add(dv), xfrc_applied=F)
        h = .004; m = self.mjx_model

        def sub(c, l):
            d, sp, sv = c; back = jp.clip(-(-(i["lag"] - l) // NSUB), 0, 2); g = i["q3"][back]
            e = g - sp; v = jp.sign(e) * jp.minimum(jp.minimum(jp.sqrt(2 * i["acc"] * jp.abs(e)), i["vmax"]), jp.abs(e) / h)
            sv = jp.clip(v, sv - i["acc"] * h, sv + i["acc"] * h); sp = sp + sv * h; d = mjx.step(m, d.replace(ctrl=sp))
            _, low, lin, wz = self.feet(d); on_ = low < .0008
            return (d, sp, sv), (on_, jp.sum(lin[:, :2] ** 2, -1) + (.03 * wz) ** 2, low, lin[:, 2], d.actuator_force)
        (d, i["sp"], i["sv"]), (tc, sl, low, vz, tq) = jax.lax.scan(sub, (d, i["sp"], i["sv"]), jp.arange(NSUB))
        contact = tc.mean(0) > .5; low = low[-1]; Rf = d.geom_xmat[self.fg]
        # heading and stride-averaged speed
        yaw = self.yaw(d); spin = jp.abs(i["cmd"][1]) > 0
        err = (i["goal"] + i["cmd"][1] * DT - yaw + jp.pi) % (2 * jp.pi) - jp.pi; err = jp.where(want, jp.clip(err, -.45, .45), 0.); i["goal"] = yaw + err
        i["drift"] = jp.clip(i["drift"] + .0015 * jax.random.normal(k5), -.05, .05)
        vb = rotz(yaw).T @ d.qvel[:2]; now = jp.array([vb[0], vb[1], (d.xmat[self.torso] @ d.qvel[3:6])[2]]); i["vema"] = i["vema"] + (DT / .28) * (now - i["vema"]); ve = i["vema"]
        vx, wz = i["cmd"]; on_f = i["on"].astype(float)
        # the clock: left foot up around .25, right around .75
        ph = jp.array([(i["phase"] - .25 + .5) % 1 - .5, (i["phase"] - .75 + .5) % 1 - .5]); s = cfg.swing
        up_t = jp.where(jp.abs(ph) < s / 2, jp.cos(jp.pi * ph / s) ** 2, 0.) * on_f; sw = jp.abs(ph) < s / 2 - .03; sw = sw & i["on"]; st = ~(jp.abs(ph) < s / 2 + .03) | ~i["on"]
        g = d.site_xmat[self.imu].T @ jp.array([0, 0, -1.]); R = d.xmat[self.torso]; w_l = d.qvel[3:6]
        rate = action - i["a1"]; acc = action - 2 * i["a1"] + i["a2"]; q = d.qpos[7:]; fy = (rotz(yaw).T @ (d.site_xpos[self.fs, :2] - d.qpos[:2]).T)[1]
        W = cfg.w; X = lambda x: jp.exp(-x)
        r = dict(vx=X((ve[0] - vx) ** 2 / .0012), vy=X(ve[1] ** 2 / .0016), head=X(err ** 2 / .05), wz=X((ve[2] - wz) ** 2 / .2), up=X(g[0] ** 2 / .008), roll=X(g[1] ** 2 / .03),
                 clock=.5 * (jp.where(sw, ~contact, jp.where(st, contact, True))).sum(), height=.5 * X((low - cfg.lift * up_t) ** 2 / 7e-5).sum(), lift=jp.where(up_t > .3, jp.clip(low / (cfg.lift * jp.maximum(up_t, .3)), 0, 1), 0.).sum() - jp.where(up_t > .3, 1., 0.).sum(), alive=1.,
                 pose=(1 - on_f) * X(((q - DEFAULT) ** 2).sum() / .06) + on_f * X(((q - DEFAULT)[jp.array([0, 5])] ** 2).sum() / .1),
                 slip=(sl * tc).mean(0).sum(), flat=(Rf[:, 2, :2] ** 2).sum(), rate=(rate ** 2).sum(), acc=(acc ** 2).sum(), angv=(w_l[:2] ** 2).sum(), torque=(tq ** 2).mean(0).sum(),
                 land=jp.where(low < .006, jp.minimum(vz.min(0), 0) ** 2, 0.).sum(), yawpose=(q[jp.array([0, 5])].sum()) ** 2, still=(1 - on_f) * (.5 * X((d.qvel[6:] ** 2).sum() / 2.) + .5 * X((rate ** 2).sum() / .1)), sat=jp.maximum(jp.abs(tq) / m.actuator_forcerange[:, 1] - .75, 0).mean(0).sum(),
                 limit=(jp.maximum(raw - HI, 0) + jp.maximum(LO - raw, 0)).sum(), vz=d.qvel[2] ** 2, near=jp.maximum(.075 - (fy[0] - fy[1]), 0.))
        fall = (R[2, 2] < .7) | (d.qpos[2] < .105) | ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        rew = {k: jp.nan_to_num(W[k] * r[k]) for k in W}; total = jp.clip(sum(rew.values()), -3., 20.) * DT - fall * 1.0
        i["a2"], i["a1"] = i["a1"], action; i["k"] = i["k"] + 1
        f, sn = self.frame(d, i, k3); i["imu1"], i["qd1"] = sn[:6], sn[6:]; i["hist"] = jp.where(fresh, jp.tile(f, (FRAMES, 1)), jp.concatenate([f[None], i["hist"][:-1]]))
        met = dict(state.metrics); met.update({f"r/{k}": v for k, v in rew.items()}); on2 = up_t > .9
        met.update(lift=(jp.where(on2, low, 0.).sum() / .1) * 1000 * .1, verr=jp.abs(ve[0] - vx), herr=jp.abs(err), lean=jp.degrees(jp.arcsin(jp.clip(-g[0], -1, 1))), fall=fall.astype(float))
        i = {k: i[k] for k in state.info}
        o = jax.tree.map(jp.nan_to_num, self.obs(d, i, contact.astype(float)))
        return state.replace(data=d, obs=o, reward=total, done=fall.astype(float), metrics=met, info=i)


def randomizer(mj_model, dr):
    m0 = mj_model; feet = np.array([m0.geom("l_foot_col").id, m0.geom("r_foot_col").id]); floor = m0.geom("floor").id; torso = m0.body("torso").id

    def fn(model, rng):
        @jax.vmap
        def one(rng):
            K = jax.random.split(rng, 16); U = lambda i, a, b, n=(): jax.random.uniform(K[i], n, minval=a, maxval=b); s = float(dr["on"])
            fr = jp.exp(U(0, np.log(.25), np.log(.8))) if s else .45; ra = jp.exp(U(1, -.35, .35)) if s else 1.; f2 = jp.array([fr * 2 / (1 + ra), fr * 2 * ra / (1 + ra)])
            tors = jp.exp(U(2, np.log(.7), np.log(5.))) if s else 2.
            gf = model.geom_friction.at[floor].set(jp.array([.01, 0., .0001])).at[feet, 0].set(f2).at[feet, 1].set(2 / 3 * f2 * .005 * tors)
            sr = model.geom_solref.at[:, 0].set(U(3, .01, .045) if s else .02)
            kp = 17 * 1.6 * (U(4, .95, 1.5) if s else 1.25) * (1 + s * U(5, -.06, .06, (10,))); fo = 2.28 * (U(6, .78, 1.1) if s else .95) * (1 + s * U(7, -.05, .05, (10,)))
            gp = model.actuator_gainprm.at[:, 0].set(kp); bp = model.actuator_biasprm.at[:, 1].set(-kp)
            damp = model.dof_damping.at[6:].multiply(U(8, .75, 1.2) if s else .96); fl = model.dof_frictionloss.at[6:].multiply(1.4 * (1 + s * U(9, -.3, .3))); ar = model.dof_armature.at[6:].multiply(.29 * (1 + s * U(10, -.2, .2)))
            ms = 1 + s * U(11, -.06, .1); com = s * jp.array([U(12, -.012, .012), jax.random.normal(K[15]).clip(-2, 2) * .003, U(13, -.040, .005)])
            low = jax.random.bernoulli(K[14], dr["grav"] * s); g = jp.where(low, .5 + .45 * jax.random.uniform(jax.random.fold_in(K[14], 1)), 1.)
            a = s * jp.radians(jax.random.uniform(jax.random.fold_in(K[14], 2), (2,), minval=-3, maxval=3)); gq = model.geom_quat.at[feet].set(jp.stack([jp.cos(a / 2), jp.sin(a / 2), 0 * a, 0 * a], -1))
            return {"geom_friction": gf, "geom_solref": sr, "actuator_gainprm": gp, "actuator_biasprm": bp, "actuator_forcerange": jp.stack([-fo, fo], -1), "dof_damping": damp, "dof_frictionloss": fl, "dof_armature": ar,
                    "body_mass": model.body_mass * ms, "body_inertia": model.body_inertia * ms, "body_ipos": model.body_ipos.at[torso].add(com), "geom_quat": gq, "opt.gravity": jp.array([0., 0., -9.81]) * g}
        out = one(rng); ax = jax.tree_util.tree_map(lambda x: None, model).tree_replace({k: 0 for k in out})
        return model.tree_replace(out), ax
    return fn


# ---------------------------------------------------------------- mirror image of everything the actor sees
def mirror():
    s_f = np.r_[-1, 1, -1, 1, -1, 1, SIGN, SIGN, SIGN]; i_f = np.r_[0:6, 6 + SWAP, 16 + SWAP, 26 + SWAP]
    idx = np.concatenate([k * NF + i_f for k in range(FRAMES)] + [FRAMES * NF + np.arange(NC)]); sg = np.concatenate([s_f] * FRAMES + [np.array([1, -1, -1, 1, -1, -1, 1, 1])])
    return idx, sg.astype(float)
