"""Find an example walk whose feet really leave the floor, by trying it in physics (round 5, 15 Dec 2026).

The IK gaits of gait_grid.py lift a foot 20 mm on paper, but replayed in physics the lowest corner of the foot rises under
1 mm: nothing makes the body actually rock onto the other leg. Here a simple pattern (rock with the hip rolls, shorten the
swing leg, push with the other one, swing the hip pitch to travel, the hip yaw to turn) is tuned by simulation with
honest motors (torque limit, speed ramp, friction), so whatever it finds is something Ted's body can do.

    ../.venv/bin/python gait_search.py T=0.54 acc=39 out=best.npz [vx=0.08 wz=0 start=other.npz iters=40]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

A = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
XML = Path(__file__).resolve().parent / "biped_backlash.xml"
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
#        name      start  spread  low    high
PAR = [("roll_a",  .10,   .06,   0.0,   .45),    # hip-roll swing (rad): both hips together, rocks the body
       ("roll_ph", .00,   .15,   -.5,   .5),     # its timing, in strides
       ("roll_h3", .00,   .03,   -.15,  .15),    # third harmonic: squarer or sharper rocking
       ("splay",   .00,   .03,   -.12,  .12),    # legs out (+) or in
       ("lift",    .18,   .08,   .02,   .55),    # how much the swing leg folds (hip and ankle; the knee does twice)
       ("lift_ph", .00,   .08,   -.25,  .25),
       ("lift_w",  .50,   .08,   .25,   .80),    # share of the stride the fold takes
       ("push",    .05,   .04,   -.15,  .30),    # how much the standing leg stretches
       ("push_ph", .00,   .10,   -.3,   .3),
       ("toe",     .00,   .05,   -.25,  .25),    # swing foot toe up (-) or down (+)
       ("crouch",  .50,   .06,   .30,   .70),
       ("lean",    .00,   .03,   -.12,  .12),    # torso lean through both hip pitches
       ("step",    .00,   .05,   -.35,  .35),    # hip-pitch swing: travel
       ("step_ph", .00,   .10,   -.3,   .3),
       ("yaw",     .00,   .05,   -.35,  .35),    # hip-yaw swing: turning
       ("swr",     .00,   .04,   -.20,  .20)]    # extra roll of the swing hip
NAMES = [p[0] for p in PAR]


def targets(x, ph):
    """Ten joint targets at stride phase ph (arrays welcome). Left foot swings around 0.25, right around 0.75."""
    p = dict(zip(NAMES, x)); ph = np.asarray(ph, float); out = np.zeros(ph.shape + (10,))
    s = 2 * np.pi * (ph + p["roll_ph"])
    roll = p["roll_a"] * np.sin(s) + p["roll_h3"] * np.sin(3 * s)
    for k, (side, c) in enumerate(((1, .25), (-1, .75))):
        u = (ph - c - p["lift_ph"] + .5) % 1 - .5
        fold = p["lift"] * np.where(np.abs(u) < p["lift_w"] / 2, np.cos(np.pi * u / p["lift_w"]) ** 2, 0)
        v = (ph - c - .5 - p["push_ph"] + .5) % 1 - .5
        push = p["push"] * np.where(np.abs(v) < .25, np.cos(2 * np.pi * v) ** 2, 0)
        a = p["crouch"] + fold - push
        st = np.sin(2 * np.pi * (ph - c - p["step_ph"]))            # foot back to front through its swing
        g = fold / max(p["lift"], 1e-6)
        out[..., 5 * k + 0] = p["yaw"] * st
        out[..., 5 * k + 1] = roll + side * p["splay"] + side * p["swr"] * g
        out[..., 5 * k + 2] = -a - p["step"] * st + p["lean"]
        out[..., 5 * k + 3] = 2 * a
        out[..., 5 * k + 4] = -a + p["step"] * st + p["toe"] * g
    return out


_c = {}


def model():
    if not _c:
        m = mujoco.MjModel.from_xml_path(str(XML)); m.opt.timestep = .002
        jid = [m.joint(n).id for n in J]; f = [m.geom(n).id for n in ("l_foot_col", "r_foot_col")]
        _c.update(m=m, d=mujoco.MjData(m), qa=m.jnt_qposadr[jid], va=m.jnt_dofadr[jid], feet=f, fr=m.dof_frictionloss.copy(), lo=m.jnt_range[jid, 0], hi=m.jnt_range[jid, 1],
                  G=m.actuator_gainprm.copy(), B=m.actuator_biasprm.copy(), c=np.array([[i, j, -1] for i in (-1, 1) for j in (-1, 1)]) * m.geom_size[f[0]])
    return _c


def sim(x, T, acc=39., force=1.8, kp=.9, loss=2., floor=.6, secs=6.0, rec=False, seed=None):
    c = model(); m, d, qa, va = c["m"], c["d"], c["qa"], c["va"]
    m.actuator_forcerange[:] = [-force, force]; m.actuator_gainprm[:] = c["G"]; m.actuator_biasprm[:] = c["B"]
    m.actuator_gainprm[:, 0] *= kp; m.actuator_biasprm[:, 1] *= kp; m.dof_frictionloss[:] = c["fr"]; m.dof_frictionloss[va] *= loss
    m.geom_friction[c["feet"], 0] = floor; m.geom_friction[m.geom("floor").id, 0] = floor
    n = int(secs / .002); P = targets(x, (np.arange(n) * .002 / T) % 1); P = np.clip(P, c["lo"] * .95, c["hi"] * .95)
    cr = x[NAMES.index("crouch")]; st = np.array([0, 0, -cr, 2 * cr, -cr] * 2)
    mujoco.mj_resetDataKeyframe(m, d, 0); d.qpos[qa] = st; mujoco.mj_kinematics(m, d)
    d.qpos[2] -= min((d.geom_xpos[f] + c["c"] @ d.geom_xmat[f].reshape(3, 3).T)[:, 2].min() for f in c["feet"]); d.ctrl[:] = st
    ramp = np.minimum(np.arange(n) * .002 / 1.2, 1)[:, None]; goal = st + ramp * (P - st)
    sp, sv = st.copy(), np.zeros(10); low, rr, pos, R, tq = [], [], [], [], 0.
    for k in range(n):
        if k % 10 == 0: g_ = goal[k]                              # the policy speaks at 50 Hz
        e = g_ - sp; v = np.clip(np.sign(e) * np.minimum(np.sqrt(2 * acc * np.abs(e)), np.abs(e) / .002), -4.8, 4.8)
        sv = np.clip(v, sv - acc * .002, sv + acc * .002); sp = sp + sv * .002; d.ctrl[:] = sp
        mujoco.mj_step(m, d)
        if k % 5 == 4:
            X = d.xmat[1]
            if X[8] < .8: return None
            if k * .002 > 2:
                low.append([(d.geom_xpos[f] + c["c"] @ d.geom_xmat[f].reshape(3, 3).T)[:, 2].min() * 1000 for f in c["feet"]])
                rr.append(np.degrees(np.arctan2(X[7], X[8]))); pos.append([d.qpos[0], d.qpos[1], np.arctan2(X[3], X[0])]); tq += np.mean(d.actuator_force ** 2)
                if rec: R.append(np.r_[k * .002, d.qpos[:7], d.qvel[:6], d.qpos[qa], d.qvel[va], [l > 1.0 for l in low[-1]], low[-1]])
    low = np.array(low); pos = np.array(pos); w = int(round(T / .01)); nn = len(low) // w; sec = len(pos) * .01; yaw = np.unwrap(pos[:, 2])
    pk = np.array([low[i * w:(i + 1) * w].max(0) for i in range(nn)]); mid = yaw.mean(); dxy = pos[-1, :2] - pos[0, :2]
    r = dict(lift=np.percentile(pk, 25, axis=0), air=(low > 2).any(1).mean(), both=(low > 2).all(1).mean(), rock=np.ptp(rr) / 2, tq=tq / len(low), vx=float(dxy @ [np.cos(mid), np.sin(mid)]) / sec,
             vy=float(dxy @ [-np.sin(mid), np.cos(mid)]) / sec, wz=(yaw[-1] - yaw[0]) / sec)
    if rec: r["rec"] = np.array(R)
    return r


def score(a):
    """Average over three sets of motors and floors: lift both feet about 12 mm, go where asked, rock and push little."""
    x, T, acc, vx, wz = a; tot = 0.
    for kw in (dict(force=1.8, kp=.9, loss=2., floor=.6), dict(force=2.3, kp=1.05, loss=1., floor=.8), dict(force=1.5, kp=.85, loss=3., floor=.45)):
        r = sim(x, T, acc, **kw)
        if r is None: tot -= 5; continue
        l = np.minimum(r["lift"], 12.) / 12
        tot += 3 * l.min() + l.mean() + 2 * min(r["air"], .45) - 2 * r["both"] - .02 * max(r["rock"] - 5, 0) - .3 * r["tq"] - 12 * abs(r["vx"] - vx) - 4 * abs(r["vy"]) - 1.2 * abs(r["wz"] - wz)
    return tot / 3


if __name__ == "__main__":
    T, acc, vx, wz, iters = float(A.get("T", .54)), float(A.get("acc", 39)), float(A.get("vx", 0)), float(A.get("wz", 0)), int(A.get("iters", 40))
    rng = np.random.default_rng(int(A.get("seed", 0))); lo, hi = np.array([p[3] for p in PAR]), np.array([p[4] for p in PAR])
    mu, sd = np.array([p[1] for p in PAR]), np.array([p[2] for p in PAR]); n, elite, best = int(A.get("pop", 96)), 14, (-9., None)
    if "start" in A: mu = np.load(A["start"])["x"]; sd = sd * .5
    frozen = [] if vx or wz else [NAMES.index(k) for k in ("step", "step_ph", "yaw")]
    sd[frozen] = 0; mu[frozen] = 0; cov = np.diag(sd ** 2)
    with ProcessPoolExecutor(int(A.get("jobs", 8))) as ex:
        for it in range(iters):
            m_ = n * (4 if it == 0 and "start" not in A else 1)
            X = np.clip(rng.multivariate_normal(mu, cov * (4 if m_ > n else 1), m_), lo, hi); X[0] = mu
            if best[1] is not None: X[1] = best[1]
            S = np.array(list(ex.map(score, [(x, T, acc, vx, wz) for x in X], chunksize=4))); o = np.argsort(-S)
            if S[o[0]] > best[0]: best = (S[o[0]], X[o[0]])
            E = X[o[:elite]]; mu = .2 * mu + .8 * E.mean(0); cov = .35 * cov + .65 * (np.cov(E.T) + np.diag((sd * .03) ** 2))
            if it % 10 == 9 or it == iters - 1:
                r = sim(best[1], T, acc); print(f"T {T} acc {acc:.0f} vx {vx} wz {wz} it {it + 1:3d} score {best[0]:.2f}", {k: np.round(v, 2) for k, v in r.items()} if r else "fell", flush=True)
    np.savez(A.get("out", "gait_best.npz"), x=best[1], T=T, acc=acc, vx=vx, wz=wz, score=best[0], names=NAMES); print(dict(zip(NAMES, best[1].round(3))))
