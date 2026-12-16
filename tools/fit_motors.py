"""Find the motor settings that make the twin follow Ted's recorded targets the way the real Ted did.

    train/.venv/bin/python tools/fit_motors.py run-*.npy      # columns: t, gyro 3, up 3, cmd 3, q 10, qd 10, target 10, volt"""
import sys
import numpy as np, mujoco
from gait_check import J, XML

L = np.load(sys.argv[1]); t = L[:, 0]; q, tgt = L[:, 10:20], L[:, 30:40]
print("samples", len(L), "seconds %.1f" % (t[-1] - t[0]), "dt ms median %.1f p99 %.1f" % (np.median(np.diff(t)) * 1e3, np.percentile(np.diff(t), 99) * 1e3), "volt", L[:, -1].min(), L[:, -1].max())
s0 = 50; hp = lambda x: x - np.array([np.convolve(c, np.ones(51) / 51, "same") for c in x.T]).T   # remove slow drift and offsets
Q, TG = hp(q)[s0:-30], hp(tgt)[s0:-30]
print("target wobble (deg rms)", np.degrees(TG.std(0)).round(2)); print("joint  wobble (deg rms)", np.degrees(Q.std(0)).round(2))
m0 = mujoco.MjModel.from_xml_path(str(XML)); jid = [m0.joint(n).id for n in J]; qa, va = m0.jnt_qposadr[jid], m0.jnt_dofadr[jid]
bl = m0.jnt_qposadr[[m0.joint(n + "_backlash").id for n in J]]; G, B, D0, F0, A0 = m0.actuator_gainprm.copy(), m0.actuator_biasprm.copy(), m0.dof_damping.copy(), m0.dof_frictionloss.copy(), m0.dof_armature.copy()
d = mujoco.MjData(m0); bias = (q - tgt)[s0:].mean(0) * 0


def sim(kp, damp, loss, force, delay):
    m = m0; m.opt.timestep = .002; m.actuator_gainprm[:] = G; m.actuator_biasprm[:] = B
    m.actuator_gainprm[:, 0] *= kp; m.actuator_biasprm[:, 1] *= kp; m.dof_damping[va] = D0[va] * damp; m.dof_frictionloss[va] = F0[va] * loss
    m.actuator_forcerange[:] = [-force, force]
    mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:] = tgt[0]
    for _ in range(250): mujoco.mj_step(m, d)
    out = []; n = int(round(delay / 2)); buf = [tgt[0]] * (n + 1)
    for k in range(len(L)):
        out.append(d.qpos[qa] + d.qpos[bl])
        for _ in range(max(1, int(round((t[min(k + 1, len(L) - 1)] - t[k]) / .002)))):
            buf.append(tgt[k]); d.ctrl[:] = buf[-1 - n]; mujoco.mj_step(m, d)
    up = d.xmat[1][8]
    return np.array(out), up


def score(p):
    o, up = sim(*p)
    if up < .9: return 9., None
    o = hp(o)[s0:-30]; return np.sqrt(((o - Q) ** 2).mean() / (Q ** 2).mean()), o


def stats(o):      # how big and how late the joint follows its target, pooled over joints
    lags = range(0, 14); c = [np.sum(TG[:len(TG) - l] * o[l:]) / np.sqrt(np.sum(TG ** 2) * np.sum(o ** 2)) for l in lags]
    return "size %.2f of target, %d ms late, corr %.2f" % (o.std() / TG.std(), int(np.argmax(c)) * 20, max(c))


print("real Ted:     ", stats(Q)); base = (1, 1, 1, 3.5, 0); e, o = score(base); print("today's twin: ", stats(o), "error %.2f" % e, flush=True)
rng = np.random.default_rng(0); pop = []
for i in range(260):
    if i < 160: p = (np.exp(rng.uniform(np.log(.2), np.log(1.6))), np.exp(rng.uniform(np.log(.3), np.log(5))), np.exp(rng.uniform(np.log(.3), np.log(10))), rng.uniform(.6, 2.5), rng.uniform(0, 80))
    else:
        b = pop[rng.integers(0, 8)][1]; p = (b[0] * np.exp(rng.normal(0, .12)), b[1] * np.exp(rng.normal(0, .15)), b[2] * np.exp(rng.normal(0, .2)), np.clip(b[3] + rng.normal(0, .2), .5, 3), np.clip(b[4] + rng.normal(0, 8), 0, 100))
    e, o = score(p); pop.append((e, p)); pop.sort(key=lambda x: x[0])
print("best fits (stiffness x, damping x, friction x, max torque N m, delay ms):")
for e, p in pop[:8]: print("  error %.3f " % e, np.round(p, 2))
print("best twin:    ", stats(score(pop[0][1])[1]))
for name in ("kp", "damp", "loss", "force", "delay"):
    i = ["kp", "damp", "loss", "force", "delay"].index(name); v = [p[i] for e, p in pop if e < pop[0][0] * 1.03]; print(f"  {name}: {min(v):.2f} - {max(v):.2f} fit within 3% of the best")
