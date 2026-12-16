"""How well does a policy really walk? Foot height, speed, rocking and falls in the twin, with normal or Ted-like motors.

    train/.venv/bin/python tools/gait_check.py policies/walk_r4b/policy.npz [more.npz ...] [--full]

'lift' = how high the LOWEST corner of the swinging foot gets (median over steps, mm): 0 means he drags an edge.
'air'  = share of the time that a foot is fully off the floor (a clean walk is ~40-70 %)."""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import Policy

ROOT = Path(__file__).resolve().parent.parent
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
XML = ROOT / "sim" / "biped_backlash.xml"
MOTORS = dict(normal={}, ted=dict(force=1.7, kp=.8, delay=1, zero=3, imu=2, vmax=4.8))


def run(path, cmd=(.08, 0, 0), secs=8.0, seed=0, force=None, kp=1.0, damp=1.0, loss=1.0, delay=0, zero=0.0, imu=0.0, fric=None, vmax=None,
        settle=1.0, push=0.0, trace=False, acc=None, tv=None, film=None, slow=()):
    """acc, tv: the servo's own speed ramp (rad/s^2, rad/s) between the target it is sent and the one it follows.
    slow: joints (0-9) whose motor never got the 'full speed' message and still crawls in posing mode (15 Dec 2026)."""
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m); m.opt.timestep = .002
    P = Policy(path)
    jid = [m.joint(n).id for n in J]; qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    bl = m.jnt_qposadr[[m.joint(n + "_backlash").id for n in J]]
    m.actuator_gainprm[:, 0] *= kp; m.actuator_biasprm[:, 1] *= kp; m.dof_damping[va] *= damp; m.dof_frictionloss[va] *= loss
    if force: m.actuator_forcerange[:] = [-force, force]
    slow = list(slow)
    if slow:
        acc, tv = np.full(10, acc or 39.0), np.full(10, tv or 5.2); acc[slow], tv[slow] = 1.53, .23
    feet = [m.geom(n).id for n in ("l_foot_col", "r_foot_col")]
    if fric: m.geom_friction[feet, 0] = fric; m.geom_friction[m.geom("floor").id, 0] = fric
    if vmax: P.p["vmax"] = min(vmax, float(P.p["vmax"]))
    mujoco.mj_resetDataKeyframe(m, d, 0)
    off = np.radians(zero) * rng.uniform(-1, 1, 10); th = rng.uniform(0, 2 * np.pi)
    tilt = np.radians(imu) * np.array([np.cos(th), np.sin(th), 0])
    d.ctrl[:] = P.default - off
    for _ in range(250): mujoco.mj_step(m, d)
    corner = np.array([[i, j, -1] for i in (-1, 1) for j in (-1, 1)]) * m.geom_size[feet[0]]
    g0 = m.sensor_adr[m.sensor("gyro").id]
    sp, sv = P.default - off, np.zeros(10)
    vm = 5.2 if tv is None else tv
    hist, lo, hi, roll, pos, yaw, tq = [], [], [], [], [], [], []
    n0, n = int(settle / .02), int((settle + secs) / .02)
    for k in range(n):
        R = d.site("imu").xmat.reshape(3, 3)
        c = np.array(cmd if k >= n0 else (0, 0, 0), float)
        tgt = P.step(d.sensordata[g0:g0 + 3].copy(), R.T @ [0, 0, -1.] + tilt, c, d.qpos[qa] + d.qpos[bl] + off, d.qvel[va]).copy()
        hist = [tgt] + hist[:delay]; goal = hist[-1] - off; d.ctrl[:] = goal
        if push and k == n0 + 100:
            a = rng.uniform(0, 2 * np.pi); d.qvel[:2] += push * np.array([np.cos(a), np.sin(a)])
        for _ in range(10):
            if acc is not None:                                       # trapezoid ramp: speed that can still stop at the goal
                e = goal - sp; v = np.clip(np.sign(e) * np.minimum(np.sqrt(2 * acc * np.abs(e)), np.abs(e) / .002), -vm, vm)
                sv = np.clip(v, sv - acc * .002, sv + acc * .002); sp = sp + sv * .002; d.ctrl[:] = sp
            mujoco.mj_step(m, d)
        if film is not None: film.append(d.qpos.copy())
        if d.xmat[m.body("torso").id][8] < .7: return dict(fell=(k - n0) * .02)
        z = [(d.geom_xpos[f] + corner @ d.geom_xmat[f].reshape(3, 3).T)[:, 2] * 1000 for f in feet]
        lo.append([a.min() for a in z]); hi.append([a.max() for a in z])
        T = d.xmat[m.body("torso").id].reshape(3, 3); roll.append(np.degrees(np.arctan2(T[2, 1], T[2, 2])))
        yaw.append(np.arctan2(T[1, 0], T[0, 0])); pos.append(d.qpos[:2].copy()); tq.append(np.abs(d.actuator_force).max())
    a = n0 + 50                                           # skip the first second of walking
    lo, hi, roll, pos, yaw = np.array(lo)[a:], np.array(hi)[a:], np.array(roll)[a:], np.array(pos)[a:], np.unwrap(yaw)[a:]
    T = float(P.p["period"]); w = int(round(T / .02)); nw = len(lo) // w
    lift = np.median([lo[i * w:(i + 1) * w].max(0) for i in range(nw)], 0)
    d0 = pos[-1] - pos[0]; sec = len(pos) * .02; mid = yaw.mean()
    r = dict(fell=None, lift=lift, hi=np.median([hi[i * w:(i + 1) * w].max(0) for i in range(nw)], 0), air=(lo > 1.5).any(1).mean(),
             vx=(d0 @ [np.cos(mid), np.sin(mid)]) / sec, path=np.linalg.norm(d0) / sec, wz=(yaw[-1] - yaw[0]) / sec,
             rock=(np.percentile(roll, 97) - np.percentile(roll, 3)) / 2, tq=np.percentile(tq[a:], 99))
    if trace: r.update(lo=lo, hi=hi, roll_t=roll)
    return r


def summary(path, motors="normal", cmd=(.08, 0, 0), seeds=5, **kw):
    k = {**MOTORS[motors], **kw}
    R = [run(path, cmd, seed=s, **k) for s in range(seeds)]
    ok = [r for r in R if r["fell"] is None]
    if not ok: return f"fell {len(R)}/{len(R)}", -1, R
    M = lambda f: np.mean([np.mean(r[f]) for r in ok])
    return (f"ok {len(ok)}/{len(R)} lift L{np.mean([r['lift'][0] for r in ok]):5.1f} R{np.mean([r['lift'][1] for r in ok]):5.1f} mm  top {M('hi'):4.1f}  "
            f"air {100 * M('air'):3.0f}%  vx {M('vx'):+.3f}  wz {M('wz'):+.2f}  rock ±{M('rock'):4.1f}°  torque {M('tq'):.1f}"), M("lift"), R


if __name__ == "__main__":
    full = "--full" in sys.argv
    for p in [a for a in sys.argv[1:] if not a.startswith("--")]:
        n = Path(p).parent.name if Path(p).name == "policy.npz" else Path(p).stem
        for mot in MOTORS:
            for c in ([(.08, 0, 0), (-.06, 0, 0), (0, 0, .8), (0, 0, 0)] if full else [(.08, 0, 0)]):
                print(f"{n:24s} {mot:6s} cmd {c[0]:+.2f} {c[2]:+.1f} | {summary(p, mot, c)[0]}", flush=True)
