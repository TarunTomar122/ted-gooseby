"""Make the Happy Bounce (kind dance_v1) from animator keyframes. Simulation model only, nothing talks to Ted.

    train/.venv/bin/python reports/dance_1219/make_dance.py OUT.npz [D=12 T=1.4 ROLL=5 YAW=6.5 LAGR=.12 LAGY=.28 N=8 ...]

Three animation channels, each in eased (slow in / slow out) keyframes:
  bounce  torso height, mm (negative = down): rest, anticipation dip, pop, N bounces, settle with a small overshoot, rest
  roll    torso side tilt ('head wobble'), deg: half the bounce rate, peaks just after each top (the head draws a smile
          arc), lagging the bounce by LAGR s (overlap)
  yaw     torso twist, deg: follows the roll by a further LAGY s (follow-through); he looks the way he tilts
Every tick (20 ms) the torso pose is solved by inverse kinematics on the bare-sole twin: both feet keep their standing
place and stay flat (no ankle roll, so the legs stay upright and the knees take the height difference), the whole body's
centre of mass stays over the same spot front-to-back, torso pitch is free. The result is a table of joint offsets from
the standing crouch, plus the IMU's planned up vector for the balance reflexes in tools/dance.py."""
import sys, json
from pathlib import Path
import numpy as np, mujoco

B = Path(__file__).resolve().parents[2]
XML = B / "reports/sole_trial/bare.xml"
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
DT = .02
DEFAULT = np.radians([0, 0, -31.51, 63.03, -31.51, 0, 0, -31.51, 63.03, -31.51])


def ease(a, b, s):
    return a + (b - a) * (1 - np.cos(np.pi * np.clip(s, 0, 1))) / 2


def track(keys, t):
    """keys: [(time, value)], eased between neighbours (zero speed at every key)."""
    ts = np.array([k[0] for k in keys]); vs = np.array([k[1] for k in keys])
    out = np.empty_like(t)
    for n, x in enumerate(t):
        i = int(np.clip(np.searchsorted(ts, x, 'right') - 1, 0, len(ts) - 2))
        out[n] = ease(vs[i], vs[i + 1], (x - ts[i]) / (ts[i + 1] - ts[i]))
    return out


def smooth_env(t, a, b):
    s = np.clip((t - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def channels(o):
    D, T, N = o["D"], o["T"], int(o["N"])
    still, ant, pop = 1.0, o["ANT"], o["POP"]
    t_dip = still + ant                     # anticipation bottom
    t_pop = t_dip + pop                     # top of the pop = first top
    top = o["TOP"]
    keys = [(0., 0.), (still, 0.), (t_dip, o["ANTZ"]), (t_pop, o["POPZ"])]
    env = [.8] + [1.] * (N - 3) + [.8, .55]
    for n in range(N):
        keys += [(t_pop + (n + .5) * T, top - D * env[n]), (t_pop + (n + 1) * T, top * (1 if n < N - 1 else .5))]
    t_end = t_pop + N * T                   # last top
    keys += [(t_end + .55, -.28 * D), (t_end + 1.05, .05 * D), (t_end + 1.45, 0.), (t_end + 1.45 + o["REST"], 0.)]
    total = keys[-1][0]
    t = np.arange(int(round(total / DT))) * DT
    z = track(keys, t)
    # wobble: half the bounce rate; roll peaks LAGR after each top; yaw a further LAGY later. Envelopes ease in over the
    # first 1.5 bounces and out over the last 1.5 and the settle.
    er = smooth_env(t, t_pop, t_pop + 1.5 * T) * (1 - smooth_env(t, t_end - 1.5 * T, t_end + .9))
    ey = smooth_env(t, t_pop + .2, t_pop + 1.5 * T + .3) * (1 - smooth_env(t, t_end - 1.3 * T, t_end + 1.2))
    roll = o["ROLL"] * er * np.cos(np.pi * (t - t_pop - o["LAGR"]) / T)
    yaw = -o["YAW"] * ey * np.cos(np.pi * (t - t_pop - o["LAGR"] - o["LAGY"]) / T)
    lagged = np.interp(t - o["LAGN"], t, z)                 # nod: the head dips forward with each down-beat, a touch late
    nod = o["NOD"] * np.clip(-lagged / (D - top), 0, 1.2)
    comx = o["COMX"] * smooth_env(t, 0., still)            # centre of mass eased forward (mm) while the fade-in runs
    return t, z, roll, yaw, comx, nod, int(round(still / DT)), dict(keys=keys, t_pop=t_pop, t_end=t_end, total=total)


class IK:
    def __init__(self):
        self.m = m = mujoco.MjModel.from_xml_path(str(XML)); self.d = d = mujoco.MjData(m)
        jid = [m.joint(n).id for n in J]; self.qa, self.va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.dofs = np.r_[0:6, self.va]
        self.feet = [m.body("l_foot").id, m.body("r_foot").id]; self.tor = m.body("torso").id; self.imu = m.site("imu").id
        d.qpos[:] = 0; d.qpos[2] = .2; d.qpos[3] = 1; d.qpos[self.qa] = DEFAULT; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        self.q_ref = d.qpos.copy()
        self.foot_pos = [d.xpos[b].copy() for b in self.feet]; self.foot_quat = [d.xquat[b].copy() for b in self.feet]
        self.z0 = d.xpos[self.tor][2]; self.com0 = d.subtree_com[self.tor].copy()

    def rotvec(self, qt, qc):               # world-frame rotation from current qc to target qt
        qi = np.zeros(4); mujoco.mju_negQuat(qi, qc); e = np.zeros(4); mujoco.mju_mulQuat(e, qt, qi); v = np.zeros(3)
        mujoco.mju_quat2Vel(v, e, 1.); return v

    def solve(self, dz, roll, yaw, q=None, comx=0., pitch=0.):
        m, d = self.m, self.d
        d.qpos[:] = self.q_ref if q is None else q
        qt = np.zeros(4); ry = np.zeros(4); rr = np.zeros(4); rp = np.zeros(4); qa = np.zeros(4)
        mujoco.mju_axisAngle2Quat(ry, np.array([0, 0, 1.]), yaw); mujoco.mju_axisAngle2Quat(rr, np.array([1., 0, 0]), roll)
        mujoco.mju_axisAngle2Quat(rp, np.array([0, 1., 0]), pitch)
        mujoco.mju_mulQuat(qa, ry, rp); mujoco.mju_mulQuat(qt, qa, rr)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); jc = np.zeros((3, m.nv))
        W_FP, W_FR, W_Z, W_T, W_C, W_P = 1000., 57.3, 300., 20., 300., 2.        # 1 mm of foot = 1 deg of foot; torso softer
        for it in range(60):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            r, Jm = [], []
            for b, fp, fq in zip(self.feet, self.foot_pos, self.foot_quat):
                mujoco.mj_jacBody(m, d, jp, jr, b)
                r += list(W_FP * (fp - d.xpos[b])); Jm += list(W_FP * jp[:, self.dofs])
                r += list(W_FR * self.rotvec(fq, d.xquat[b])); Jm += list(W_FR * jr[:, self.dofs])
            mujoco.mj_jacBody(m, d, jp, jr, self.tor)
            e = self.rotvec(qt, d.xquat[self.tor])
            r += [W_Z * (self.z0 + dz - d.xpos[self.tor][2]), W_T * e[0], W_T * e[2], W_P * e[1]]
            Jm += [W_Z * jp[2, self.dofs], W_T * jr[0, self.dofs], W_T * jr[2, self.dofs], W_P * jr[1, self.dofs]]
            mujoco.mj_jacSubtreeCom(m, d, jc, self.tor)
            r += [W_C * (self.com0[0] + comx - d.subtree_com[self.tor][0])]; Jm += [W_C * jc[0, self.dofs]]
            r, Jm = np.array(r), np.array(Jm)
            dq = np.linalg.solve(Jm.T @ Jm + 1e-3 * np.eye(len(self.dofs)), Jm.T @ r)
            s = np.abs(dq).max()
            if s > .05: dq *= .05 / s
            v = np.zeros(m.nv); v[self.dofs] = dq; mujoco.mj_integratePos(m, d.qpos, v, 1.)
            if s < 1e-9: break
        mujoco.mj_kinematics(m, d)
        up = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0, 0, 1.])
        foot_err = max(max(np.linalg.norm(fp - d.xpos[b]) for b, fp in zip(self.feet, self.foot_pos)) * 1000,
                       0) , max(np.degrees(np.linalg.norm(self.rotvec(fq, d.xquat[b]))) for b, fq in zip(self.feet, self.foot_quat))
        return d.qpos[self.qa].copy(), up, foot_err, d.qpos.copy()


DEF = dict(TOP=-3., D=6., T=2.0, ROLL=4., YAW=3., LAGR=.12, LAGY=.28, N=6, ANT=.7, ANTZ=-5., POP=.5, POPZ=1., REST=2.,
           KAP=0., KDP=0., KAR=0., KDR=0., KLR=0., KLDR=0., LP=.3, DB=1.5, FBRATE=.3, COMX=0., NOD=0., LAGN=.1, FBMAX=.08, VMAX=3., FADE=1.)


def build(o):
    t, z, roll, yaw, comx, nod, loop_from, meta = channels(o)
    ik = IK(); q = None; rows, ups, worst = [], [], [0, 0]
    for zz, rr, yy, cx, nn in zip(z, roll, yaw, comx, nod):
        j, up, fe, q = ik.solve(zz / 1000, np.radians(rr), np.radians(yy), q, cx / 1000, np.radians(nn))
        rows.append(j - DEFAULT); ups.append(up); worst = [max(worst[0], fe[0]), max(worst[1], fe[1])]
    table = np.array(rows); ups = np.array(ups)
    ups = ups - ups[0] + np.array([0, 0, 1.])                    # planned change only; the rest pose's own up is the 'lean'
    return t, z, roll, yaw, table, ups, loop_from, meta, worst


def save(out, o, t, table, ups, loop_from):
    lo = np.radians([-23.7, -33.5, -111.4, -7.6, -52.2, -23.7, -23.5, -111.4, -7.6, -52.2])
    hi = np.radians([23.7, 23.5, 23.9, 82.6, 54.7, 23.7, 33.5, 23.9, 82.6, 54.7])
    np.savez(out, kind=np.array("dance_v1"), default=DEFAULT.astype(np.float32), lo=lo.astype(np.float32), hi=hi.astype(np.float32),
             table=table.astype(np.float32), plan_up=ups.astype(np.float32), loop_from=np.array(loop_from),
             gains=np.array([o["KAP"], o["KDP"], o["KAR"], o["KDR"], o["KLR"], o["KLDR"]], np.float32), fb_max=np.array(o["FBMAX"]), reflex=np.array([o["LP"], np.radians(o["DB"]), o["FBRATE"]]),
             dt=np.array(DT), vmax=np.array(o["VMAX"]), fade=np.array(o["FADE"]),
             design=np.array(json.dumps({k: float(v) for k, v in o.items()})))


if __name__ == "__main__":
    out = sys.argv[1]; o = dict(DEF); o.update({k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])})
    t, z, roll, yaw, table, ups, loop_from, meta, worst = build(o)
    save(out, o, t, table, ups, loop_from)
    deg = np.degrees(table)
    vel = np.abs(np.diff(table, axis=0)).max() / DT; acc = np.abs(np.diff(table, 2, axis=0)).max() / DT ** 2
    print(f"{out}: {len(t)} ticks ({t[-1] + DT:.1f} s), loop from {loop_from * DT:.1f} s; IK feet error {worst[0]:.3f} mm {worst[1]:.3f} deg")
    print("joint offset range deg (min/max):"); [print(f"  {n:12s} {deg[:, i].min():+6.1f} {deg[:, i].max():+6.1f}") for i, n in enumerate(J)]
    print(f"table peak speed {vel:.2f} rad/s, peak accel {acc:.1f} rad/s^2; planned torso tilt roll {np.degrees(np.arcsin(ups[:, 1])).min():+.1f}..{np.degrees(np.arcsin(ups[:, 1])).max():+.1f} pitch {np.degrees(np.arcsin(ups[:, 0])).min():+.1f}..{np.degrees(np.arcsin(ups[:, 0])).max():+.1f}")
