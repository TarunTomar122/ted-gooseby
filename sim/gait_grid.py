"""Grid of periodic example walks for the walking policy (stage 2 of RESEARCH-walk-policy-2026-11-24.md).

One gait per command (vx, vy, yaw rate). Each gait is one stride (two steps, left then right) tabulated at N phase
samples: joint angles and speeds, torso pose and velocity, which feet are down. The policy env reads the table for its
command and phase and is rewarded for copying it.

Why whole-body IK. The leg has no ankle roll, so a foot is flat only when its hip roll cancels the torso roll. With
both feet flat the torso can neither slide sideways nor roll; with one foot flat the torso can only roll about that
hip. So all sideways weight shift has to come from rolling the torso over the stance hip. (The first version of this
file kept the torso level and slid it sideways; that silently rolled the feet onto their edges by up to 16 deg.)

How a gait is made (no physics):
  * the body moves at the commanded velocity; each foot lands where the body will be at the middle of that foot's
    stance, at the stance-width offset, so the walk is symmetric and steady from the first sample;
  * a periodic linear-inverted-pendulum CoM path is planned with its ZMP at the stance foot centre in single
    support, sliding between feet in double support;
  * whole-body IK (torso free in 6 DOF + 10 joints): feet that are down are fully flat (hard), the swing foot
    follows a jerk-free arc and stays level as far as it can, the torso keeps its height, pitch and heading
    (soft), and the whole-robot CoM is pulled toward the plan (soft). Torso roll is free: that is the sway.
  * the knee stays above KNEE_MIN so it cannot flip through straight.

2026-11-24 sweep (crouch 0.55, 0.225 s steps, 20 mm lift): with the CoM weight at 1.0 the torso rocks +-21 deg and the
open-loop replay reaches 100-125% of the labelled speed forward, backward and turning; at 0.3 it rocks +-13 deg,
reaches ~60% and does not turn. The cart-table ZMP is outside the feet in single support for every flat-footed
gait: this robot walks by rocking over the foot edge, so the replay is the gate that counts. Crouch 0.35 left the
leg too straight (IK knee flips); sideways steps are dropped (stance width is fixed while the feet are flat).

Checks, per gait: ZMP of the achieved CoM inside the feet that are down (margin, mm); stance feet flat; knee never
backwards; IK error; peak joint speed vs the servo's ~5 rad/s; open-loop physics replay (no fall, speed reached).

    ../.venv/bin/python gait_grid.py [crouch=0.55 ts=0.225 lift=0.02 ds=0.33]          # full grid
    ../.venv/bin/python gait_grid.py sweep [...]                                        # a few gaits only
"""
import sys
import itertools
import numpy as np
import mujoco
from scipy.spatial import ConvexHull

import os
XML = os.environ.get("BIPED_XML", "biped.xml")   # variants: e.g. narrower legs for the wobble study
OUT = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("out=")), "gait_grid.npz")
ARGS = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:] if "=" in a and not a.startswith("out="))}
TS = ARGS.get("ts", 0.225)       # time per step (s); stride period 2*TS
DS = ARGS.get("ds", 1 / 3)       # fraction of each step with both feet down
LIFT = ARGS.get("lift", 0.02)    # swing foot lift (m)
ZMP_IN = ARGS.get("zmp_in", 0.0)  # planned single-support ZMP this far inward of the foot centre (m)
W_COM = ARGS.get("w_com", 1.0)   # weight of the CoM-follows-plan task (0.3: too little rocking, swing foot scuffs)
CROUCH = ARGS.get("crouch", 0.55)  # default pose: hip -a, knee 2a, ankle -a
KNEE_MIN = np.radians(5)
N = 64                           # phase samples per stride (stored table)
M = 128                          # samples per stride for planning and IK
G = 9.81
DXS = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04]       # body advance per step (m)
DYS = [0.0]                      # sideways per step (m): none; flat feet cannot change the stance width (see top)
DTHS = list(np.round(np.linspace(-0.3, 0.3, 7), 3))           # turn per step (rad)

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
ACT_J = [m.actuator_trnid[i, 0] for i in range(m.nu)]
NAMES = [m.joint(j).name for j in ACT_J]
QA = np.array([m.jnt_qposadr[j] for j in ACT_J])
DA = np.array([m.jnt_dofadr[j] for j in ACT_J])
LEG = {s: [i for i, n in enumerate(NAMES) if n.startswith(s + "_")] for s in "lr"}
SITE = {s: m.site(f"{s}_foot_site").id for s in "lr"}
FOOT = {s: m.body(f"{s}_foot").id for s in "lr"}
LO, HI = m.jnt_range[ACT_J, 0].copy(), m.jnt_range[ACT_J, 1].copy()
KNEE = [NAMES.index("l_knee"), NAMES.index("r_knee")]
LO_IK = LO.copy(); LO_IK[KNEE] = KNEE_MIN
FL, FW = (2 * m.geom_size[m.geom("l_foot_col").id][:2])
FCX = m.geom_pos[m.geom("l_foot_col").id][0] - m.site_pos[SITE["l"]][0]


def rot2(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def home():
    q = m.qpos0.copy()
    for s in "lr":
        q[QA[LEG[s]]] = [0, 0, -CROUCH, 2 * CROUCH, -CROUCH]
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    q[2] -= min(d.site_xpos[SITE[s]][2] for s in "lr")
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    return q, {s: d.site_xpos[SITE[s]].copy() for s in "lr"}, d.subtree_com[1].copy()


Q0, FEET0, COM0 = home()
Z0 = Q0[2]
OFF = {s: FEET0[s][:2] - Q0[:2] for s in "lr"}
OMEGA = np.sqrt(G / COM0[2])


def smooth(x):                       # 0..1 -> 0..1, zero speed and acceleration at both ends (minimum jerk)
    x = np.clip(x, 0, 1)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


def bump(x):                         # 0 at the ends, 1 in the middle, zero speed and acceleration at the ends
    x = np.clip(x, 0, 1)
    return 64 * x ** 3 * (1 - x) ** 3


def wbik(feet, com_xy, iters=40):
    """Whole-body IK at one instant, warm-started from d.qpos. feet[s] = (pos3, yaw, down). Path frame.
    Returns (worst foot position error, worst stance-foot tilt in rad)."""
    nv = m.nv
    jp_, jr = np.zeros((3, nv)), np.zeros((3, nv))
    jc = np.zeros((3, nv))
    jtp, jtr = np.zeros((3, nv)), np.zeros((3, nv))
    post = np.zeros((m.nu, nv)); post[np.arange(m.nu), DA] = 1
    q_home = Q0[QA]
    for it in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        rows, errs = [], []
        worst_p, worst_tilt = 0.0, 0.0
        for s in "lr":
            pos, yaw, down, sw = feet[s]
            ep = pos - d.site_xpos[SITE[s]]
            R = d.xmat[FOOT[s]].reshape(3, 3)
            fx = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            er = 0.5 * np.cross(R[:, 0], fx) + 0.5 * np.cross(R[:, 2], [0, 0, 1])     # world frame
            mujoco.mj_jacSite(m, d, jp_, jr, SITE[s])
            erl, jrl = R.T @ er, R.T @ jr                                              # foot frame: roll, pitch, yaw
            w_rot = np.array([10.0 - 9.7 * bump(sw), 10.0, 10.0])        # swing foot may roll mid-swing; smooth blend
            rows += [10.0 * jp_, w_rot[:, None] * jrl]; errs += [10.0 * ep, w_rot * erl]
            worst_p = max(worst_p, np.abs(ep).max())
            if down:
                worst_tilt = max(worst_tilt, np.arccos(np.clip(R[2, 2], -1, 1)))
        mujoco.mj_jacSubtreeCom(m, d, jc, 1)
        ec = np.r_[com_xy - d.subtree_com[1][:2]]
        rows.append(W_COM * jc[:2]); errs.append(W_COM * ec)
        mujoco.mj_jacBody(m, d, jtp, jtr, 1)
        Rt = d.xmat[1].reshape(3, 3)
        et = np.cross(Rt[:, 0], [1.0, 0.0, 0.0])            # torso forward axis level and along the path: pitch + yaw
        rows += [1.0 * jtr[1:3], 1.0 * jtp[2:3]]; errs += [1.0 * et[1:3], 1.0 * np.array([Z0 - d.qpos[2]])]
        rows.append(0.02 * post); errs.append(0.02 * (q_home - d.qpos[QA]))
        J, e = np.vstack(rows), np.concatenate(errs)
        dq = np.linalg.solve(J.T @ J + 1e-5 * np.eye(nv), J.T @ e)
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
        d.qpos[QA] = np.clip(d.qpos[QA], LO_IK, HI)
        if np.abs(dq).max() < 1e-7:
            break
    return worst_p, worst_tilt


class Gait:
    def __init__(self, dx, dy, dth, zmp_in=ZMP_IN):
        self.vx, self.vy, self.wz = dx / TS, dy / TS, dth / TS
        self.zmp_in = zmp_in

    def path(self, t):
        """Sway-free body position and heading at time t (exact integral of a constant body-frame velocity)."""
        th = self.wz * t
        if abs(self.wz) < 1e-9:
            return np.array([self.vx * t, self.vy * t]), th
        s, c = np.sin(th), np.cos(th)
        return np.array([(self.vx * s + self.vy * (c - 1)) / self.wz, (self.vx * (1 - c) + self.vy * s) / self.wz]), th

    def foothold(self, s, j):
        """Where foot s stands after step j (the foot swung at step j is l for even j, r for odd)."""
        p, th = self.path((j + 1.5) * TS)
        return np.r_[p + rot2(th) @ OFF[s], 0.0], th

    def feet(self, t):
        """World position, yaw, 'down' flag and swing fraction of each foot at time t."""
        i = int(np.floor(t / TS))
        out = {}
        for s, par in (("l", 0), ("r", 1)):
            j = i if i % 2 == par else i - 1
            if j == i:
                sw = np.clip((t / TS - i - DS / 2) / (1 - DS), 0, 1)
                (a, ya), (b, yb) = self.foothold(s, j - 2), self.foothold(s, j)
                k = smooth(sw)
                pos = a + (b - a) * k
                if 0 < sw < 1:
                    pos[2] = LIFT * bump(sw)
                out[s] = (pos, ya + (yb - ya) * k, not (0 < sw < 1), sw)
            else:
                pos, ya = self.foothold(s, j)
                out[s] = (pos, ya, True, 0.0)
        return out

    def local_feet(self, t):
        """Feet in the path frame (origin and heading of the sway-free body path at t)."""
        p0, th = self.path(t)
        R = rot2(th)
        return {s: (np.r_[R.T @ (pos[:2] - p0), pos[2]], ya - th, dn, sw) for s, (pos, ya, dn, sw) in self.feet(t).items()}

    def plan_com(self):
        """Periodic LIPM CoM (path frame) with its ZMP at the stance foot centre in single support, sliding linearly
        between the feet in double support. Solved per Fourier harmonic."""
        ts = np.arange(M) / M * 2 * TS
        z = np.zeros((M, 2))
        for i, t in enumerate(ts):
            lf = self.local_feet(t)
            ctr = {s: lf[s][0][:2] + FCX * np.array([np.cos(lf[s][1]), np.sin(lf[s][1])])
                   - np.array([0, (1 if s == "l" else -1) * self.zmp_in]) for s in "lr"}
            if lf["l"][2] and lf["r"][2]:
                k = int(np.floor(t / TS + 0.5))
                new = "r" if k % 2 == 0 else "l"                  # step k swings l (even k), weight goes to r
                old = "l" if new == "r" else "r"
                frac = np.clip((t - (k - DS / 2) * TS) / (DS * TS), 0, 1)
                z[i] = (1 - frac) * ctr[old] + frac * ctr[new]
            else:
                z[i] = ctr["l"] if lf["l"][2] else ctr["r"]
        Z = np.fft.rfft(z, axis=0)
        w = 2 * np.pi * np.fft.rfftfreq(M, d=2 * TS / M)
        self.com_plan = np.fft.irfft(Z * (OMEGA ** 2 / (OMEGA ** 2 + w ** 2))[:, None], n=M, axis=0)
        self.zmp_plan = z
        return self.com_plan

    def solve(self, n=N):
        self.plan_com()
        ts = np.arange(M) / M * 2 * TS
        d.qpos[:] = Q0
        for rep in range(2):                                   # second pass starts warm (periodic)
            qs, base, com, cont, feet_rec, worst_p, worst_tilt = [], [], [], [], [], 0.0, 0.0
            for i, t in enumerate(ts):
                lf = self.local_feet(t)
                ep, tilt = wbik(lf, self.com_plan[i])
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                qs.append(d.qpos[QA].copy()); base.append(d.qpos[:7].copy()); com.append(d.subtree_com[1].copy())
                cont.append([lf["l"][2], lf["r"][2]]); feet_rec.append(self.feet(t))
                worst_p, worst_tilt = max(worst_p, ep), max(worst_tilt, tilt)
        self.ts_f, self.q_f, self.base_f, self.com_f = ts, np.array(qs), np.array(base), np.array(com)
        self.cont_f, self.feet_f, self.ik_err, self.tilt = np.array(cont, float), feet_rec, worst_p, worst_tilt
        self.com_err = np.abs(self.com_f[:, :2] - self.com_plan).max()
        dt = ts[1] - ts[0]
        qd = (np.roll(self.q_f, -1, 0) - np.roll(self.q_f, 1, 0)) / (2 * dt)
        self.peak_qd = np.abs(qd).max()
        # torso roll (deg) over the stride, for the report
        self.roll = np.degrees([np.arctan2(2 * (b[3] * b[4] + b[5] * b[6]), 1 - 2 * (b[4] ** 2 + b[5] ** 2)) for b in self.base_f])
        # base velocity in the body frame: world motion of the torso = path motion + motion in the path frame
        lin, ang, linh = [], [], []
        for i, t in enumerate(ts):
            ip, im = (i + 1) % M, (i - 1) % M
            pw = []
            for k, tt in ((ip, t + dt), (im, t - dt)):
                p0, th = self.path(tt)
                pw.append(np.r_[p0 + rot2(th) @ self.base_f[k][:2], self.base_f[k][2]])
            vw = (pw[0] - pw[1]) / (2 * dt)
            p0, th = self.path(t)
            Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, self.base_f[i][3:7]); Rb = Rb.reshape(3, 3)
            Rw = np.eye(3); Rw[:2, :2] = rot2(th)
            lin.append((Rw @ Rb).T @ vw); linh.append(np.r_[rot2(th).T @ vw[:2], vw[2]])
            qa_, qb_ = self.base_f[ip][3:7], self.base_f[im][3:7]
            w = np.zeros(3); mujoco.mju_subQuat(w, qa_, qb_); w /= 2 * dt
            ang.append(w + Rb.T @ np.array([0, 0, self.wz]))
        sel = np.arange(n) * (M // n)
        self.ts, self.q, self.qd, self.contact = ts[sel], self.q_f[sel], qd[sel], self.cont_f[sel]
        self.base, self.lin, self.ang = self.base_f[sel], np.array(lin)[sel], np.array(ang)[sel]
        self.linh = np.array(linh)[sel]                       # heading frame (yaw only), what commands are in
        return self

    def zmp(self):
        """ZMP of the achieved whole-robot CoM (cart-table, world frame) and its signed margin to the support area
        (m, + = inside)."""
        dt = self.ts_f[1] - self.ts_f[0]
        cw = []
        for kk in range(-1, M + 1):
            p0, th = self.path(kk * dt)
            cw.append(p0 + rot2(th) @ self.com_f[kk % M][:2])
        cw = np.array(cw)
        acc = (cw[2:] - 2 * cw[1:-1] + cw[:-2]) / dt ** 2
        zmp = cw[1:-1] - COM0[2] / G * acc
        margins = []
        for i, ft in enumerate(self.feet_f):
            pts = []
            for s in "lr":
                pos, ya, down, _ = ft[s]
                if not down:
                    continue
                c, sn = np.cos(ya), np.sin(ya)
                ctr = pos[:2] + FCX * np.array([c, sn])
                for u, v in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    pts.append(ctr + [c * u * FL / 2 - sn * v * FW / 2, sn * u * FL / 2 + c * v * FW / 2])
            hull = ConvexHull(np.array(pts))
            margins.append(-np.max(hull.equations[:, :2] @ zmp[i] + hull.equations[:, 2]))
        self.zmp_w, self.margin = zmp, np.array(margins)
        return self.margin.min()

    def replay(self, mr, dr, secs=3.0):
        """Open-loop physics replay on model mr. Returns (fell, achieved [vx, vy, wz] over the last 2 s)."""
        qa = np.array([mr.jnt_qposadr[mr.actuator_trnid[i, 0]] for i in range(mr.nu)])
        va = np.array([mr.jnt_dofadr[mr.actuator_trnid[i, 0]] for i in range(mr.nu)])
        mujoco.mj_resetData(mr, dr)
        dr.qpos[0:7] = self.base[0]; dr.qpos[2] += 0.001
        dr.qpos[qa] = self.q[0]
        dr.qvel[0:3] = self.lin[0]; dr.qvel[3:6] = self.ang[0]; dr.qvel[va] = self.qd[0]
        dr.ctrl[:] = self.q[0]
        mujoco.mj_forward(mr, dr)
        T = 2 * TS
        rec, fell = [], False
        for k in range(int(secs / mr.opt.timestep)):
            t = k * mr.opt.timestep
            ph = (t % T) / T * len(self.ts)
            i0 = int(ph) % len(self.ts); a = ph - int(ph)
            dr.ctrl[:] = (1 - a) * self.q[i0] + a * self.q[(i0 + 1) % len(self.ts)]
            mujoco.mj_step(mr, dr)
            if dr.xmat[1][8] < np.cos(np.radians(45)) or dr.qpos[2] < 0.6 * Z0:
                fell = True; break
            if t >= secs - 2.0 and k % 10 == 0:
                rec.append((t, dr.qpos[0], dr.qpos[1], np.arctan2(dr.xmat[1][3], dr.xmat[1][0])))
        if fell or len(rec) < 2:
            return True, np.zeros(3)
        r = np.array(rec)
        th = np.unwrap(r[:, 3])
        dt = r[-1, 0] - r[0, 0]
        thm = th.mean()
        body = rot2(thm).T @ (r[-1, 1:3] - r[0, 1:3]) / dt
        return False, np.r_[body, (th[-1] - th[0]) / dt]


def check(g, achieved, fell):
    lab = np.array([g.vx, g.vy, g.wz])
    return (not fell) and all(abs(l) < 1e-9 or (a / l) >= 0.5 for a, l in zip(achieved, lab))


def line(g, mz, fell, ach, extra=""):
    return (f"dx {g.vx*TS:+.2f} dy {g.vy*TS:+.2f} dth {g.wz*TS:+.2f} | IK {g.ik_err*1000:5.2f} mm  stance tilt "
            f"{np.degrees(g.tilt):4.1f} deg  CoM off-plan {g.com_err*1000:4.1f} mm  roll +-{np.ptp(g.roll)/2:4.1f} deg  "
            f"peak qd {g.peak_qd:4.1f}  ZMP {mz*1000:6.1f} mm  replay {'FELL' if fell else 'ok  '} vx {ach[0]:+.3f}/{g.vx:+.3f} "
            f"vy {ach[1]:+.3f}/{g.vy:+.3f} wz {ach[2]:+.2f}/{g.wz:+.2f}{extra}")


def sweep():
    mr = mujoco.MjModel.from_xml_path(XML); dr = mujoco.MjData(mr)
    print(f"crouch {CROUCH} ts {TS} ds {DS:.2f} lift {LIFT} zmp_in {ZMP_IN} w_com {W_COM}")
    for dx, dy, dth in [(0, 0, 0), (0.02, 0, 0), (0.04, 0, 0), (-0.03, 0, 0), (0, 0, 0.1), (0, 0, 0.2), (0, 0, 0.3), (0.03, 0, 0.2)]:
        g = Gait(dx, dy, dth).solve()
        mz = g.zmp()
        fell, ach = g.replay(mr, dr)
        print(line(g, mz, fell, ach), flush=True)


def main():
    mr = mujoco.MjModel.from_xml_path(XML); dr = mujoco.MjData(mr)
    shape = (len(DXS), len(DYS), len(DTHS))
    T = {k: np.zeros(shape + s) for k, s in dict(joint_pos=(N, m.nu), joint_vel=(N, m.nu), base_pose=(N, 7),
                                                 base_linvel=(N, 3), base_linvel_heading=(N, 3), base_angvel=(N, 3), contacts=(N, 2),
                                                 label_vel=(3,), replay_vel=(3,)).items()}
    S = {k: np.zeros(shape) for k in ("zmp_margin", "ik_err", "stance_tilt", "peak_qd", "roll_amp", "fell", "knee_ok", "keep")}
    lines = []
    for ix, iy, it in itertools.product(*map(range, shape)):
        g = Gait(DXS[ix], DYS[iy], DTHS[it]).solve()
        mz = g.zmp()
        fell, ach = g.replay(mr, dr)
        idx = (ix, iy, it)
        for k, v in dict(joint_pos=g.q, joint_vel=g.qd, base_pose=g.base, base_linvel=g.lin, base_linvel_heading=g.linh, base_angvel=g.ang,
                         contacts=g.contact, label_vel=[g.vx, g.vy, g.wz], replay_vel=ach).items():
            T[k][idx] = v
        kn = g.q[:, KNEE].min() >= 0
        keep = kn and g.ik_err < 2e-3 and g.tilt < np.radians(1) and check(g, ach, fell)
        for k, v in dict(zmp_margin=mz, ik_err=g.ik_err, stance_tilt=g.tilt, peak_qd=g.peak_qd, roll_amp=np.ptp(g.roll) / 2,
                         fell=fell, knee_ok=kn, keep=keep).items():
            S[k][idx] = v
        lines.append(line(g, mz, fell, ach, "  KEEP" if keep else "  drop"))
        print(lines[-1], flush=True)
    np.savez(OUT, dxs=DXS, dys=DYS, dths=DTHS, step_time=TS, period=2 * TS, ds=DS, lift=LIFT,
             crouch=CROUCH, w_com=W_COM, joints=NAMES, **T, **S)
    keep = S["keep"].astype(bool)
    summ = (f"crouch {CROUCH} ts {TS} ds {DS:.2f} lift {LIFT} w_com {W_COM}: {keep.sum()}/{keep.size} kept (IK < 2 mm, "
            f"stance feet flat, knee forward, replay no fall and >= half the labelled speed) | replay no fall "
            f"{int(np.sum(S['fell'] == 0))} | ZMP inside (cart-table) {int(np.sum(S['zmp_margin'] > 0))} | "
            f"peak qd median {np.median(S['peak_qd']):.1f} max {S['peak_qd'].max():.1f} rad/s")
    print(summ)
    open(OUT.replace(".npz", "_report.txt"), "w").write(summ + "\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    sweep() if "sweep" in sys.argv[1:] else main()
