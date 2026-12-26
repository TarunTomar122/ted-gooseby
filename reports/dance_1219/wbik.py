"""Whole-body inverse geometry for Ted with both feet planted (19 Dec). Simulation model only (bare-sole twin kinematics).

    ik = WBIK(); q10, info = ik.solve(z=-.004, roll=0, pitch=.3, yaw=0, com=(.0084, 0))

Damped Gauss-Newton over the 6 torso DOF + 10 leg joints (the backlash joints stay 0), weighted least squares:
  feet      6D each, flat at their stance placement          (1 mm = 30, hard; 1 deg of sole tilt = 5: a turn of the torso needs a few tenths
  torso     height, roll, pitch, yaw targets                  (weights per call, None = free)
  CoM       ground point to a target (soft), and a hard inequality: inside the support polygon shrunk by `margin`
  posture   small pull toward the stand pose (tie-breaker)
  limits    every leg joint projected into [lo + spare, hi - spare] after each step (policy limits, spare 2 deg)
The ankle has no roll joint, so a leg's frontal-plane tilt is its sole's tilt: flat soles keep both legs upright in the
frontal plane, torso roll moves the hips over the feet and the knees take the height difference."""
from pathlib import Path
import numpy as np, mujoco

B = Path(__file__).resolve().parents[2]
XML = B / "reports/sole_trial/bare.xml"
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
STAND = np.radians([0, 0, -31.51, 63.03, -31.51, 0, 0, -31.51, 63.03, -31.51])
LO = np.radians([-23.7, -33.5, -111.4, -7.6, -52.2, -23.7, -23.5, -111.4, -7.6, -52.2])
HI = np.radians([23.7, 23.5, 23.9, 82.6, 54.7, 23.7, 33.5, 23.9, 82.6, 54.7])


def hull(p):
    p = sorted(map(tuple, p)); low, up = [], []
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    for q in p:
        while len(low) >= 2 and cross(low[-2], low[-1], q) <= 0: low.pop()
        low.append(q)
    for q in reversed(p):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0: up.pop()
        up.append(q)
    return np.array(low[:-1] + up[:-1])


class WBIK:
    def __init__(self, spare_deg=2., margin=.010):
        self.m = m = mujoco.MjModel.from_xml_path(str(XML)); self.d = d = mujoco.MjData(m)
        jid = [m.joint(n).id for n in J]; self.qa = m.jnt_qposadr[jid]; self.va = m.jnt_dofadr[jid]
        self.dofs = np.r_[0:6, self.va]
        self.feet = [m.body("l_foot").id, m.body("r_foot").id]; self.tor = m.body("torso").id; self.imu = m.site("imu").id
        self.lo, self.hi = LO + np.radians(spare_deg), HI - np.radians(spare_deg)
        d.qpos[:] = 0; d.qpos[2] = .2; d.qpos[3] = 1; d.qpos[self.qa] = STAND; self._fk()
        self.q_ref = d.qpos.copy(); self.z0 = d.xpos[self.tor][2]; self.com_stand = d.subtree_com[self.tor][:2].copy()
        self.foot_pos = [d.xpos[b].copy() for b in self.feet]; self.foot_quat = [d.xquat[b].copy() for b in self.feet]
        pts, self.sole, self.pivot = [], [], []
        for n in ("l_foot_col", "r_foot_col"):
            g = m.geom(n).id; C = m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]
            P = d.geom_xpos[g] + C @ d.geom_xmat[g].reshape(3, 3).T; S = P[P[:, 2] < P[:, 2].min() + .0005]
            pts += list(S[:, :2]); self.sole.append(S)
            self.pivot.append(np.array([S[:, 0].min(), S[:, 1].mean(), S[:, 2].min()]))   # the heel edge line runs along y through here
        self.poly = hull(np.array(pts))
        self.nrm, self.off = self._halfplanes(self.poly)                           # inside: nrm @ p <= off
        self.polys = [self.poly]                                                   # 1: left toe up (right sole + left heel line), 2: right toe up
        for f in (0, 1):
            S = self.sole[f]; heel = S[S[:, 0] < S[:, 0].min() + .001][:, :2]
            self.polys.append(hull(np.r_[self.sole[1 - f][:, :2], heel]))
        self.planes = [self._halfplanes(p_) for p_ in self.polys]
        self.margin = margin; self.centre = self.poly.mean(0)
        self.centre = np.array([(self.poly[:, 0].min() + self.poly[:, 0].max()) / 2, 0.])

    @staticmethod
    def _halfplanes(poly):
        e = np.roll(poly, -1, 0) - poly; nrm = np.c_[e[:, 1], -e[:, 0]]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        off = (nrm * poly).sum(1)
        if (nrm @ poly.mean(0) > off).any(): nrm, off = -nrm, -off                 # outward normals
        assert (nrm @ poly.mean(0) < off).all()
        return nrm, off

    def foot_target(self, f, th):
        """Foot f's body pose with its toe raised by th rad about its heel edge (the heel line stays on the floor)."""
        R = np.zeros(9); qr = np.zeros(4); mujoco.mju_axisAngle2Quat(qr, np.array([0, 1., 0]), -th); mujoco.mju_quat2Mat(R, qr)
        c = self.pivot[f]; p = c + R.reshape(3, 3) @ (self.foot_pos[f] - c); qq = np.zeros(4); mujoco.mju_mulQuat(qq, qr, self.foot_quat[f])
        return p, qq

    def _fk(self):
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def com_margin(self, c):
        return float((self.off - self.nrm @ c).min())                           # distance inside the polygon (m)

    @staticmethod
    def rotvec(qt, qc):
        qi = np.zeros(4); mujoco.mju_negQuat(qi, qc); e = np.zeros(4); mujoco.mju_mulQuat(e, qt, qi); v = np.zeros(3)
        mujoco.mju_quat2Vel(v, e, 1.); return v

    def solve(self, z=0., roll=0., pitch=0., yaw=0., com=None, w=None, q=None, iters=80, tap=(0., 0.)):
        """z: torso height change (m); roll/pitch/yaw (rad); com: wanted CoM ground point (m) or None.
        w: weights dict (z, roll, pitch, yaw, com, post); None entries leave that target free.
        tap: (left, right) toe-up angles (rad) about each sole's heel edge; while one is up, the CoM must stay inside the
        other full sole plus that foot's heel line (shrunk by the margin). Returns (q10, info)."""
        W = dict(z=300., roll=20., pitch=20., yaw=20., com=300., post=.05); W.update(w or {})
        m, d = self.m, self.d
        d.qpos[:] = self.q_ref if q is None else q
        qt, a, b_, c_ = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(a, np.array([0, 0, 1.]), yaw); mujoco.mju_axisAngle2Quat(b_, np.array([0, 1., 0]), pitch)
        mujoco.mju_axisAngle2Quat(c_, np.array([1., 0, 0]), roll); t1 = np.zeros(4); mujoco.mju_mulQuat(t1, a, b_); mujoco.mju_mulQuat(qt, t1, c_)
        jp, jr, jc = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        nd = len(self.dofs)
        targets = [self.foot_target(f, tap[f]) if tap[f] else (self.foot_pos[f], self.foot_quat[f]) for f in (0, 1)]
        up_ = [f for f in (0, 1) if tap[f] > 1e-4]
        assert len(up_) < 2, "only one toe at a time"
        nrm_, off_ = self.planes[1 + up_[0]] if up_ else (self.nrm, self.off)
        for it in range(iters):
            self._fk(); r, Jm = [], []
            for bd, (fp, fq) in zip(self.feet, targets):
                mujoco.mj_jacBody(m, d, jp, jr, bd)
                r += list(30000 * (fp - d.xpos[bd])); Jm += list(30000 * jp[:, self.dofs])
                r += list(300 * self.rotvec(fq, d.xquat[bd])); Jm += list(300 * jr[:, self.dofs])
            mujoco.mj_jacBody(m, d, jp, jr, self.tor); e = self.rotvec(qt, d.xquat[self.tor])
            if W['z']: r.append(W['z'] * (self.z0 + z - d.xpos[self.tor][2])); Jm.append(W['z'] * jp[2, self.dofs])
            for k, ax in (('roll', 0), ('pitch', 1), ('yaw', 2)):
                if W[k]: r.append(W[k] * e[ax]); Jm.append(W[k] * jr[ax, self.dofs])
            mujoco.mj_jacSubtreeCom(m, d, jc, self.tor); cg = d.subtree_com[self.tor][:2]
            if com is not None and W['com']:
                r += list(W['com'] * (np.asarray(com) - cg)); Jm += list(W['com'] * jc[:2, self.dofs])
            viol = off_ - self.margin - nrm_ @ cg                           # < 0: outside the shrunk polygon
            for i in np.where(viol < 0)[0]:
                r.append(3000 * viol[i]); Jm.append(3000 * (self.nrm[i] @ jc[:2, self.dofs]))
            if W['post']:
                r += list(W['post'] * (STAND - d.qpos[self.qa])); Jm += list(W['post'] * np.eye(nd)[6:])
            r, Jm = np.array(r), np.array(Jm)
            cur = d.qpos[self.qa]; free = np.ones(nd, bool)
            for _ in range(3):                                                        # active set: joints at a limit that would go past it are held
                A = Jm[:, free]; dq = np.zeros(nd); dq[free] = np.linalg.solve(A.T @ A + 1e-4 * np.eye(free.sum()), A.T @ r)
                out = ((cur <= self.lo + 1e-9) & (dq[6:] < 0)) | ((cur >= self.hi - 1e-9) & (dq[6:] > 0))
                if not out.any(): break
                free[6:][out] = False
            s = np.abs(dq).max()
            if s > .05: dq *= .05 / s
            v = np.zeros(m.nv); v[self.dofs] = dq; mujoco.mj_integratePos(m, d.qpos, v, 1.)
            d.qpos[self.qa] = np.clip(d.qpos[self.qa], self.lo, self.hi)
            if s < 1e-10: break
        self._fk()
        up = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0, 0, 1.])
        tor = self.rotvec(d.xquat[self.tor], np.array([1., 0, 0, 0]))
        cg = d.subtree_com[self.tor][:2]
        info = dict(up=up, com=cg.copy(), com_margin=float((off_ - nrm_ @ cg).min()),
                    foot_mm=max(np.linalg.norm(fp - d.xpos[bd]) for bd, (fp, fq) in zip(self.feet, targets)) * 1000,
                    foot_deg=max(np.degrees(np.linalg.norm(self.rotvec(fq, d.xquat[bd]))) for bd, (fp, fq) in zip(self.feet, targets)),
                    limit_deg=float(np.degrees(np.minimum(d.qpos[self.qa] - (self.lo - np.radians(2)), (self.hi + np.radians(2)) - d.qpos[self.qa])).min()),
                    torso=tor, z=d.xpos[self.tor][2] - self.z0, qpos=d.qpos.copy())
        return d.qpos[self.qa].copy(), info


if __name__ == "__main__":
    ik = WBIK(); print("polygon x", ik.poly[:, 0].min().round(4), ik.poly[:, 0].max().round(4), "y", ik.poly[:, 1].min().round(4), ik.poly[:, 1].max().round(4),
                       "centre", ik.centre.round(4), "stand CoM", ik.com_stand.round(4), "margin mm", round(1000 * ik.com_margin(ik.com_stand), 1))
    for kw in (dict(), dict(z=-.01), dict(pitch=np.radians(22), com=ik.centre, w=dict(z=5.)), dict(roll=np.radians(4)), dict(yaw=np.radians(-15), com=ik.centre),
               dict(z=-.03, pitch=np.radians(12), roll=np.radians(3), com=ik.centre, w=dict(z=100.))):
        q, i = ik.solve(**kw)
        print({k: (round(float(np.degrees(v)), 2) if k in ('roll', 'pitch', 'yaw') else (round(1000 * v, 1) if k == 'z' else '')) for k, v in kw.items() if k not in ('com', 'w')},
              "dq", np.degrees(q - STAND).round(1), f"feet {i['foot_mm']:.3f}mm {i['foot_deg']:.3f}deg com {1000 * i['com'].round(4)} margin {1000 * i['com_margin']:.1f}mm limit {i['limit_deg']:.1f}deg torso {np.degrees(i['torso']).round(1)} z {1000 * i['z']:.1f}")
