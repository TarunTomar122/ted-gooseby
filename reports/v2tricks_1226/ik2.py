"""V2's body for the V1 animation tools (reports/dance_1219/{emotes,wbik,make_dance}.py): same inverse kinematics, V2 model, upright V2 stand, V2 joint limits, box soles."""
import sys, itertools; from pathlib import Path; import numpy as np, mujoco
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "reports/dance_1219"))
import wbik
STAND = np.array([0, 0, -.45, .9, -.45] * 2, float); LO = np.radians([-20, -22, -100, -10, -55] * 2); HI = np.radians([20, 22, 15, 85, 57.5] * 2)
wbik.STAND[:] = STAND; wbik.LO[:] = LO; wbik.HI[:] = HI

class IK2(wbik.WBIK):
    def __init__(self, spare_deg=2., margin=.010):
        self.m = m = mujoco.MjModel.from_xml_path(str(R / "train/ted2/ted2.xml")); self.d = d = mujoco.MjData(m)
        jid = [m.joint(n).id for n in wbik.J]; self.qa = m.jnt_qposadr[jid]; self.va = m.jnt_dofadr[jid]; self.dofs = np.r_[0:6, self.va]
        self.feet = [m.body("l_foot").id, m.body("r_foot").id]; self.tor = m.body("torso").id; self.imu = m.site("imu").id
        self.lo, self.hi = LO + np.radians(spare_deg), HI - np.radians(spare_deg)
        d.qpos[:] = 0; d.qpos[2] = .2; d.qpos[3] = 1; d.qpos[self.qa] = STAND; self._fk()
        self.q_ref = d.qpos.copy(); self.z0 = d.xpos[self.tor][2]; self.com_stand = d.subtree_com[self.tor][:2].copy()
        self.foot_pos = [d.xpos[b].copy() for b in self.feet]; self.foot_quat = [d.xquat[b].copy() for b in self.feet]; pts, self.sole, self.pivot = [], [], []
        for n in ("l_foot_col", "r_foot_col"):
            g = m.geom(n).id; C = np.array(list(itertools.product((-1, 1), (-1, 1), (-1,)))) * m.geom_size[g]; S = d.geom_xpos[g] + C @ d.geom_xmat[g].reshape(3, 3).T
            pts += list(S[:, :2]); self.sole.append(S); self.pivot.append(np.array([S[:, 0].min(), S[:, 1].mean(), S[:, 2].min()]))
        self.poly = wbik.hull(np.array(pts)); self.nrm, self.off = self._halfplanes(self.poly); self.polys = [self.poly]
        for f in (0, 1):
            S = self.sole[f]; heel = S[S[:, 0] < S[:, 0].min() + .001][:, :2]; self.polys.append(wbik.hull(np.r_[self.sole[1 - f][:, :2], heel]))
        self.planes = [self._halfplanes(p) for p in self.polys]; self.margin = margin; self.centre = np.array([(self.poly[:, 0].min() + self.poly[:, 0].max()) / 2, 0.])

import emotes
emotes.STAND = STAND; emotes.LO, emotes.HI = LO, HI; emotes.WBIK = IK2
if __name__ == "__main__":
    ik = IK2(); print("sole box x", ik.poly[:, 0].min(), ik.poly[:, 0].max(), "stand CoM", ik.com_stand, "centre", ik.centre)
    for n in ("bow", "curious", "sad", "bounce", "toetaps"):
        try: print("\n".join(emotes.make(n, f"/tmp/{n}.npz")))
        except Exception as e: print(n, "FAILED", e)
