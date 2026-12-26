"""ted2_getup.xml: like ted2.xml, plus small balls at the outermost points of every printed part (torso, hips, thighs, shins, feet) so he can lie and roll on the floor.
Also writes getup_bank.npz: ~6000 poses of Ted lying on the floor (dropped at random, settled) from the CPU simulator."""
import xml.etree.ElementTree as ET, itertools, mujoco as mj, numpy as np
S = str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/cad/ted_v2/microduck_v2_closed/sim/biped.xml"
m = mj.MjModel.from_xml_path(S); T = ET.parse("ted2.xml"); r = T.getroot(); RAD = .003
want = dict(torso=26, l_hip_roll_link=16, r_hip_roll_link=16, l_thigh=16, r_thigh=16, l_shin=14, r_shin=14, l_foot=8, r_foot=8, l_hip_yaw_link=6, r_hip_yaw_link=6)
dirs = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], float); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True); g = np.random.default_rng(0); more = g.normal(size=(400, 3)); more /= np.linalg.norm(more, axis=1, keepdims=True)
def cloud(b):
    P = []
    for i in range(m.ngeom):
        if m.geom_bodyid[i] != b or m.geom_group[i] == 3: continue
        R = np.zeros(9); mj.mju_quat2Mat(R, m.geom_quat[i]); R = R.reshape(3, 3)
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[i]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else: v = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[i]
        P.append(v @ R.T + m.geom_pos[i])
    return np.concatenate(P)
n = 0
for b in r.iter("body"):
    k = want[b.get("name")]
    if not k: continue
    P = cloud(m.body(b.get("name")).id); D = np.r_[dirs, more]; sup = (P @ D.T).max(0); pts = []
    # greedily add the vertex that most reduces the worst gap between the real outline and the balls' outline
    cur = np.full(len(D), -9.)
    if "foot" in b.get("name"):
        c = m.geom(b.get("name") + "_col"); q = np.array(list(itertools.product((-1, 1), repeat=3))) * c.size + c.pos; cur = np.maximum(cur, (q @ D.T).max(0))
    for _ in range(k):
        j = np.argmax(sup - cur); v = P[np.argmax(P @ D[j])]; pts.append(v); cur = np.maximum(cur, v @ D.T)
    print(b.get("name"), len(pts), "worst gap %.1f mm, mean %.1f mm" % (1000 * (sup - cur).max(), 1000 * (sup - cur).mean()))
    c = P.mean(0)
    for v in pts:
        u = (c - v) / np.linalg.norm(c - v); p = v + u * RAD * 1.2; n += 1
        b.append(ET.Element("geom", name=f"ball{n}", type="sphere", size="%.4f" % RAD, pos=" ".join("%.5f" % x for x in p), mass="0", contype="1", conaffinity="0", condim="3", friction="0.4 0.005 0.0001"))
cu = r.find("custom"); cu = ET.SubElement(r, "custom") if cu is None else cu; [cu.remove(e) for e in list(cu) if e.get("name") == "max_contact_points"]; ET.SubElement(cu, "numeric", name="max_contact_points", data="24")      # only the closest 24 touch points are worked out
T.write("ted2_getup.xml"); m2 = mj.MjModel.from_xml_path("ted2_getup.xml"); print("balls", n, "mass", m2.body_mass.sum())
# a bank of lying poses
m2.opt.timestep = .002; kp = 27.; m2.actuator_gainprm[:, 0] = kp; m2.actuator_biasprm[:, 1] = -kp; m2.actuator_forcerange[:] = [-2.2, 2.2]; m2.geom_friction[m2.geom("floor").id, 0] = .01
lo, hi = m2.jnt_range[1:, 0], m2.jnt_range[1:, 1]; de = np.array([0, 0, -.45, .9, -.45] * 2); Q = []; F = []
for s in range(6000):
    g = np.random.default_rng(s); d = mj.MjData(m2); mix = g.uniform(0, 1) ** 1.5; q = de + mix * (g.uniform(lo, hi) - de)
    if g.random() < .5: q[5:] = q[:5] * [-1, -1, 1, 1, 1] + g.normal(0, .08, 5)
    q = np.clip(q, lo + .02, hi - .02); w = g.normal(size=4)
    if g.random() < .35: a = g.uniform(0, 2 * np.pi); t = np.pi / 2; ax = np.array([np.cos(a), np.sin(a), 0]); w = np.r_[np.cos(t / 2), np.sin(t / 2) * ax]
    d.qpos[3:7] = w / np.linalg.norm(w); d.qpos[7:] = q; d.qpos[2] = 1; mj.mj_forward(m2, d); low = min((d.geom_xpos[i, 2] - (RAD if m2.geom_type[i] == 2 else np.abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m2.geom_size[i])) for i in range(1, m2.ngeom)); d.qpos[2] -= low - .002
    d.ctrl[:] = q
    for _ in range(900): mj.mj_step(m2, d)
    if np.isfinite(d.qpos).all() and abs(d.qvel).max() < 1.: Q.append(d.qpos.copy()); F.append(d.xmat[1].reshape(3, 3)[2].copy())
Q = np.array(Q); F = np.array(F); Q[:, :2] = 0; np.savez("getup_bank.npz", q=Q.astype(np.float32)); print(len(Q), "front %.2f back %.2f left %.2f right %.2f up %.2f down %.2f" % tuple((F @ v > .75).mean() for v in ([-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1])))
