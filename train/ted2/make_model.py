"""ted2.xml: V2's sim/biped.xml with explicit inertials instead of meshes, and only the two sole boxes touching the floor (fast MJX walking model)."""
import xml.etree.ElementTree as ET, mujoco as mj, numpy as np
S = str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/cad/ted_v2/microduck_v2_closed/sim/biped.xml"
m = mj.MjModel.from_xml_path(S); T = ET.parse(S); r = T.getroot()
for tag in ("asset", "visual"):
    for e in r.findall(tag): r.remove(e)
f = lambda v: " ".join("%.8g" % x for x in v)
for b in r.iter("body"):
    i = m.body(b.get("name")).id
    for g in list(b.findall("geom")):
        if (g.get("name") or "") not in ("l_foot_col", "r_foot_col"): b.remove(g)
        else: g.set("contype", "1"); g.set("conaffinity", "0"); g.set("condim", "4")
    e = ET.Element("inertial", pos=f(m.body_ipos[i]), quat=f(m.body_iquat[i]), mass="%.8g" % m.body_mass[i], diaginertia=f(m.body_inertia[i]))
    b.insert(1 if b.find("freejoint") is not None else 0, e)
for g in r.iter("geom"):
    g.attrib.pop("material", None)
o = r.find("option"); o.set("timestep", "0.004"); o.set("iterations", "5"); o.set("ls_iterations", "8")
T.write("ted2.xml")
n = mj.MjModel.from_xml_path("ted2.xml"); print(n.nq, n.nv, n.ngeom, n.body_mass.sum(), m.body_mass.sum(), abs(n.body_inertia - m.body_inertia).max(), n.nkey)
d = mj.MjData(n); mj.mj_resetDataKeyframe(n, d, 0); mj.mj_forward(n, d); print("com", d.subtree_com[1], "feet", d.site("l_foot_site").xpos, d.site("r_foot_site").xpos)
for a in (.35, .45, .55):
    d.qpos[7:] = [0, 0, -a, 2 * a, -a] * 2; mj.mj_forward(n, d); print(a, "com-foot x %.4f" % (d.subtree_com[1][0] - d.site("l_foot_site").xpos[0]), "height", d.qpos[2] - d.site("l_foot_site").xpos[2])
