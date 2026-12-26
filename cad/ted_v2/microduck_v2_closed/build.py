"""Build Ted V2 (MicroDuck legs): CAD parts -> STL/STEP, and the MuJoCo twin the same way cad/export_sim.py builds V1.

Run from anywhere with the biped .venv (build123d + mujoco):
    ../../../.venv/bin/python build.py
Writes
    stl/<part>_left|right.stl    parts in assembly position (world, mm, legs straight): input for the checkers
    print/<part>_left|right.step/.stl   parts turned to their print orientation, on the bed (z = 0)
    sim/biped.xml, sim/biped_backlash.xml, sim/meshes/   the twin, same names as sim/biped.xml
    parts.json                   volumes, masses, print orientation
Nothing outside this folder is written.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from build123d import Plane, Pos, Rot, export_step, export_stl, mirror

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design as V  # noqa: E402
from design import B  # noqa: E402

STL, PRINT, SIM = HERE / "stl", HERE / "print", HERE / "sim"
MESH = SIM / "meshes"
for p in (STL, PRINT, MESH):
    p.mkdir(parents=True, exist_ok=True)
PLA = 1.24e-3 * 0.75          # g / mm3, as cad/export_sim.py
TPU = 1.2e-3 * 0.5
SERVO_G = 55.0

LEG_PARTS = {  # name -> (builder, MuJoCo link key, material)
    "hip_yaw_bracket": (V.part_hip_yaw, "yaw", PLA),
    "hip_cover": (V.part_hip_cover, "yaw", PLA),
    "hip_roll_bracket": (V.part_hip_roll, "roll", PLA),
    "thigh": (V.part_thigh, "pitch", PLA),
    "thigh_cover": (V.part_thigh_cover, "pitch", PLA),
    "shin": (V.part_shin, "knee", PLA),
    "foot": (V.part_foot, "ankle", PLA),
    "sole_tpu": (V.part_sole, "sole", TPU),
}
# print orientation (rotation applied before dropping on the bed), chosen in printability.py from the six axis-aligned options
PRINT_ROT = {"hip_yaw_bracket": (180, 0, 0), "hip_cover": (0, 90, 0), "hip_roll_bracket": (-90, 0, 0), "thigh": (0, 0, 0), "thigh_cover": (-90, 0, 0), "shin": (0, -90, 0),
             "foot": (0, 0, 0), "sole_tpu": (180, 0, 0), "torso_base": (0, 0, 0), "electronics_deck": (0, 0, 0),
             "torso_shell": (180, 0, 0), "face_panel": (0, 90, 0)}


HEAD_PARTS = ("torso_shell", "face_panel")   # head v12 geometry (cad/head_v10/build_head_v12.py)


def stl_check(path, vol):
    m = trimesh.load(path)
    if any(path.name.startswith(h) for h in HEAD_PARTS) and not m.is_watertight:
        n = len(trimesh.grouping.group_rows(m.edges_sorted, require_count=1))
        print(f"  note: {path.name} has {n} open mesh edges ; the STEP file is the clean solid")
        assert m.body_count == 1, path
        return m
    assert m.is_volume and m.body_count == 1, path
    assert abs(m.volume / vol - 1) < 0.01, (path, m.volume, vol)
    return m


def export_checked(s, path, vol):
    """STL export with a mesher fallback: OCC's mesher can leave a few open edges at one tolerance (19 Dec, long foot
    heel corner at 0.02/0.1); retry finer, then coarser, and keep the first watertight single-body mesh."""
    for tol, ang in ((0.02, 0.1), (0.015, 0.08), (0.01, 0.05), (0.03, 0.15)):
        export_stl(s, str(path), tolerance=tol, angular_tolerance=ang)
        try:
            return stl_check(path, vol)
        except AssertionError:
            continue
    return stl_check(path, vol)


def mirror_rot(rot):
    """Print rotation for the mirrored (right) part: M R M with M = mirror in y, i.e. negate the x and z angles, so the
    right part lands on the mirror image of the left part's bed face."""
    return (-rot[0], rot[1], -rot[2])


def to_bed(shape, rot):
    s = Rot(*rot) * shape
    bb = s.bounding_box()
    return Pos(-bb.center().X, -bb.center().Y, -bb.min.Z) * s


def build_parts():
    info = {}
    shapes = {}
    for name, (fn, link, rho) in LEG_PARTS.items():
        left = fn()
        assert left.is_valid and len(left.solids()) == 1, name
        right = mirror(left, Plane.XZ)
        shapes[name] = (left, right)
        info[name] = dict(volume_mm3=round(left.volume, 1), mass_g=round(left.volume * rho, 2), link=link)
    tshift = Pos(*V.TORSO_SHIFT)
    for name, fn in (("torso_base", V.part_torso_base), ("electronics_deck", V.part_deck), ("torso_shell", V.part_head_shell),
                     ("face_panel", V.part_face_panel)):
        s = tshift * fn()
        assert s.is_valid and len(s.solids()) == 1, name
        if name in ("torso_base", "electronics_deck"):
            export_step(s, str(STL / f"{name}.step"))      # world frame: check_head.py checks these exact solids
        shapes[name] = (s, None)
        info[name] = dict(volume_mm3=round(s.volume, 1), mass_g=round(s.volume * PLA, 2), link="torso")
    for name, (l, r) in shapes.items():
        for side, s in (("left", l), ("right", r)):
            if s is None:
                continue
            stem = f"{name}_{side}" if r is not None else name
            export_checked(s, STL / f"{stem}.stl", s.volume)
            if name in HEAD_PARTS:
                continue                                  # the head ships from cad/head_v10 (v12_shell.stl, v12_panel.stl)
            flat = to_bed(s, PRINT_ROT[name] if side == "left" or r is None else mirror_rot(PRINT_ROT[name]))
            export_step(flat, str(PRINT / f"{stem}.step"))
            m = export_checked(flat, PRINT / f"{stem}.stl", s.volume)
            assert abs(m.bounds[0, 2]) < 1e-3
        print("built", name, info[name], flush=True)
    return shapes, info


# ------------------------------------------------------------------ MuJoCo twin
case, band, horns, sockets = B.servo_solid()
SERVO_SHAPE = case + horns
ASSETS = []
COLOR = {"glass": "0.05 0.06 0.08 1", "glow": "0.55 0.85 1.0 1", "pcb": "0.10 0.25 0.55 1", "pcbg": "0.12 0.35 0.20 1",
         "metal": "0.70 0.71 0.72 1", "flex": "0.80 0.50 0.15 1", "wire": "0.85 0.20 0.20 1",
         "printed": "0.91 0.90 0.87 1", "new": "0.30 0.62 0.70 1", "servo": "0.16 0.16 0.17 1", "dark": "0.11 0.11 0.12 1",
         "elec": "0.20 0.35 0.25 1", "sole": "0.18 0.18 0.19 1"}


def servo_world(mid, ax, lg):
    ax, lg = np.array(ax, float), np.array(lg, float)
    origin = np.array(mid, float) + B.CASE_FACE * ax
    from build123d import Location
    return Location(Plane(origin=tuple(origin), x_dir=tuple(lg), z_dir=tuple(ax))) * SERVO_SHAPE


def write_mesh(name, shape, offset):
    s = Pos(-offset[0], -offset[1], -offset[2]) * shape
    export_stl(s, str(MESH / f"{name}.stl"), tolerance=0.08, angular_tolerance=0.25)
    return f"{name}.stl"


def geom(name, shape, offset, mass_g, color):
    f = write_mesh(name, shape, offset)
    ASSETS.append(f'<mesh name="{name}" file="{f}" scale="0.001 0.001 0.001"/>')
    return f'<geom type="mesh" mesh="{name}" mass="{mass_g / 1000:.5f}" rgba="{COLOR[color]}" class="vis"/>', mass_g


def mjcf(shapes, backlash=False):
    ASSETS.clear()
    total = 0.0
    ZT = V.Z_YH
    t0 = np.array([0, 0, ZT])
    tshift = Pos(*V.TORSO_SHIFT)
    body = []
    torso_parts = [("torso_base", shapes["torso_base"][0], "printed"), ("torso_shell", shapes["torso_shell"][0], "printed"),
                   ("deck", shapes["electronics_deck"][0], "printed"), ("tether_fin", tshift * B.part_tether(), "printed"),
                   ("face_panel", shapes["face_panel"][0], "dark")]
    # head v12 modules (cad/head_v10/build_head_v12.py): grams from the listings
    H = V.head()
    for nm, col, grams in (("oled_glass", "glass", 2.0), ("oled_glow", "glow", 0.01), ("oled_pcb", "pcb", 3.0), ("cam_body", "dark", 1.5),
                           ("cam_lens", "glass", 0.01), ("xiao", "pcbg", 3.5), ("xiao_parts", "metal", 3.0)):
        torso_parts.append((f"head_{nm}", tshift * H[nm], col, grams))
    for item in torso_parts:
        nm, shp, col = item[:3]
        g, m = geom(nm, shp, t0, item[3] if len(item) > 3 else shp.volume * PLA, col)
        body.append(g)
        total += m
    s = servo_world(*V.servo_pose("yaw"))
    for side, shp in (("l", s), ("r", mirror(s, Plane.XZ))):
        g, m = geom(f"{side}_yaw_servo", shp, t0, SERVO_G, "servo")
        body.append(g)
        total += m
    grams = {"2S Li-ion": 96, "Raspberry Pi": 11, "Waveshare": 12 + 25, "buck": 5, "BNO085": 3, "power switch": 3}
    for name, c, sz, _col, kind in V.electronics():
        if kind != "part" or "VL53L7CX" in name:      # head v12: the XIAO camera replaces the depth sensor
            continue
        mg = next((g for k, g in grams.items() if k.lower() in name.lower()), 0)
        c = np.array(c) + np.array(V.TORSO_SHIFT)
        body.append(f'<geom type="box" size="{sz[0] / 2000:.4f} {sz[1] / 2000:.4f} {sz[2] / 2000:.4f}" '
                    f'pos="{c[0] / 1000:.4f} {c[1] / 1000:.4f} {(c[2] - ZT) / 1000:.4f}" mass="{mg / 1000:.4f}" '
                    f'rgba="{COLOR["elec"]}" class="vis"/>')
        total += mg
    x0, x1, hw = B.TORSO["x0"] - V.XS, B.TORSO["x1"] - V.XS, B.TORSO["half_w"]
    torso_col = (f'<geom name="torso_col" type="box" size="{(x1 - x0) / 2000:.4f} {hw / 1000:.4f} {B.TORSO["h"] / 2000:.4f}" '
                 f'pos="{(x0 + x1) / 2000:.4f} 0 {(B.Z_TORSO0 - 2.5 + B.TORSO["h"] / 2 - ZT) / 1000:.4f}" class="col"/>')

    def leg(side):
        sgn = 1 if side == "l" else -1
        mir = (lambda s: mirror(s, Plane.XZ)) if side == "r" else (lambda s: s)
        P = {k: np.array(V.JOINT_PT[k], float) * [1, sgn, 1] for k in V.JOINT_PT}
        P["yaw"] = np.array([0, sgn * V.Y, ZT])
        out, mass = {}, 0.0
        holds = {"yaw": "roll", "roll": "pitch", "pitch": "knee", "knee": "ankle", "ankle": None}
        for name, (fn, link, rho) in LEG_PARTS.items():
            shp = shapes[name][0 if side == "l" else 1]
            key = "ankle" if link == "sole" else link
            extra = name.endswith("_cover")
            g, m = geom(f"{side}_{name}" if extra else f"{side}_{link}", shp, P[key], shp.volume * rho, "sole" if link == "sole" else "new")
            items = [g]
            mass += m
            sv = None if extra else holds.get(link)
            if sv:
                g2, m2 = geom(f"{side}_{sv}_servo", mir(servo_world(*V.servo_pose(sv))), P[key], SERVO_G, "servo")
                items.append(g2)
                mass += m2
            out[key] = out.get(key, []) + items
        f = lambda v: " ".join(f"{x:.5f}" for x in v)
        rel = lambda a, b: (P[a] - P[b]) / 1000

        def rng(j):
            lo, hi = V.LIMITS[j]
            if side == "r" and j in ("hip_yaw", "hip_roll"):
                lo, hi = -hi, -lo
            return f'range="{np.radians(lo):.4f} {np.radians(hi):.4f}"'

        BL = (lambda j, ax: f'<joint name="{side}_{j}_backlash" axis="{ax}" class="backlash"/>') if backlash else (lambda j, ax: "")
        # rocker sole, taken from the CAD sole (design.sole_xy / sole_rocker): flat box under the ankle (+-F), rounded side
        # rims (the 2 mm bottom round) and transverse capsules on the toe and heel arcs out to the tips, 1.5 mm apart
        sx0, sx1, sy0, sy1, rc = V.sole_xy()
        xc, L, F, U, R = V.sole_rocker()
        fx, fy = xc, sgn * ((sy0 + sy1) / 2 - V.YL)      # sole centre relative to the ankle axis
        r = V.SOLE_BOT_R
        hw = (sy1 - sy0) / 2
        zb = lambda u: 0.0 if abs(u) <= F else R - np.sqrt(R * R - (abs(u) - F) ** 2)
        hw_plan = lambda u: hw - (rc - np.sqrt(max(rc ** 2 - (abs(u) - (L - rc)) ** 2, 0.0)) if abs(u) > L - rc else 0.0)
        flat = U <= 0                                     # flat sole: box out to where the plan corner starts
        if flat:                                          # flat sole: ONE box over the whole flat area (bottom round r excluded).
            F, U = L - r, r                               # Coplanar edge capsules only added redundant contacts: with the
            zb = lambda u: 0.0                            # 2-iteration solver the robot crept 13.5 mm standing (19 Dec fix)
        hx, hy = F, hw - r
        CC = 'class="col" contype="3" conaffinity="2" friction="0.4 0.02 0.002"'
        foot_col = (f'<geom name="{side}_foot_col" type="box" size="{hx / 1000:.4f} {hy / 1000:.4f} {U / 2000:.4f}" '
                    f'pos="{fx / 1000:.4f} {fy / 1000:.4f} {(U / 2 - V.Z_A) / 1000:.4f}" {CC}/>')
        edges = []
        zs = (r - V.Z_A) / 1000
        for k, yy in enumerate(() if flat else (fy - hy, fy + hy)):
            edges.append(f'<geom name="{side}_sole_edge{k}" type="capsule" size="{r / 1000:.4f}" '
                         f'fromto="{(fx - hx) / 1000:.4f} {yy / 1000:.4f} {zs:.4f} {(fx + hx) / 1000:.4f} {yy / 1000:.4f} {zs:.4f}" {CC}/>')
        k = 2
        for sgn_u in (() if flat else (-1, 1)):
            for u in np.r_[np.arange(F + 1.5, L - r, 1.5), L - r]:
                uu = sgn_u * u
                h = hw_plan(u) - r
                z = (zb(u) + r - V.Z_A) / 1000
                edges.append(f'<geom name="{side}_sole_edge{k}" type="capsule" size="{r / 1000:.4f}" '
                             f'fromto="{(fx + uu) / 1000:.4f} {(fy - h) / 1000:.4f} {z:.4f} {(fx + uu) / 1000:.4f} {(fy + h) / 1000:.4f} {z:.4f}" {CC}/>')
                k += 1
        shin_col = f'<geom name="{side}_shin_col" type="capsule" size="0.012" fromto="0 0 0 0 0 {(V.Z_A - V.Z_K) / 1000:.4f}" class="col"/>'
        thigh_col = f'<geom name="{side}_thigh_col" type="capsule" size="0.014" fromto="0 0 0 0 0 {(V.Z_K - V.Z_P) / 1000:.4f}" class="col"/>'
        J = "\n          "
        xml = f"""
      <body name="{side}_hip_yaw_link" pos="{f(P['yaw'] / 1000 - np.array([0, 0, ZT / 1000]))}">
        <joint name="{side}_hip_yaw" axis="0 0 1" {rng('hip_yaw')} class="sts3215"/>{BL("hip_yaw", "0 0 1")}
        {J.join(out['yaw'])}
        <body name="{side}_hip_roll_link" pos="{f(rel('roll', 'yaw'))}">
          <joint name="{side}_hip_roll" axis="1 0 0" {rng('hip_roll')} class="sts3215"/>{BL("hip_roll", "1 0 0")}
          {J.join(out['roll'])}
          <body name="{side}_thigh" pos="{f(rel('pitch', 'roll'))}">
            <joint name="{side}_hip_pitch" axis="0 1 0" {rng('hip_pitch')} class="sts3215"/>{BL("hip_pitch", "0 1 0")}
            {J.join(out['pitch'])}
            {thigh_col}
            <body name="{side}_shin" pos="{f(rel('knee', 'pitch'))}">
              <joint name="{side}_knee" axis="0 1 0" {rng('knee')} class="sts3215"/>{BL("knee", "0 1 0")}
              {J.join(out['knee'])}
              {shin_col}
              <body name="{side}_foot" pos="{f(rel('ankle', 'knee'))}">
                <joint name="{side}_ankle" axis="0 1 0" {rng('ankle')} class="sts3215"/>{BL("ankle", "0 1 0")}
                {J.join(out['ankle'])}
                {foot_col}
                {J.join(edges)}
                <site name="{side}_foot_site" pos="{fx / 1000:.4f} {fy / 1000:.4f} {-V.Z_A / 1000:.4f}"/>
              </body>
            </body>
          </body>
        </body>
      </body>"""
        return xml, mass

    legs = ""
    for side in "lr":
        x, m = leg(side)
        legs += x
        total += m
    act = "".join(f'    <position name="{s}_{j}" joint="{s}_{j}" class="sts3215" inheritrange="1"/>\n'
                  for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
    imu_z = (B.Z_TORSO0 + 37 - ZT) / 1000
    xml = f"""<mujoco model="ted_v2_microduck_closed_legs">
  <!-- Generated by cad/ted_v2/microduck_v2_closed/build.py from the V2 CAD. Same joint, actuator, site and sensor names as
       sim/biped.xml (cad/export_sim.py), so the training code can load it. Do not edit by hand. -->
  <compiler angle="radian" meshdir="meshes"/>
  <!-- solver 10:10 (v2walk_1219 twin fix, 19 Dec): 2 iterations "taught impossible falls" on V1, and at 4:8 randomised bodies
       (joint zeros +-3 deg) still crept up to 44 mm in 10 s standing; from 6 iterations up creep is <= 2 mm at the same cost -->
  <option timestep="0.002" integrator="implicitfast" iterations="10" ls_iterations="10">
    <flag eulerdamp="disable"/>
  </option>
  <visual>
    <global azimuth="150" elevation="-12" offwidth="1600" offheight="1200"/>
    <headlight diffuse=".5 .5 .5" ambient=".4 .4 .4" specular=".05 .05 .05"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1=".95 .95 .94" rgb2=".95 .95 .94" width="32" height="32"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".88 .88 .87" rgb2=".83 .83 .82" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="12 12" reflectance="0"/>
{chr(10).join('    ' + a for a in ASSETS)}
  </asset>
  <default>
    <default class="sts3215">
      <joint damping="0.62" frictionloss="0.052" armature="0.026"/>
      <position kp="17.0" kv="0" forcerange="-3.5 3.5"/>
    </default>
    <default class="backlash">
      <joint damping="0.01" frictionloss="0" armature="0.01" limited="true" range="-0.008727 0.008727"/>
    </default>
    <default class="vis"><geom contype="0" conaffinity="0" group="2"/></default>
    <default class="col"><geom contype="1" conaffinity="0" group="3" mass="0" rgba=".9 .3 .3 .4"/></default>
  </default>
  <worldbody>
    <light pos="0.4 0.3 1.5" dir="-0.3 -0.2 -1" directional="true" diffuse=".55 .55 .55" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 .01" material="grid" contype="0" conaffinity="1" friction="0.8 0.02 0.002"/>
    <body name="torso" pos="0 0 {ZT / 1000:.4f}">
      <freejoint name="root"/>
      <site name="imu" pos="0.0 0 {imu_z:.4f}"/>
      {chr(10).join('      ' + g for g in body)}
      {torso_col}
      {legs}
    </body>
  </worldbody>
  <actuator>
{act}  </actuator>
  <sensor>
    <gyro site="imu" name="gyro"/>
    <accelerometer site="imu" name="accelerometer"/>
    <velocimeter site="imu" name="local_linvel"/>
    <framezaxis objtype="site" objname="imu" name="upvector"/>
    <framequat objtype="site" objname="imu" name="orientation"/>
    <framepos objtype="site" objname="imu" name="position"/>
    <framelinvel objtype="site" objname="imu" name="global_linvel"/>
    <frameangvel objtype="site" objname="imu" name="global_angvel"/>
    <framepos objtype="site" objname="l_foot_site" name="l_foot_pos"/>
    <framepos objtype="site" objname="r_foot_site" name="r_foot_pos"/>
    <framelinvel objtype="site" objname="l_foot_site" name="l_foot_global_linvel"/>
    <framelinvel objtype="site" objname="r_foot_site" name="r_foot_global_linvel"/>
  </sensor>
  <keyframe>
    <key name="home" qpos="HOME_QPOS"/>
  </keyframe>
</mujoco>
"""
    out = SIM / ("biped_backlash.xml" if backlash else "biped.xml")
    out.write_text(xml.replace("HOME_QPOS", home_qpos(xml)))
    print(f"wrote {out}, CAD mass {total:.0f} g", flush=True)
    return total


CROUCH = 0.55   # V1 home: hip pitch -a, knee 2a, ankle -a


def home_qpos(xml):
    import mujoco
    tmp = SIM / "_home_tmp.xml"
    tmp.write_text(xml.replace("HOME_QPOS", ""))
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    for s in "lr":
        for j, v in (("hip_pitch", -CROUCH), ("knee", 2 * CROUCH), ("ankle", -CROUCH)):
            q[m.jnt_qposadr[m.joint(f"{s}_{j}").id]] = v
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    q[2] -= min(d.site_xpos[m.site(f"{s}_foot_site").id][2] for s in "lr")
    return " ".join(f"{v:.5f}" for v in q)


if __name__ == "__main__":
    shapes, info = build_parts()
    tot = mjcf(shapes, False)
    mjcf(shapes, True)
    info["_total_cad_mass_g"] = round(tot, 1)
    info["_print_rotation_deg"] = PRINT_ROT
    (HERE / "parts.json").write_text(json.dumps(info, indent=1) + "\n")
