"""Turn the CAD assembly into a MuJoCo model: ../sim/biped.xml with meshes in ../sim/meshes/.

Each printed part and servo becomes a mesh geom in the body it moves with, with its own mass, so MuJoCo
works out the inertia from the real shapes. Collisions use simple boxes (feet, torso) against the floor only.

Masses: PLA 1.24 g/cm3 x 0.75 fill (2 walls + 15 % infill on mostly thin parts), STS3215 55 g,
2S 3000 mAh Li-ion 96 g, Pi Zero 2 W 11 g, driver board 12 g, buck 5 g, IMU 3 g, switch 3 g, wiring 25 g.
Servo values: BAM "m1" identification of the STS3215 at firmware P = 30 (Open Duck's final numbers, 2026-11-24 walk
research). Writes two files: biped.xml (plain) and biped_backlash.xml (each leg joint gets a +-0.5 deg backlash hinge,
the model the walking policy trains on). Solver: Open Duck's MJX setup (5 line search) but 2 iterations, since 1
iteration let the backlash model creep 43 mm in 5 s of standing (2 iterations: 4.7 mm settle, then still).
"""
from pathlib import Path
import numpy as np
from build123d import Pos, mirror, Plane, Location
import build_cad as B

SIM = Path(__file__).resolve().parent.parent / "sim"
MESH = SIM / "meshes"
MESH.mkdir(parents=True, exist_ok=True)
PLA = 1.24e-3 * 0.75          # g per mm3
SERVO_G = 55.0

# Joint limits in degrees for the LEFT leg (the right leg mirrors yaw and roll). From check_fit.py on the fit-v3 CAD
# (2026-11-24 leg v2: roll +30/-90, pitch +32.5/-120, knee +90/-120, ankle +62.5/-60 incl. the knee servo), 5 deg kept
# back for the 2.5 deg sample gaps and cable slack. Yaw and inward roll are capped well inside the CAD range because
# the legs would hit each other first; knee hyperextension is capped at -10 (the leg is meant to bend one way).
# Sign: +pitch / +knee swing the foot backwards, +roll moves the left foot outwards.
LIMITS = dict(hip_yaw=(-25, 25), hip_roll=(-35, 25), hip_pitch=(-115, 27.5), knee=(-10, 85), ankle=(-55, 57.5))   # check_fit minus 5; yaw 25: hip brackets meet toe-out at 27.5

case, band, horns, sockets = B.servo_solid()
servo_shape = case + horns


def servo_world(mid, ax, lg):
    ax, lg = np.array(ax, float), np.array(lg, float)
    origin = np.array(mid, float) + B.CASE_FACE * ax
    return Location(Plane(origin=tuple(origin), x_dir=tuple(lg), z_dir=tuple(ax))) * servo_shape


def write_mesh(name, shape, offset):
    """Export shape (mm, world) shifted so `offset` (the body origin) becomes 0; returns the mesh file name."""
    s = Pos(-offset[0], -offset[1], -offset[2]) * shape
    v, t = B.tess(s, 0.15)
    tris = v[t]
    with open(MESH / f"{name}.stl", "wb") as f:
        f.write(b"\0" * 80)
        f.write(np.uint32(len(tris)).tobytes())
        for tri in tris:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0]); n = n / (np.linalg.norm(n) + 1e-12)
            f.write(np.concatenate([n, tri.ravel()]).astype(np.float32).tobytes()); f.write(b"\0\0")
    return f"{name}.stl"


ASSETS, COLOR = [], {"printed": "0.91 0.90 0.87 1", "servo": "0.16 0.16 0.17 1", "dark": "0.11 0.11 0.12 1",
                     "elec": "0.20 0.35 0.25 1", "sole": "0.18 0.18 0.19 1"}


def geom(name, shape, offset, mass_g, color):
    f = write_mesh(name, shape, offset)
    ASSETS.append(f'<mesh name="{name}" file="{f}" scale="0.001 0.001 0.001"/>')
    return f'<geom type="mesh" mesh="{name}" mass="{mass_g / 1000:.4f}" rgba="{COLOR[color]}" class="vis"/>'


def printed(name, shape, offset, color="printed", mass_override=None):
    m = mass_override if mass_override is not None else shape.volume * PLA
    return geom(name, shape, offset, m, color), m


def build(backlash=False):
    total = 0.0
    Y = B.YLEG
    joints = {"yaw": B.Z_YAWHORN, "roll": B.Z_ROLL, "pitch": B.Z_PITCH, "knee": B.Z_KNEE, "ankle": B.Z_ANKLE}

    # ---- torso (origin = robot centre at the yaw horn plane)
    t0 = np.array([0, 0, B.Z_YAWHORN])
    body_geoms = []
    for nm, shp, col in (("torso_base", B.part_torso_base(), "printed"), ("torso_shell", B.part_torso_shell(), "printed"),
                         ("deck", B.part_deck(), "printed"), ("tether_fin", B.part_tether(), "printed"),
                         ("face", B.part_face(), "dark"), ("eye_l", B.part_eye(17), "printed"), ("eye_r", B.part_eye(-17), "printed")):
        g, m = printed(nm, shp, t0, col); body_geoms.append(g); total += m
    s = servo_world(*B.servo_pose("yaw"))                     # the CAD's own servo frames (yaw axis at y = +-Y_YAW)
    for side, shp in (("l", s), ("r", mirror(s, Plane.XZ))):
        body_geoms.append(geom(f"{side}_yaw_servo", shp, t0, SERVO_G, "servo")); total += SERVO_G
    # electronics boxes straight from the CAD layout; wiring (25 g) rides on the driver board
    grams = {"2S Li-ion": 96, "Raspberry Pi": 11, "Waveshare": 12 + 25, "buck": 5, "BNO085": 3, "power switch": 3}
    pick = lambda name: next((g for k, g in grams.items() if k.lower() in name.lower()), 0)
    elec = []
    for name, c, sz, _col, kind in B.electronics():
        if kind == "part":
            elec.append((name.split(" (")[0], c, sz, pick(name)))
    for nm, c, s, m in elec:
        body_geoms.append(f'<geom type="box" size="{s[0] / 2000:.4f} {s[1] / 2000:.4f} {s[2] / 2000:.4f}" '
                          f'pos="{(c[0] - t0[0]) / 1000:.4f} {(c[1] - t0[1]) / 1000:.4f} {(c[2] - t0[2]) / 1000:.4f}" '
                          f'mass="{m / 1000:.4f}" rgba="{COLOR["elec"]}" class="vis"/>')
        total += m
    x0, x1, hw = B.TORSO["x0"], B.TORSO["x1"], B.TORSO["half_w"]
    torso_col = (f'<geom name="torso_col" type="box" size="{(x1 - x0) / 2000:.4f} {hw / 1000:.4f} {B.TORSO["h"] / 2000:.4f}" '
                 f'pos="{(x0 + x1) / 2000:.4f} 0 {(B.Z_TORSO0 - 2.5 + B.TORSO["h"] / 2 - B.Z_YAWHORN) / 1000:.4f}" class="col"/>')

    # ---- legs
    def leg(side):
        sgn = 1 if side == "l" else -1
        mir = (lambda s: mirror(s, Plane.XZ)) if side == "r" else (lambda s: s)
        # body origins on each joint axis, like the CAD: yaw/roll axes at y = +-Y_YAW, pitch/knee/ankle at +-YLEG
        P = {k: np.array([0, sgn * (B.Y_YAW if k in ("yaw", "roll") else Y), z]) for k, z in joints.items()}
        hip = lambda shp: mir(Pos(0, B.Y_YAW, 0) * shp)            # hip brackets: drawn about the yaw axis
        leg_ = lambda shp: mir(Pos(0, Y, 0) * shp)                 # thigh, shin, foot: drawn about the leg line
        out, mass = [], 0.0

        def link(nm, shape, servo):
            """shape: world-placed printed part; servo: which servo (B.servo_pose name) rides in this body."""
            nonlocal mass
            items = []
            g, m = printed(f"{side}_{nm}", shape, P[nm]); items.append(g); mass += m
            if servo is not None:
                s = mir(servo_world(*B.servo_pose(servo)))
                items.append(geom(f"{side}_{servo}_servo", s, P[nm], SERVO_G, "servo")); mass += SERVO_G
            return "\n".join(items)

        # which servo moves with which body, as in check_fit.py: roll servo on the yaw bracket, pitch servo on the
        # roll bracket, knee servo on the thigh, nothing on the shin, ankle servo lying on the foot
        g_yaw = link("yaw", hip(B.part_hip_yaw()), "roll")
        g_roll = link("roll", hip(B.part_hip_roll()), "pitch")
        g_thigh = link("pitch", leg_(B.part_link(B.Z_PITCH, B.Z_KNEE, B.Z_KNEE + B.L_FAR)), "knee")
        g_shin = link("knee", leg_(B.part_shin()), None)
        g_foot = link("ankle", leg_(B.part_foot()), "ankle")
        g_sole, m = printed(f"{side}_sole", leg_(B.part_sole()), P["ankle"], "sole", mass_override=B.part_sole().volume * 1.2e-3 * 0.5)
        mass += m
        rel = lambda a, b: (P[a] - P[b]) / 1000
        f = lambda v: " ".join(f"{x:.4f}" for x in v)

        def rng(j):
            lo, hi = LIMITS[j]
            if side == "r" and j in ("hip_yaw", "hip_roll"):        # mirrored leg: rotations about x and z flip sign
                lo, hi = -hi, -lo
            return f'range="{np.radians(lo):.4f} {np.radians(hi):.4f}"'

        BL = (lambda j, ax: f'<joint name="{side}_{j}_backlash" axis="{ax}" class="backlash"/>') if backlash else (lambda j, ax: "")
        foot_col = (f'<geom name="{side}_foot_col" type="box" size="{B.FOOT_L / 2000:.3f} {B.FOOT_W / 2000:.3f} 0.003" '
                    f'pos="{B.FOOT_CX / 1000:.4f} 0 {(3.0 - B.Z_ANKLE) / 1000:.4f}" class="col" contype="3" conaffinity="2" friction="0.4 0.02 0.002"/>')
        # simple shapes so a sitting / falling robot touches the floor with its legs, not just its feet
        shin_col = (f'<geom name="{side}_shin_col" type="capsule" size="0.012" fromto="0 0 0 0 0 {(B.Z_ANKLE - B.Z_KNEE) / 1000:.4f}" class="col"/>')
        thigh_col = (f'<geom name="{side}_thigh_col" type="capsule" size="0.014" fromto="0 0 0 0 0 {(B.Z_KNEE - B.Z_PITCH) / 1000:.4f}" class="col"/>')
        xml = f"""
      <body name="{side}_hip_yaw_link" pos="{f(P['yaw'] / 1000 - np.array([0, 0, B.Z_YAWHORN / 1000]))}">
        <joint name="{side}_hip_yaw" axis="0 0 1" {rng('hip_yaw')} class="sts3215"/>{BL("hip_yaw", "0 0 1")}
        {g_yaw}
        <body name="{side}_hip_roll_link" pos="{f(rel('roll', 'yaw'))}">
          <joint name="{side}_hip_roll" axis="1 0 0" {rng('hip_roll')} class="sts3215"/>{BL("hip_roll", "1 0 0")}
          {g_roll}
          <body name="{side}_thigh" pos="{f(rel('pitch', 'roll'))}">
            <joint name="{side}_hip_pitch" axis="0 1 0" {rng('hip_pitch')} class="sts3215"/>{BL("hip_pitch", "0 1 0")}
            {g_thigh}
            {thigh_col}
            <body name="{side}_shin" pos="{f(rel('knee', 'pitch'))}">
              <joint name="{side}_knee" axis="0 1 0" {rng('knee')} class="sts3215"/>{BL("knee", "0 1 0")}
              {g_shin}
              {shin_col}
              <body name="{side}_foot" pos="{f(rel('ankle', 'knee'))}">
                <joint name="{side}_ankle" axis="0 1 0" {rng('ankle')} class="sts3215"/>{BL("ankle", "0 1 0")}
                {g_foot}
                {g_sole}
                {foot_col}
                <site name="{side}_foot_site" pos="{B.FOOT_CX / 1000:.4f} 0 {-B.Z_ANKLE / 1000:.4f}"/>
              </body>
            </body>
          </body>
        </body>
      </body>"""
        return xml, mass

    legs, leg_mass = "", 0.0
    for side in "lr":
        x, m = leg(side); legs += x; leg_mass += m
    total += leg_mass

    act = "".join(f'    <position name="{s}_{j}" joint="{s}_{j}" class="sts3215" inheritrange="1"/>\n'
                  for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
    xml = f"""<mujoco model="biped_cad_fitv3">
  <!-- Generated by cad/export_sim.py from the CAD in cad/build_cad.py. Do not edit by hand. -->
  <compiler angle="radian" meshdir="meshes"/>
  <option timestep="0.002" integrator="implicitfast" iterations="2" ls_iterations="5">
    <flag eulerdamp="disable"/>
  </option>
  <visual>
    <global azimuth="150" elevation="-12" offwidth="1280" offheight="960"/>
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
    <body name="torso" pos="0 0 {B.Z_YAWHORN / 1000:.4f}">
      <freejoint name="root"/>
      <site name="imu" pos="0.0 0 {(B.Z_TORSO0 + 37 - B.Z_YAWHORN) / 1000:.4f}"/>
      {chr(10).join('      ' + g for g in body_geoms)}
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
    print(f"wrote {out}, estimated total mass {total:.0f} g, {len(ASSETS)} meshes")


CROUCH = 0.55      # default standing pose: hip pitch -a, knee 2a, ankle -a (the walking policy's zero action).
                   # 0.35 left the leg too straight for 20 mm swing lift plus a step (sim/gait_grid.py, 2026-11-24)


def home_qpos(xml):
    """Crouched standing pose with the soles on the floor, written as the model's 'home' keyframe."""
    import mujoco
    tmp = SIM / "_home_tmp.xml"; tmp.write_text(xml.replace("HOME_QPOS", ""))
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    for s in "lr":
        for j, v in (("hip_pitch", -CROUCH), ("knee", 2 * CROUCH), ("ankle", -CROUCH)):
            q[m.jnt_qposadr[m.joint(f"{s}_{j}").id]] = v
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    q[2] -= min(d.site_xpos[m.site(f"{s}_foot_site").id][2] for s in "lr")
    return " ".join(f"{v:.5f}" for v in q)


if __name__ == "__main__":
    build(backlash=False)
    ASSETS.clear()
    build(backlash=True)
