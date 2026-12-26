"""Design-cause experiment (v2walk_1219): sim-only variants of closed V2, written as XML copies in variants/<name>/ (the
real V2 model and the print files are not touched). Each variant gets the same short gait search, so the question
"which leg change would make V2 lift" is answered with a re-tuned gait per body, not V2's gait on a changed body.

    ../../.venv/bin/python variants.py make            # writes variants/*/biped.xml + biped_backlash.xml
"""
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin as TW   # noqa: E402

VAR = HERE / "variants"
# name -> dict(leg=mass scale of thigh/shin/foot bodies, torso=torso mass scale, hip_dy=mm added to each hip's |y|, sole_dx=mm)
SPECS = {
    "v2_light_legs": dict(leg=0.7),
    "v2_light_torso": dict(torso=0.85),
    "v2_wide10": dict(hip_dy=10.0),
    "v2_wide5": dict(hip_dy=5.0),
    "v2_foot80": dict(foot_len=80.0),
    "v2_foot100": dict(foot_len=100.0),
    "v2_narrow10": dict(hip_dy=-10.0),
    "v2_narrow5": dict(hip_dy=-5.0),
    "v2_narrow15": dict(hip_dy=-15.0),
    "v2_v1mass": dict(leg=0.7, torso=0.93),
    "v2_kneeback": dict(knee_back=True),
    "v2_human": dict(human=dict(hip_y=0.045, roll_dz=0.020, thigh=0.085, shin=0.085)),   # 21 Dec: human-style legs (see make_human)     # 21 Dec: same 105 mm-foot V2, knee bends the other way (hip pitch/knee/ankle ranges mirrored)
}


def make_one(name, s, base="v2"):
    out = VAR / name; out.mkdir(parents=True, exist_ok=True)
    meshes = out / "meshes"
    if not meshes.exists():
        os.symlink(TW.DIRS[base] / "meshes", meshes)
    for xml in ("biped.xml", "biped_backlash.xml"):
        sp = mj.MjSpec.from_file(str(TW.DIRS[base] / xml))
        sp.meshdir = "meshes"
        for b in sp.bodies:
            if b.name.endswith(("_thigh", "_shin", "_foot")) and "leg" in s:
                for g in b.geoms:
                    if g.mass > 0: g.mass *= s["leg"]
                b.mass *= s["leg"]
            if b.name == "torso" and "torso" in s:
                for g in b.geoms:
                    if g.mass > 0: g.mass *= s["torso"]
            if b.name in ("l_foot", "r_foot") and "foot_len" in s:      # round 2: longer sole (collision box, centred), + TPU plate mass
                for g in b.geoms:
                    if g.name.endswith("_foot_col"):
                        extra = s["foot_len"] / 1000 - 2 * g.size[0]
                        g.size[0] = s["foot_len"] / 2000
                        b.mass += max(0.0, extra) * 0.050 * 0.004 * 1200       # 50 mm wide, 4 mm thick, TPU 1.2 g/cm3
            if b.name in ("l_hip_yaw_link", "r_hip_yaw_link") and "hip_dy" in s:
                b.pos[1] += np.sign(b.pos[1]) * s["hip_dy"] / 1000
        if s.get("human"):
            make_human(sp, s["human"])
        if s.get("knee_back"):
            for j in sp.joints:
                if j.name.endswith(("_hip_pitch", "_knee", "_ankle")):
                    lo, hi = float(j.range[0]), float(j.range[1]); j.range = [-hi, lo * -1]
            for k in sp.keys:
                q = np.array(k.qpos, float)
                if len(q) >= 17:
                    for i in (9, 10, 11, 14, 15, 16):
                        q[i] = -q[i]
                    k.qpos = q.tolist()
        m = sp.compile()
        (out / xml).write_text(sp.to_xml())
        print(name, xml, "mass", round(float(m.body_subtreemass[1]), 4))
    return out


def make_human(sp, h):
    """21 Dec (user): a human-style leg instead of Ted's hip stack. Hip yaw, roll and pitch axes meet at one point in a compact
    pelvis (roll axis 20 mm under yaw instead of 40.6, pitch axis on the roll axis instead of 38.5 mm outboard and 9.5 mm down),
    each leg hangs straight under its hip at +-45 mm (today's feet are at +-59.5), and the thigh and shin are 85 mm each
    (today 58 and 55). Same 10 STS3215s, same torso, feet and joint ranges. Leg meshes are replaced by boxes and capsules with
    the same servo masses; printed link masses scale with length. Sim-only: no CAD, no servo-to-servo clearance check."""
    servo = (0.0225, 0.012, 0.0165)                 # STS3215 half sizes, about 45 x 24 x 33 mm
    teal, dark = [0.30, 0.62, 0.70, 1], [0.16, 0.16, 0.17, 1]

    def strip(b):
        for g in list(b.geoms):
            if g.type == mj.mjtGeom.mjGEOM_MESH:
                sp.delete(g)

    def box(b, pos, size, mass, rgba):
        g = b.add_geom(); g.type = mj.mjtGeom.mjGEOM_BOX; g.pos = pos; g.size = size; g.mass = mass; g.rgba = rgba
        g.contype = 0; g.conaffinity = 0; g.group = 2

    def bone(b, length, r, mass):
        g = b.add_geom(); g.type = mj.mjtGeom.mjGEOM_CAPSULE; g.fromto = [0, 0, -0.012, 0, 0, -length + 0.012]; g.size = [r, 0, 0]
        g.mass = mass; g.rgba = teal; g.contype = 0; g.conaffinity = 0; g.group = 2

    for side, sg in (("l", 1), ("r", -1)):
        yaw, roll, th, sh = (sp.body(f"{side}_{n}") for n in ("hip_yaw_link", "hip_roll_link", "thigh", "shin"))
        yaw.pos = [0, sg * h["hip_y"], 0]
        roll.pos = [0, 0, -h["roll_dz"]]
        th.pos = [0, 0, 0]
        sh.pos = [0, 0, -h["thigh"]]
        sp.body(f"{side}_foot").pos = [0, 0, -h["shin"]]
        for b in (yaw, roll, th, sh):
            strip(b)
        box(yaw, [0, 0, -0.010], servo, 0.055 + 0.010, dark)                       # roll servo + yaw bracket
        box(roll, [0, 0, 0], [servo[1], servo[0], servo[2] * 0.8], 0.055 + 0.026, dark)   # pitch servo at the hip point
        bone(th, h["thigh"], 0.013, (0.019 + 0.008) * h["thigh"] / 0.058)
        box(th, [0, 0, -h["thigh"] + 0.010], [servo[1], servo[0] * 0.8, servo[2] * 0.8], 0.055, dark)  # knee servo above the knee
        bone(sh, h["shin"], 0.011, 0.010 * h["shin"] / 0.055)
        box(sh, [0, 0, -h["shin"] + 0.010], [servo[1], servo[0] * 0.8, servo[2] * 0.8], 0.055, dark)   # ankle servo above the ankle
        for g in th.geoms:
            if g.name.endswith("_thigh_col"): g.fromto = [0, 0, 0, 0, 0, -h["thigh"]]
        for g in sh.geoms:
            if g.name.endswith("_shin_col"): g.fromto = [0, 0, 0, 0, 0, -h["shin"]]
    for g in list(sp.body("torso").geoms):           # the yaw servos stay in the torso, moved out with the hips
        if g.type == mj.mjtGeom.mjGEOM_MESH and g.meshname in ("l_yaw_servo", "r_yaw_servo"):
            sp.delete(g)
    for sg in (1, -1):
        box(sp.body("torso"), [0, sg * h["hip_y"], 0.016], [servo[0], servo[1], servo[2]], 0.055, dark)


def register():
    for name in SPECS:
        if (VAR / name / "biped.xml").exists():
            TW.DIRS[name] = VAR / name


if __name__ == "__main__":
    if sys.argv[1:] == ["make"]:
        for n, s in SPECS.items():
            make_one(n, s)
