"""Sweep each joint and report how far it can turn each way before printed parts or servo cases touch.
Checks the left leg in its yaw frame (yaw / roll axis at y=0, pitch-knee-ankle line at y=D_PITCH). Collision = shared volume > 0.5 mm^3."""
import numpy as np
from build123d import Pos, Rot, Location, Plane, Vector, Axis
import build_cad as B

case, _, horns, plugs = B.servo_solid()
servo_body = case + horns + plugs   # plugs + cable starts on the back face move with the servo


def servo_at(mid, ax, lg):
    ax, lg = np.array(ax, float), np.array(lg, float)
    origin = np.array(mid, float) + B.CASE_FACE * ax
    return Location(Plane(origin=tuple(origin), x_dir=tuple(lg), z_dir=tuple(ax))) * servo_body


yaw_s = servo_at((0, 0, B.Z_YAWHORN + B.HORN), (0, 0, -1), (-1, 0, 0))
roll_s = servo_at((0, 0, B.Z_ROLL), (1, 0, 0), (0, 0, 1))
D = B.D_PITCH
SV = {"yaw": ((0, 0, B.Z_YAWHORN + B.HORN), (0, 0, -1), (-1, 0, 0)),
      "roll": ((0, 0, B.Z_ROLL), (1, 0, 0), (0, 0, 1)),
      "pitch": ((0, D, B.Z_PITCH), (0, 1, 0), (-1, 0, 0)),
      "knee": ((0, D, B.Z_KNEE), (0, 1, 0), (0, 0, 1)),
      "ankle": ((0, D, B.Z_ANKLE), (0, 1, 0), (1, 0, 0))}
pitch_s, knee_s, ankle_s = (servo_at(*SV[k]) for k in ("pitch", "knee", "ankle"))
torso = Pos(0, -B.Y_YAW, 0) * B.part_torso_base()
A = B.part_hip_yaw(); R = B.part_hip_roll()
TH = Pos(0, D, 0) * B.part_link(B.Z_PITCH, B.Z_KNEE, B.Z_KNEE + B.L_FAR)
SH = Pos(0, D, 0) * B.part_shin()
F = Pos(0, D, 0) * B.part_foot()

# static fit: every printed part against every servo case (horn contact is intended, so cases only)
cases = {n: Location(Plane(origin=tuple(np.array(a[0], float) + B.CASE_FACE * np.array(a[1], float)),
                              x_dir=a[2], z_dir=a[1])) * (case + plugs) for n, a in SV.items()}


def overlap(a, b):
    try:
        i = a & b
        return i.volume if i is not None else 0.0
    except Exception:
        return 0.0


plug_only = {n: Location(Plane(origin=tuple(np.array(a[0], float) + B.CASE_FACE * np.array(a[1], float)),
                                 x_dir=a[2], z_dir=a[1])) * plugs for n, a in SV.items()}
print("static overlaps (mm^3). plugs must be clear; case overlaps are the intended 0.15 mm press of the rim lands (31.5 for 31.8)")
print("on the 34.7 model case (thin slabs, about 0.15 x cheek area):")
for pn, p in (("torso_base", torso), ("hip_yaw", A), ("hip_roll", R), ("thigh", TH), ("shin", SH), ("foot", F)):
    ph = {sn: round(overlap(p, s), 1) for sn, s in plug_only.items()}
    ph = {k: v for k, v in ph.items() if v > 0.5}
    ch = {sn: round(overlap(p, Location(Plane(origin=tuple(np.array(SV[sn][0], float) + B.CASE_FACE * np.array(SV[sn][1], float)),
                                                  x_dir=SV[sn][2], z_dir=SV[sn][1])) * case), 1) for sn in SV}
    ch = {k: v for k, v in ch.items() if v > 0.5}
    print(f"  {pn:11s} plugs {ph or 'clear'}   case press {ch or 'none'}")

joints = [  # name, axis point, axis dir, fixed side, moving side
    ("hip yaw", (0, 0, 0), (0, 0, 1), torso + yaw_s, A + roll_s),
    ("hip roll", (0, 0, B.Z_ROLL), (1, 0, 0), A + roll_s, R + pitch_s),
    ("hip pitch", (0, D, B.Z_PITCH), (0, 1, 0), R + pitch_s, TH + knee_s),
    ("knee", (0, D, B.Z_KNEE), (0, 1, 0), TH + knee_s, SH),
    ("ankle", (0, D, B.Z_ANKLE), (0, 1, 0), SH, F + ankle_s),
]
print("\nfree range per joint (degrees, 2.5 deg steps, stops at first contact; horn contact excluded by design):")
for name, pt, ax, fixed, moving in joints:
    base = overlap(fixed, moving)   # horn-to-bracket contact at 0 deg is the bolted joint itself
    res = []
    for sgn in (1, -1):
        free = 0.0
        for a in np.arange(2.5, 120.1, 2.5):
            mv = moving.rotate(Axis(pt, ax), sgn * a)
            if overlap(fixed, mv) > base + 0.5:
                break
            free = a
        res.append(free)
    print(f"  {name:9s} +{res[0]:5.1f} / -{res[1]:5.1f}   (contact volume at 0 deg: {base:.1f})")

# ankle again with the thigh + knee servo on the fixed side (knee straight): knee servo near end vs ankle servo
mv0 = F + ankle_s
fixed = SH + TH + knee_s
base = overlap(fixed, mv0)
for sgn in (1, -1):
    free = 0.0
    for a in np.arange(2.5, 90.1, 2.5):
        if overlap(fixed, mv0.rotate(Axis((0, D, B.Z_ANKLE), (0, 1, 0)), sgn * a)) > base + 0.5:
            break
        free = a
    print(f"  ankle incl. thigh+knee servo, {'+' if sgn > 0 else '-'}: {free:.1f}")
