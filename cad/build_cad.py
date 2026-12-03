"""Printable parts + assembly for the 10-servo biped (v0).

Run:  ../.venv/bin/python build_cad.py
Out:  stl/<part>.stl (one per printable part, in assembly position; rotate flat in the slicer)
      viewer.html     (3D assembly with wiring; open in a browser)

Servo numbers are measured from the real STS3215 model and the SO-101 parts that hold it
(hardware/so101/models: sts3215_03a_v1.stl placed by so101_new_calib.urdf), checked by the 2026-11-19 fit print:
case 45.4 x 24.8; along the shaft (from the horn mid-plane): output horn face +18.2, idler horn face -18.2,
plug-end case +16.5 / -16.4 plus a pad on the back (20-29 mm from the shaft) out to -18.2, so 34.7 mm to clamp.
Case screw holes 20.5 apart: output face 29.0 mm from the shaft, idler face 32.8 mm (SO-101 holders use the same).
Horn screw holes: 4 on a 14 mm circle at 45 deg, like SO-101.
Sizes from the 2026-11-24 fit print (v3) on the makerspace P1S: M3 horn holes 3.5 fit (drawn 3.7), M2 clearance 2.6
(drawn 2.8), M2 head pocket 5.2 (drawn 5.4), M2 self-tapping pilot 2.3; servo pocket 34.4 across the faces (comb),
yaw walls 24.6 apart. The cable sockets are on the BACK (idler) face 11.5-16.6 mm from the shaft and the plugs go in
straight, so a plug keep-out sticks 12 mm out of the back there (servo_solid 'plugs').

World frame: x forward, y left, z up, mm, floor at z=0, legs straight. The left leg is built, the right leg is its mirror.
Joint order per leg: hip yaw, hip roll, hip pitch, knee, ankle (Open Duck Mini layout).
v1 (compact): the hip pitch servo sits beside the roll servo at the same height (outboard), and the ankle servo lies
flat in the foot, so the shin is just two plates between horns. About 60 mm shorter than v0 (archive/v0_tall).
Legs are built in a "yaw frame": hip yaw / roll axis at y=0, the pitch-knee-ankle line at y=D_PITCH.
"""
from pathlib import Path
import json, base64, math
import numpy as np
from build123d import Box, Cylinder, Pos, Rot, Part, fillet, mirror, Plane, Axis, Location, export_stl

OUT = Path(__file__).parent
(OUT / "stl").mkdir(exist_ok=True)

# ---------------------------------------------------------------- servo (STS3215)
L_NEAR, L_FAR = 10.2, 35.2       # shaft to near end, shaft to far end
HW = 12.4                         # half width
CLR = 0.25                        # clearance at the servo ends (length), per side
CLR_T = -0.15                     # across the faces: pocket 34.4 for the 34.7 body (comb fit, this printer prints gaps wide)
CLR_W = -0.1                      # across the width: walls 24.6 apart for the 24.8 case (yaw plate fit 25.3 was loose)
CASE_FACE = 16.5                  # output-side case face at the plug end, from the horn mid-plane (no clearance)
CASE_BACK = 16.4                  # idler-side case face at the plug end
PAD = 18.2                        # raised pad on the idler side, 20-29 mm from the shaft (flush with the idler horn)
CASE_OUT, CASE_REAR = CASE_FACE + CLR_T, -(PAD + CLR_T)   # where printed clamp walls start (34.4 mm apart)
HORN = 18.2                       # both horn outer faces sit at +-18.2 from the mid-plane (36.4 apart)
HORN_R = 10.0
FAR_HOLE_OUT, FAR_HOLE_REAR, HOLE_W = 29.0, 32.8, 10.25   # case holes: output face / idler face, from the shaft
# The case faces are NOT flat (real mesh, checked 2026-11-27 after the leg v2 screws failed): the case screw holes sit on a
# rim, and each face has a raised area the walls must NOT rest on, or the screws float over an air gap:
#   output face: label strip +1.1 mm, 8.6-34.7 mm from the shaft, |y| < 7.0
#   back face:   pad +1.8 mm, 16.7-29.9 mm from the shaft, |y| < 9.2 (plug pins at 13-15 mm stand +3.5)
# SO-101 walls touch the rim at the screws and pocket over the raised area. We do the same, with the pocket 0.3 mm deeper
# and 0.5 mm wider each side than the bump (never tighter), and the rim contact pressed 0.15 like the comb-tested pocket.
RIM_OUT, RIM_BACK = CASE_FACE - 1.1, CASE_BACK          # rim (screw-hole surface) from the mid-plane: 15.4 / 16.4
LAND_OUT, LAND_REAR = RIM_OUT + CLR_T, -(RIM_BACK + CLR_T)   # where the walls now touch: 15.25 / -16.25 (31.5 apart)
LABEL_HW, LABEL_X0 = 7.0, 8.6
PAD_HW, PAD_X1 = 9.2, 29.9
POCKET_D, POCKET_W = 0.3, 0.5

T = 3.0          # general plate thickness
TH = 3.5         # plates that bolt onto a horn (M3x6: 3.5 plastic + 2.5 into the horn)
M3H = 1.75       # horn screw hole radius (3.5 drawn: smallest coupon fit, and the bolted knee bracket at 3.5 fit perfectly)
M2H = 1.4        # case screw clearance radius (2.8 drawn; 2.6 was the smallest that fit)
M2_CB, M2_UNDER = 2.7, 2.2   # counterbore radius (5.4 drawn; the head dropped into 5.2), plastic left under an M2 head
M2_PILOT = 1.15  # M2 self-tapping pilot into plastic (2.3 drawn, fit print). M3 screws never go into plastic.
YAW_BOSS = 1.4   # boss on the hip yaw bracket that reaches up to the yaw horn, which sits inside the base plate hole
GAP = 0.5        # clearance from the servo's plug end to a printed top plate
PLUG_X, PLUG_Y, PLUG_H = (11.0, 17.2), 9.9, 12.0   # plug keep-out on the back face: from the shaft, half width, height
M2 = M2H         # M2 clearance radius
Y_YAW = 28.0     # hip yaw / roll axis to robot centre
D_PITCH = 50.0   # pitch-knee-ankle line, outboard of the roll axis (pitch servo plugs face the roll servo; 50 clears +-25 roll)
YLEG = Y_YAW + D_PITCH   # leg centre (pitch, knee, ankle) to robot centre

# heights of the joint axes (z), bottom-up
Z_ANKLE = 5.5 + GAP + HW          # ankle servo lies on the foot plate (top at 5.5)
SHIN = 50.0                       # knee to ankle (was 38: too short next to the 66 thigh; a crouch needed ~40 deg toe-up)
FOOT_CX = 0.0                     # foot plate centre at the ankle axis: 50 heel / 50 toe; crouched weight ~40% from the heel (refs 33-50%)
FOOT_L, FOOT_W = 100.0, 56.0
Z_KNEE = Z_ANKLE + SHIN
Z_PITCH = Z_KNEE + 66.0
Z_ROLL = Z_PITCH                  # pitch servo beside the roll servo, same height
Z_YAWHORN = Z_ROLL + L_FAR + 10.0 + TH + YAW_BOSS   # 10 mm above the roll servo for its cable plugs
Z_TORSO0 = Z_YAWHORN + (HORN - CASE_FACE)            # torso base top = yaw servo output face (horn is 1.7 below it)
BAT_RAIL = 20.5   # gap between the battery rails
TORSO = dict(x0=-58.0, x1=36.0, h=100.0, half_w=64.0, wall=2.5)   # x0 leaves room behind the yaw servo plugs
ZB = Z_TORSO0                      # top of the torso base plate
ZD = ZB + 47.0                     # underside of the electronics deck (yaw servo plugs + cable bends reach ZB + 46.7)
DECK_T = 3.0
ZDT = ZD + DECK_T                  # top of the deck
FIN_X = (-6.0, 0.0)                # tether fin, a little ahead of the centre of mass line (checked in check_wiring.py)
PILLAR_X = (-16.0, -6.0)
PILLAR_Y = (51.0, 61.0)
DECK_SCREWS = ((-50.5, 14), (-50.5, -14), (-50.5, 42), (-50.5, -42), (28.5, 13), (28.5, -13), (-11, 49), (-11, -49))
SWITCH_Z = 80.0                    # power switch height above ZB (clear of the driver board on the deck)


HORN_HOLES = [(4.95, 4.95), (-4.95, 4.95), (4.95, -4.95), (-4.95, -4.95)]   # 14 mm circle at 45 deg, as SO-101


def servo_solid():
    """Servo in its own frame: shaft along +z through the origin (origin on the output case face), body along +x."""
    th = RIM_OUT + CASE_BACK                       # rim to rim (31.8); the raised areas sit on top (real mesh, 2026-11-27)
    case = Pos((L_FAR - L_NEAR) / 2, 0, -(CASE_FACE - RIM_OUT) - th / 2) * Box(L_NEAR + L_FAR, 2 * HW, th)
    case = fillet(case.edges().filter_by(Axis.Z), 2.0)
    lx0 = LABEL_X0
    case += Pos((lx0 + L_FAR - 0.5) / 2, 0, -(CASE_FACE - RIM_OUT) / 2) * Box(L_FAR - 0.5 - lx0, 2 * LABEL_HW, CASE_FACE - RIM_OUT)  # label strip
    case += Pos((16.7 + PAD_X1) / 2, 0, -CASE_FACE - CASE_BACK - (PAD - CASE_BACK) / 2) * Box(PAD_X1 - 16.7, 2 * PAD_HW, PAD - CASE_BACK)  # back pad, flush with the idler horn
    mid_band = Pos((L_FAR - L_NEAR) / 2, 0, -CASE_FACE) * Box(L_NEAR + L_FAR + 0.4, 2 * HW + 0.4, 6)
    ho = HORN - CASE_FACE
    horn_o = Pos(0, 0, ho / 2) * Cylinder(HORN_R, ho)
    horn_r = Pos(0, 0, -CASE_FACE - HORN + 1.65) * Cylinder(HORN_R, 3.3)
    holes = Part()
    for dx, dy in HORN_HOLES:
        holes += Pos(dx, dy, ho / 2) * Cylinder(0.9, ho + 0.2)
    horn_o = horn_o - holes - Pos(0, 0, ho / 2) * Cylinder(2.2, ho + 0.2)
    plugs = plug_keepout()
    return case, mid_band, horn_o + horn_r, plugs


def plug_keepout():
    """Both cable plugs (and the start of their cables) in the servo frame: they go straight into the sockets on the
    back face, 11.5-16.6 mm from the shaft, and stand PLUG_H out from the back cover."""
    z0 = -CASE_FACE - PAD
    return Pos((PLUG_X[0] + PLUG_X[1]) / 2, 0, z0 - PLUG_H / 2) * Box(PLUG_X[1] - PLUG_X[0], 2 * PLUG_Y, PLUG_H)


def plugs_at(mid, ax, lg):
    """The plug keep-out of a servo placed at (mid, axis, long direction), in the caller's frame."""
    origin = np.array(mid, float) + CASE_FACE * np.array(ax, float)
    return Location(Plane(origin=tuple(origin), x_dir=tuple(lg), z_dir=tuple(ax))) * plug_keepout()


def plug_sweep(mid, ax, lg, deg, step=1.25, hi=None):
    """Plug keep-out swept about the servo's own shaft, from -deg to +deg (or from deg to hi): a plate on that joint
    leaves this open, so the plugs and cables never touch it inside that range. Angles are plug rotations relative to
    the plate (the plate turning +a = the plugs turning -a)."""
    P = plugs_at(mid, ax, lg)
    origin = np.array(mid, float) + CASE_FACE * np.array(ax, float)
    cut = Part()
    lo, hi = (-deg, deg) if hi is None else (deg, hi)
    for a in np.arange(lo, hi + 0.01, step):
        cut += P.rotate(Axis(tuple(origin), tuple(ax)), float(a))
    return cut


SWEEP = dict(roll=40.0, knee=85.0, ankle=60.0)   # joint range kept clear of the plugs, each way (thigh: one way, part_link)


def frame(axis, longd):
    """Rotation matrix taking the servo frame (x=long, z=axis) into world directions."""
    z = np.array(axis, float); x = np.array(longd, float); y = np.cross(z, x)
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------- mesh helpers
MESHES = []   # dicts: name, group, color, verts (N,3), tris (M,3), explode (3,), part (bool), side


def tess(shape, tol=0.08):
    v, t = shape.tessellate(tol, 0.25)
    return np.array([[p.X, p.Y, p.Z] for p in v], float), np.array(t, np.int64)


def add_mesh(name, group, color, verts, tris, explode, side=""):
    MESHES.append(dict(name=name, group=group, color=color, verts=verts, tris=tris,
                       explode=np.array(explode, float), side=side))


def add_shape(name, group, color, shape, explode, side="", tol=0.08):
    v, t = tess(shape, tol)
    add_mesh(name, group, color, v, t, explode, side)


def mirror_y(v):
    w = v.copy(); w[:, 1] *= -1; return w


# ---------------------------------------------------------------- printable parts (left leg, leg centre at y=0)
def boss_plate(axis, centre, y_or_x_range, z_bottom, width=22.0):
    """A plate that bolts onto a horn (4 x M2 on a 14 mm square + centre access hole) and runs down to z_bottom.
    axis 'x' -> plate normal along x (plate spans y), axis 'y' -> normal along y (plate spans x)."""
    c0, c1 = y_or_x_range   # plate thickness span along the axis
    cx, cz = centre          # horn centre: (other horizontal coord, z)
    th = c1 - c0
    disc = Cylinder(11.0, th)
    strip = Box(width, th, cz - z_bottom) if axis == "y" else Box(th, width, cz - z_bottom)
    if axis == "y":
        disc = Pos(cx, (c0 + c1) / 2, cz) * Rot(X=90) * disc
        strip = Pos(cx, (c0 + c1) / 2, (cz + z_bottom) / 2) * strip
    else:
        disc = Pos((c0 + c1) / 2, cx, cz) * Rot(Y=90) * disc
        strip = Pos((c0 + c1) / 2, cx, (cz + z_bottom) / 2) * strip
    plate = disc + strip
    cut = Part()
    for a, b in HORN_HOLES + [(0, 0)]:
        r = 3.5 if (a, b) == (0, 0) else M3H
        cyl = Cylinder(r, th + 2)
        if axis == "y":
            cut += Pos(cx + a, (c0 + c1) / 2, cz + b) * Rot(X=90) * cyl
        else:
            cut += Pos((c0 + c1) / 2, cx + a, cz + b) * Rot(Y=90) * cyl
    return plate - cut


RIB_R = (12.2, 18.2)   # the servo back has a rib 13-15 mm from the shaft (ends reach 17.6), 1.7 mm past the idler horn face


def idler_groove(axis, centre, face, s):
    """Ring groove (2 mm deep) in the inner face of a plate on an idler horn, so the plate clears the back rib as it turns.
    axis 'x' or 'y'; centre = (other horizontal coord, z) of the shaft; face = idler horn face coordinate; s = +1 / -1
    = direction from the face into the plate."""
    ring = Cylinder(RIB_R[1], 2.0) - Cylinder(RIB_R[0], 2.0)
    cx, cz = centre
    if axis == "y":
        return Pos(cx, face + s * 1.0, cz) * Rot(X=90) * ring
    return Pos(face + s * 1.0, cx, cz) * Rot(Y=90) * ring


def case_lands(mid, ax, lg, x0, x1=L_FAR, y_rng=(-HW, HW), faces=("out", "back")):
    """Rim contact for walls that hold a servo case by its far end (see RIM_OUT): returns (add, cut) in the caller's frame.
    add = plastic from the old wall face (CASE_OUT / CASE_REAR) down to the rim (LAND_*), over x0..x1 from the shaft
    along the body and y_rng across it (servo frame: x = lg, z = ax, origin at mid). cut = the pocket over the raised
    area, 0.3 deeper and 0.5 wider than it. Apply as (part + add) - cut, then cut the screw holes from LAND_*."""
    loc = Location(Plane(origin=tuple(float(v) for v in mid), x_dir=tuple(float(v) for v in lg), z_dir=tuple(float(v) for v in ax)))
    ya, yb = max(y_rng[0], -HW - T), min(y_rng[1], HW + T)      # full wall width: no thin counterbore floor past the case edge
    xc, xl, yc, yl = (x0 + x1) / 2, x1 - x0, (ya + yb) / 2, yb - ya
    add, cut = Part(), Part()
    if "out" in faces:
        add += Pos(xc, yc, (LAND_OUT + CASE_OUT) / 2) * Box(xl, yl, CASE_OUT - LAND_OUT)
        z0, z1 = LAND_OUT - 0.2, CASE_FACE + POCKET_D
        xa = max(LABEL_X0 - POCKET_W, x0 - 0.01)
        cut += Pos((xa + x1 + 1) / 2, 0, (z0 + z1) / 2) * Box(x1 + 1 - xa, 2 * (LABEL_HW + POCKET_W), z1 - z0)
    if "back" in faces:
        add += Pos(xc, yc, (LAND_REAR + CASE_REAR) / 2) * Box(xl, yl, LAND_REAR - CASE_REAR)
        z0, z1 = -(PAD + POCKET_D), LAND_REAR + 0.2
        xb = PAD_X1 + 0.35
        if xb > x0:
            cut += Pos((x0 - 0.01 + xb) / 2, 0, (z0 + z1) / 2) * Box(xb - x0 + 0.01, 2 * (PAD_HW + POCKET_W), z1 - z0)
    return loc * add, loc * cut


def hole_y(x, y0, y1, z):
    """Case screw hole along y from the case face y0 out to the outer surface y1, counterbored so 2.2 mm stays under the head."""
    h = Pos(x, (y0 + y1) / 2, z) * Rot(X=90) * Cylinder(M2H, abs(y1 - y0) + 2)
    depth = abs(y1 - y0) - M2_UNDER
    if depth > 0.2:
        s = 1 if y1 > y0 else -1
        h += Pos(x, y1 - s * depth / 2 + s * 0.5, z) * Rot(X=90) * Cylinder(M2_CB, depth + 1)
    return h


def hole_x(x0, x1, y, z):
    h = Pos((x0 + x1) / 2, y, z) * Rot(Y=90) * Cylinder(M2H, abs(x1 - x0) + 2)
    depth = abs(x1 - x0) - M2_UNDER
    if depth > 0.2:
        s = 1 if x1 > x0 else -1
        h += Pos(x1 - s * depth / 2 + s * 0.5, y, z) * Rot(Y=90) * Cylinder(M2_CB, depth + 1)
    return h


def cradle_y(z_axis, z_top_case):
    """Holds a servo whose axis is along y and body points up (+z), by its far end.
    Top plate over the far end, plus cheeks on both case faces with M2 holes (the plugs are on the back face near the shaft)."""
    zt = z_top_case + GAP
    top = Pos(0, 0, zt + T / 2) * Box(2 * HW + 2 * T, 2 * (HORN + TH), T)
    lo_o = lo_r = z_axis + FAR_HOLE_OUT - 4.5   # both cheeks end level, 4.5 mm below the lower (output-side) screws: prints flat
    out_cheek = Pos(0, (CASE_OUT + HORN + TH) / 2, (zt + lo_o) / 2 + T / 2) * \
        Box(2 * HW + 2 * T, HORN + TH - CASE_OUT, zt + T - lo_o)
    rear_cheek = Pos(0, -(-CASE_REAR + HORN + TH) / 2, (zt + lo_r) / 2 + T / 2) * \
        Box(2 * HW + 2 * T, HORN + TH + CASE_REAR, zt + T - lo_r)
    part = top + out_cheek + rear_cheek
    add, cut = case_lands((0, 0, z_axis), (0, 1, 0), (0, 0, 1), lo_o - z_axis)
    part = (part + add) - cut
    for sx in (-HOLE_W, HOLE_W):
        part -= hole_y(sx, LAND_OUT, HORN + TH, z_axis + FAR_HOLE_OUT)
        part -= hole_y(sx, LAND_REAR, -(HORN + TH), z_axis + FAR_HOLE_REAR)
    return part


def part_hip_yaw():
    """Bolts under the yaw horn; holds the roll servo (axis x, body up) by its top end."""
    z0 = Z_YAWHORN - YAW_BOSS - TH
    plate = Pos(-1.5, 0, z0 + TH / 2) * Box(2 * HORN + 2 * T, 2 * HW + 2 * T, TH)
    plate = fillet(plate.edges().filter_by(Axis.Z), 4.0)
    plate += Pos(0, 0, Z_YAWHORN - YAW_BOSS / 2) * Cylinder(10.35, YAW_BOSS)    # boss up into the base plate's 23 mm horn hole (0.3 more gap after the fit print)
    for a, b in HORN_HOLES:
        plate -= Pos(a, b, z0 + TH / 2) * Cylinder(M3H, 2 * TH + 2)
        plate -= Pos(a, b, z0 + YAW_BOSS / 2 - 0.5) * Cylinder(3.25, YAW_BOSS + 1)   # counterbore: 3.5 mm left under the head
    plate -= Pos(0, 0, z0 + TH / 2) * Cylinder(3.2, 2 * TH + 2)    # horn screw head is r 2.69; 3.5 left 0.25 mm to the counterbores
    zc_lo_f = Z_ROLL + FAR_HOLE_OUT - 6
    zc_lo_r = zc_lo_f                                  # both walls end level: the bracket prints standing on them
    front = Pos(CASE_OUT + T / 2, 0, (zc_lo_f + z0) / 2) * Box(T, 2 * HW + 2 * T, z0 - zc_lo_f)
    rear = Pos(CASE_REAR - T / 2, 0, (zc_lo_r + z0) / 2) * Box(T, 2 * HW + 2 * T, z0 - zc_lo_r)
    part = plate + front + rear
    add, cut = case_lands((0, 0, Z_ROLL), (1, 0, 0), (0, 0, 1), zc_lo_f - Z_ROLL)
    part = (part + add) - cut
    for sy in (-HOLE_W, HOLE_W):
        part -= hole_x(LAND_OUT, CASE_OUT + T, sy, Z_ROLL + FAR_HOLE_OUT)
        part -= hole_x(LAND_REAR, CASE_REAR - T, sy, Z_ROLL + FAR_HOLE_REAR)
    return part


def part_hip_roll():
    """Hangs from both roll horns (front and back) and reaches outboard to hold the pitch servo beside the roll servo
    (axis y, body pointing back, held by its far end with cheeks and 4 x M2). Pitch and roll axes are at the same height."""
    D = D_PITCH
    zb = Z_ROLL - 18.0 - T                          # bridge under the roll servo's lower end
    front = boss_plate("x", (0, Z_ROLL), (HORN, HORN + TH), zb)
    back = boss_plate("x", (0, Z_ROLL), (-HORN - TH, -HORN), zb)
    bridge = Pos(0, 0, zb + T / 2) * Box(2 * (HORN + TH), 24.0, T)
    cx0, cx1 = -L_FAR - 3.5, -22.0                  # far-end cheeks of the pitch servo
    xc, xl = (cx0 + cx1) / 2, cx1 - cx0
    zt = Z_PITCH + HW + GAP                         # underside of the top plate
    zlo = Z_PITCH - HOLE_W - 3.75                   # cheeks stop 1 mm below the lower head pockets (thigh clearance)
    zc, zl = (zlo + zt + T) / 2, zt + T - zlo
    out_cheek = Pos(xc, D + (CASE_OUT + HORN) / 2, zc) * Box(xl, HORN - CASE_OUT, zl)
    wall_o = Pos(xc, D + HORN + T / 2, zc) * Box(xl, T, zl)
    rear_cheek = Part()
    wall_r = Pos(xc, D + CASE_REAR - T / 2, zc) * Box(xl, T, zl)
    y0, y1 = 18.0, D + HORN + T                     # top plate starts outboard of the roll plugs: their cables exit behind
    tx1 = CASE_REAR - T - 0.4                       # stays behind the hip yaw bracket's rear plate when rolling
    top = Pos((cx0 + tx1) / 2, (y0 + y1) / 2, zt + T / 2) * Box(tx1 - cx0, y1 - y0, T)
    yf = D + CASE_REAR - T / 2                      # floor runs into the inner wall
    floor = Pos((cx0 - HORN - TH) / 2, (-12.0 + yf) / 2, zlo + T / 2) * Box(-HORN - TH - cx0, yf + 12.0, T)
    wx0 = -FAR_HOLE_REAR + 3.8                      # web stops short of the inner upper screw's driver line
    web = Pos((wx0 - HORN - TH) / 2, 21.0, (zlo + zt + T) / 2) * Box(-HORN - TH - wx0, 3.0, zt + T - zlo)  # ties floor to top, outside the roll plugs
    yw1 = D - HORN - TH - 0.8                       # wall behind the back horn plate (stops short of the thigh), bridge up to the roll axis: carries the
    spine = Pos(-HORN - TH - 1.5, (-11.0 + yw1) / 2, (zb + Z_ROLL) / 2) * Box(3.0, yw1 + 11.0, Z_ROLL - zb)   # pitch servo load into both plates
    for hy, hz in HORN_HOLES:                       # the spine sits right behind the back plate's lower hub screws:
        if hz < 0:                                  # screw + driver access through it (M3 head 5.5 -> 6.4 hole, never tighter)
            spine -= Pos(-HORN - TH - 1.5, hy, Z_ROLL + hz) * Rot(Y=90) * Cylinder(3.2, 5.0)
    part = front + back + bridge + out_cheek + rear_cheek + wall_o + wall_r + top + floor + web + spine
    add, cut = case_lands((0, D, Z_PITCH), (0, 1, 0), (-1, 0, 0), -cx1, y_rng=(zlo - Z_PITCH, HW))
    part = (part + add) - cut
    part -= plug_sweep((0, 0, Z_ROLL), (1, 0, 0), (0, 0, 1), SWEEP["roll"])      # roll servo plugs stick out behind it
    for sz in (-HOLE_W, HOLE_W):
        part -= hole_y(-FAR_HOLE_OUT, D + LAND_OUT, D + HORN + T, Z_PITCH + sz)
    part -= hole_y(-FAR_HOLE_REAR, D + LAND_REAR, D + CASE_REAR - T, Z_PITCH + HOLE_W)   # inner lower screw dropped: its head would sit in the floor
    return part


def part_link(z_top_horn, z_axis_below, case_top, upper_lg=(-1, 0, 0), sweep=(-35.0, 0.0)):
    """Thigh: two side plates from the upper (pitch) servo's horns down to a cradle on the lower (knee) servo."""
    zt = case_top + GAP
    side_o = boss_plate("y", (0, z_top_horn), (HORN, HORN + TH), zt)
    side_r = boss_plate("y", (0, z_top_horn), (-HORN - TH, -HORN), zt)
    part = side_o + side_r + cradle_y(z_axis_below, case_top)
    return part - plug_sweep((0, 0, z_top_horn), (0, 1, 0), upper_lg, sweep[0], hi=sweep[1])   # only the thigh-back swing reaches the plugs


def horn_holes(yc, th, zc):
    h = Pos(0, yc, zc) * Rot(X=90) * Cylinder(3.5, th + 2)
    for a, b in HORN_HOLES:
        h += Pos(a, yc, zc + b) * Rot(X=90) * Cylinder(M3H, th + 2)
    return h


def part_shin():
    """Shin: two side plates from the knee horns down to the ankle horns, tied by a bridge behind the leg."""
    part = Part()
    zm = (Z_KNEE + Z_ANKLE) / 2
    for c0, c1 in ((HORN, HORN + TH), (-HORN - TH, -HORN)):
        yc, th = (c0 + c1) / 2, c1 - c0
        plate = Pos(0, yc, Z_KNEE) * Rot(X=90) * Cylinder(11.0, th) + Pos(0, yc, Z_ANKLE) * Rot(X=90) * Cylinder(11.0, th)
        plate += Pos(-1.5, yc, zm) * Box(19.0, th, Z_KNEE - Z_ANKLE)      # front edge at x=+8 (toe-up clearance)
        plate += Pos(-10.5, yc, zm) * Box(21.0, th, SHIN - 24.0)       # web out to the bridge
        part += plate - horn_holes(yc, th, Z_KNEE) - horn_holes(yc, th, Z_ANKLE)
    bridge = Pos(-18.0, 0, zm) * Box(6.0, 2 * (HORN + TH), 8.0)
    part = part + bridge
    part -= plug_sweep((0, 0, Z_KNEE), (0, 1, 0), (0, 0, 1), SWEEP["knee"])
    part -= plug_sweep((0, 0, Z_ANKLE), (0, 1, 0), (1, 0, 0), SWEEP["ankle"])
    env, sweep = foot_envelope(), Part()                # room for the foot's cheeks and plate front at toe-up
    for a in np.arange(-TOE_UP, 0.01, 1.25):
        sweep += env.rotate(Axis((0, 0, Z_ANKLE), (0, 1, 0)), float(a))
    return part - sweep


TOE_UP = 60.0   # ankle toe-up (dorsiflexion) the shin leaves room for; walking in a crouch needs ~50+


def foot_envelope(grow=0.8):
    """Simplified foot (servo cheeks + front of the plate), grown a little: what swings up into the shin at toe-up."""
    zt = 5.5
    ztop = Z_ANKLE + HOLE_W + 4.0
    walls = Pos((25.5 + L_FAR + 3.5) / 2, (HORN + T + CASE_REAR - T) / 2, (zt + ztop) / 2) * \
        Box(L_FAR + 3.5 - 25.5 + 2 * grow, HORN + T - CASE_REAR + T + 2 * grow, ztop - zt + 2 * grow)
    x1 = FOOT_CX + FOOT_L / 2 + grow
    front = Pos(x1 / 2, 0, zt - 2.0) * Box(x1, FOOT_W + 2 * grow, 4.0 + 2 * grow)
    return walls + front


def part_foot():
    """Foot plate with the ankle servo lying on it (axis y, body pointing forward), held by its far end (4 x M2)."""
    zt = 5.5
    plate = Pos(FOOT_CX, 0, zt - 2.0) * Box(FOOT_L, FOOT_W, 4.0)
    plate = fillet(plate.edges().filter_by(Axis.Z), 12.0)
    plate -= Pos(FOOT_CX - 36, 0, zt - 2.0) * Box(18, 20, 6)      # weight saving window in the heel
    cx0, cx1 = 25.5, L_FAR + 3.5
    xc, xl = (cx0 + cx1) / 2, cx1 - cx0
    ztop = Z_ANKLE + HOLE_W + 4.0                     # 1.3 mm of plastic above the 5.4 head pocket
    zc, zl = (zt + ztop) / 2, ztop - zt
    out_cheek = Pos(xc, (CASE_OUT + HORN) / 2, zc) * Box(xl, HORN - CASE_OUT, zl)
    wall_o = Pos(xc, HORN + T / 2, zc) * Box(xl, T, zl)
    wall_r = Pos(xc, CASE_REAR - T / 2, zc) * Box(xl, T, zl)
    part = plate + out_cheek + wall_o + wall_r
    add, cut = case_lands((0, 0, Z_ANKLE), (0, 1, 0), (1, 0, 0), cx0, y_rng=(Z_ANKLE - ztop, Z_ANKLE - zt))
    part = (part + add) - cut
    for sz in (-HOLE_W, HOLE_W):
        part -= hole_y(FAR_HOLE_OUT, LAND_OUT, HORN + T, Z_ANKLE + sz)
        part -= hole_y(FAR_HOLE_REAR, LAND_REAR, CASE_REAR - T, Z_ANKLE + sz)
    return part


def part_sole():
    s = Pos(FOOT_CX, 0, 0.75) * Box(FOOT_L - 2, FOOT_W - 2, 1.5)
    return fillet(s.edges().filter_by(Axis.Z), 11.0)


def part_torso_base():
    """Base plate (yaw servos hang from it), battery rails and strap slots, back wall with the power switch,
    two side pillars (carry the deck and the tether fin), and two front posts for the deck."""
    x0, x1, hw, wall = TORSO["x0"], TORSO["x1"], TORSO["half_w"], TORSO["wall"]
    z0 = ZB - 2.5
    plate = Pos((x0 + x1) / 2, 0, z0 + 1.25) * Box(x1 - x0, 2 * hw, 2.5)
    plate = fillet(plate.edges().filter_by(Axis.Z), 14.0)
    for sy in (Y_YAW, -Y_YAW):
        plate -= Pos(0, sy, z0 + 1.25) * Cylinder(11.5, 4)                       # yaw horn clearance
        # rim lands under the yaw servo's output face (the label strip is 1.1 proud: it gets a pocket, see RIM_OUT)
        rim = RIM_OUT - CASE_FACE                                      # -1.1: rim is 1.1 above the plate top
        land = Pos(-(L_FAR - L_NEAR) / 2, sy, ZB - rim / 2) * Box(L_FAR + L_NEAR, 2 * (HW + CLR_W), -rim)
        land -= Pos(0, sy, ZB) * Cylinder(11.5, 4)
        plate += land
        xa = LABEL_X0 - POCKET_W
        plate -= Pos(-(xa + L_FAR + 1) / 2, sy, ZB + (-rim - POCKET_D) / 2 + 0.05) * \
            Box(L_FAR + 1 - xa, 2 * (LABEL_HW + POCKET_W), -rim + POCKET_D + 0.1)
        for dx in (8.30, FAR_HOLE_OUT):
            for dy in (-HOLE_W, HOLE_W):
                plate -= Pos(-dx, sy + dy, ZB) * Cylinder(M2H, 10)
                cb_top = ZB - rim - M2_UNDER                              # 2.2 mm of plastic under the head, up to the rim
                plate -= Pos(-dx, sy + dy, (z0 - 1 + cb_top) / 2) * Cylinder(M2_CB, cb_top - z0 + 1)
                if dx < 20:   # near screws sit 13.2 from the yaw axis, the horn opening is r 11.5: no 0.3 sliver, open the hole cleanly into it
                    ang = math.degrees(math.atan2(dy, -dx))
                    plate -= Pos(0, sy, ZB) * Rot(Z=ang) * Pos(12.2, 0, 0) * Box(2.2, 2 * M2H, 10)
        s = 1 if sy > 0 else -1
        plate -= Pos(-10, sy + s * 18.5, z0 + 1.25) * Box(8, 8, 4)                # bus cable down to the hip (1.5 further out: clear of the near counterbore)
    STRAP = [(bx, by) for bx in (-22, 14) for by in (-11.5, 11.5)]
    for bx, by in STRAP:
        plate -= Pos(bx, by, z0 + 1.25) * Box(11, 2.6, 4)                     # battery strap slots (10 mm Velcro)
    yaw_walls = Part()                                   # locate each yaw servo: side walls at its plug end + a near-end stop
    for sy in (Y_YAW, -Y_YAW):
        xa, xb_ = -L_FAR - CLR - 2.5, -16.0
        for sw in (1, -1):
            yw = sy + sw * (HW + CLR_W + 1.25)
            yaw_walls += Pos((xa + xb_) / 2, yw, ZB + 5) * Box(xb_ - xa, 2.5, 10)
        yaw_walls += Pos(L_NEAR + CLR + 1.25, sy, ZB + 5) * Box(2.5, 2 * HW, 10)
    rails = Part()
    for ry in (-BAT_RAIL / 2 - 1.0, BAT_RAIL / 2 + 1.0):   # 20.5 between the rails: pack measured ~19 (listing 18), strap holds it
        rails += Pos(-3, ry, ZB + 5) * Box(66, 2.0, 10)
    for bx, by in STRAP:
        rails -= Pos(bx, by, ZB + 5) * Box(11, 2.6, 12)                        # strap passes up through the rails
    xb = x0 + wall
    bwall = Pos(xb + 1.25, 0, ZB + 43) * Box(2.5, 88, 86)           # top stays under the shell's rounded roof edge
    bwall -= Pos(xb + 1.25, -35, ZB + SWITCH_Z) * Rot(Y=90) * Cylinder(3.1, 6)          # power switch (6 mm panel hole)
    ledges = Part()
    for sgn in (1, -1):
        for ya, yb in ((10, 18), (38, 46)):
            ledges += Pos(xb + 2.5 + 3.0, sgn * (ya + yb) / 2, ZD - 1.5) * Box(6, yb - ya, 3)   # 6 deep: the deck screw sits in the middle
    pillars = Part()
    px, py = PILLAR_X, PILLAR_Y
    for sgn in (1, -1):
        pil = Pos((px[0] + px[1]) / 2, sgn * (py[0] + py[1]) / 2, ZB + 47.25) * Box(px[1] - px[0], py[1] - py[0], 94.5)
        pil += Pos((px[0] + px[1]) / 2, sgn * (py[0] - 2), ZD - 1.5) * Box(px[1] - px[0], 4, 3)        # deck ledge
        for zs in (ZB + 76, ZB + 88):              # M2x6 from the back face into the fin: head pocket from the back, 2.2 mm left
            pil -= Pos((px[0] + px[1]) / 2, sgn * 56, zs) * Rot(Y=90) * Cylinder(M2H, px[1] - px[0] + 2)
            cb1 = px[1] - M2_UNDER
            pil -= Pos((px[0] - 1 + cb1) / 2, sgn * 56, zs) * Rot(Y=90) * Cylinder(M2_CB, cb1 - px[0] + 1)
        top = [e for e in pil.edges().filter_by(Axis.X) if abs(e.center().Y) > py[1] - 0.5 and e.center().Z > ZB + 94]
        pillars += fillet(top, 9.0)               # round the top outer corner like the fin (shell roof edge)
    fposts = Part()
    for sgn in (1, -1):
        fposts += Pos(28.5, sgn * 13, ZB + ZD / 2 - ZB / 2) * Box(5, 4, ZD - ZB)
    lip = fillet((Pos((x0 + x1) / 2, 0, ZB + 2) * Box(x1 - x0 - 2 * wall - 0.6, 2 * hw - 2 * wall - 0.6, 3)).edges().filter_by(Axis.Z), 9.7)
    lip -= fillet((Pos((x0 + x1) / 2, 0, ZB + 2) * Box(x1 - x0 - 2 * wall - 4.6, 2 * hw - 2 * wall - 4.6, 4)).edges().filter_by(Axis.Z), 7.7)
    base = plate + yaw_walls + rails + bwall + ledges + pillars + fposts + lip
    for hx, hy in DECK_SCREWS:                                                     # M2 self-tapping pilots under the deck screws
        base -= Pos(hx, hy, ZD - 2.5) * Cylinder(M2_PILOT, 5.01)
    return base


def part_deck():
    """Electronics deck: two shelves joined at the back, open in the middle so the battery lifts out.
    Pi Zero 2 W on the left shelf, servo driver board, buck and IMU on the right."""
    x0, x1, hw, wall = TORSO["x0"], TORSO["x1"], TORSO["half_w"], TORSO["wall"]
    xa, xb = x0 + wall + 2.5 + 0.4, x1 - wall - 0.4
    ya = hw - wall - 0.4
    deck = Pos((xa + xb) / 2, 0, ZD + DECK_T / 2) * Box(xb - xa, 2 * ya, DECK_T)
    deck = fillet(deck.edges().filter_by(Axis.Z), 11.0)
    deck -= Pos((-46 + xb + 1) / 2, 0, ZD + DECK_T / 2) * Box(xb + 1 + 46, 21, DECK_T + 2)       # battery slot (pack lifts out: 18 mm thick)
    for sgn in (1, -1):
        deck -= Pos((PILLAR_X[0] + PILLAR_X[1]) / 2, sgn * 57, ZD + DECK_T / 2) * Box(PILLAR_X[1] - PILLAR_X[0] + 0.8, 12.8, DECK_T + 2)
    stand = Part()
    for hx, hy in [(x, y) for x in (-34.5, 23.5) for y in (23.5, 46.5)] + [(x, y) for x in (-36.5, 0.5) for y in (-47.5, -19.5)]:
        stand += Pos(hx, hy, ZDT + 1.5) * Cylinder(2.6, 3.0)
        stand -= Pos(hx, hy, ZDT + 1.5) * Cylinder(M2_PILOT, 3.2)                              # M2 self-tapping pilot
    for hx, hy in DECK_SCREWS:
        deck -= Pos(hx, hy, ZD + DECK_T / 2) * Cylinder(M2H, DECK_T + 2)                      # M2x6 down into ledges / posts
    return deck + stand


def part_tether():
    """Tether fin: a beam across the top of the torso, screwed to both pillars, with a tab through the shell top.
    Tie a cord through the hole and hold it (or hang it from a stand) while testing policies."""
    xa, xb = FIN_X
    t = xb - xa
    beam = Pos((xa + xb) / 2, 0, ZB + 89.5) * Box(t, 2 * PILLAR_Y[1], 11)
    legs = Part()
    for sgn in (1, -1):
        legs += Pos((xa + xb) / 2, sgn * (PILLAR_Y[0] + PILLAR_Y[1]) / 2, ZB + 82) * Box(t, PILLAR_Y[1] - PILLAR_Y[0], 26)
    tab = Pos((xa + xb) / 2, 0, ZB + 107.5) * Box(t, 40, 25)
    tab = fillet(tab.edges().filter_by(Axis.X), 9.0)
    tab -= Pos((xa + xb) / 2, 0, ZB + 110) * Rot(Y=90) * Cylinder(6.0, t + 2)                   # cord / finger hole
    fin = beam + legs + tab
    ends = [e for e in fin.edges().filter_by(Axis.X) if abs(e.center().Y) > PILLAR_Y[1] - 0.5 and e.center().Z > ZB + 94]
    fin = fillet(ends, 9.0)                      # round the top outer corners to clear the shell's rounded roof edge
    for sgn in (1, -1):
        for zs in (ZB + 76, ZB + 88):        # pilots cut after the union (the beam would refill them): 4.5 deep for the 3.8 mm of screw
            fin -= Pos(xa + 2.25, sgn * 56, zs) * Rot(Y=90) * Cylinder(M2_PILOT, 4.5)
    return fin


def part_torso_shell():
    x0, x1, hw, wall, h = TORSO["x0"], TORSO["x1"], TORSO["half_w"], TORSO["wall"], TORSO["h"]
    z0 = Z_TORSO0 - 2.5
    outer = Pos((x0 + x1) / 2, 0, z0 + h / 2) * Box(x1 - x0, 2 * hw, h)
    outer = fillet(outer.edges(), 12.0)
    inner = Pos((x0 + x1) / 2, 0, z0 + h / 2 - wall) * Box(x1 - x0 - 2 * wall, 2 * hw - 2 * wall, h)
    inner = fillet(inner.edges().filter_by(Axis.Z), 10.0)
    inner = fillet(inner.edges().group_by(Axis.Z)[-1], 8.0)   # rounded roof edges: the roof stays joined to the walls (>= 1.5 mm)
    shell = outer - inner
    shell -= Pos((x0 + x1) / 2, 0, z0 + 1.25) * Box(x1 - x0 + 2, 2 * hw + 2, 2.6)   # sits on the base plate
    face = Pos(x1 - wall / 2, 0, z0 + h * 0.58) * Box(wall + 2, 84, 40)
    shell -= Pos((FIN_X[0] + FIN_X[1]) / 2, 0, z0 + h - wall / 2) * Box(FIN_X[1] - FIN_X[0] + 0.8, 40.8, wall + 2)   # tether tab
    shell -= Pos(x0 + wall / 2, -35, ZB + SWITCH_Z) * Rot(Y=90) * Cylinder(3.1, wall + 2)                                   # power switch
    return shell - fillet(face.edges().filter_by(Axis.X), 8.0)


# Depth sensor: VL53L7CX on the common 25 x 10.7 mm breakout (2 mounting ears, 6 pins along one long edge, header
# pins pointing back). It stands upright between the eyes, tilted TOF_TILT down so its 60 x 60 deg view covers the
# floor from ~20 cm ahead up to walls. Board-local frame: u = board normal (forward), v = y, w = along the board (up).
TOF_TILT = 15.0
TOF_SLOT = 14.4   # slot width: any VL53L7CX breakout 10-14 mm wide slides in (no drawing for the CosyCaya board)
TOF_W, TOF_L, TOF_T = 10.7, 25.0, 1.6           # board width, length, thickness (from the listing photos; check on arrival)


def tof_frame():
    """Board centre (u = 0 is the board's front face) placed so the holder's top touches the back of the face panel."""
    x1, h = TORSO["x1"], TORSO["h"]
    zc = Z_TORSO0 - 2.5 + h * 0.58 + 2.0           # eye line
    s, c = math.sin(math.radians(TOF_TILT)), math.cos(math.radians(TOF_TILT))
    top = TOF_L / 2 + 1.1                           # holder top edge, board-local w
    return (x1 - 2.0 - top * s, 0.0, zc), s, c


def tof_to_world(u, v, w):
    (ox, oy, oz), s, c = tof_frame()
    return (ox + u * c + w * s, oy + v, oz - u * s + w * c)


def tof_holder_and_window():
    """Holder (fused to the back of the face panel) and the sight window cut through holder + panel."""
    (ox, oy, oz), s, c = tof_frame()
    place = lambda shape: Pos(ox, oy, oz) * Rot(0, TOF_TILT, 0) * shape
    hv, bot, top = TOF_SLOT / 2, -(TOF_L / 2 + 0.6), TOF_L / 2 + 1.1
    wedge = place(Pos(6.0, 0, (top + bot - 1.2) / 2) * Box(12.0, 2 * hv + 3.4, top - bot + 1.2))   # board front forward to the panel
    wedge &= Pos(TORSO["x1"] - 2.0 - 10, 0, oz) * Box(20, 40, 60)                                   # stop at the panel's back face
    walls = place(Pos(-1.1, 0, (top + bot - 1.2) / 2) * Box(2.2, 2 * hv + 3.4, top - bot + 1.2))     # sides + floor behind the front
    walls -= place(Pos(-1.1, 0, (top + bot) / 2 + 2) * Box(2.4, 2 * hv, top - bot + 4))              # slot: board slides in from above
    holder = wedge + walls
    holder -= place(Pos(0.65, 0, 0) * Box(1.3, 2 * hv, 20.0))                # room for the chip side's parts and solder (not the ears)
    window = place(Pos(5.0, 0, 0) * Box(14.0, 13.0, 14.0))                    # 60 x 60 deg cone from the chip, +-2.5 mm placement slack
    return holder, window


def part_face():
    x1, h = TORSO["x1"], TORSO["h"]
    z0 = Z_TORSO0 - 2.5
    p = Pos(x1 - 1.0, 0, z0 + h * 0.58) * Box(2.0, 83.4, 39.4)
    p = fillet(p.edges().filter_by(Axis.X), 7.8)
    for ey in (-17, 17):
        p -= Pos(x1 - 1.0, ey, z0 + h * 0.58 + 2) * Box(4, 7, 14)
    holder, window = tof_holder_and_window()
    return (p + holder) - window


def part_eye(ey):
    x1, h = TORSO["x1"], TORSO["h"]
    z0 = Z_TORSO0 - 2.5
    e = Pos(x1 - 1.4, ey, z0 + h * 0.58 + 2) * Box(2.8, 6.8, 13.8)
    return fillet(e.edges().filter_by(Axis.X), 3.3)


# ---------------------------------------------------------------- electronics (real outlines; see ELECTRONICS.md)
def tof_plug_box():
    """Axis-aligned room behind the tilted sensor board for its header pins and the female jumper plugs."""
    pts = [tof_to_world(u, v, w) for u in (-3.6, -24.0) for v in (-5.5, 5.5) for w in (-7.6, 7.6)]
    return box_from(*[(min(p[i] for p in pts), max(p[i] for p in pts)) for i in range(3)])


def ebox(c, s):
    return Pos(*c) * Box(*s)


def box_from(x, y, z):
    """Box from (min, max) ranges -> (centre, size)."""
    return tuple((a + b) / 2 for a, b in (x, y, z)), tuple(b - a for a, b in (x, y, z))


def electronics():
    """(name, centre, size, colour, kind). kind 'part' = the thing itself, 'keep' = space its plugs / cables need."""
    zs = ZDT + 3.0                                  # PCB underside on 3 mm standoffs
    E = [
        ("2S Li-ion 7.4 V 3000 mAh, RoaringTop (worst case 74 x 38 x 20; ~72 x 36 x 19 measured)", *box_from((-43.5, 30.5), (-10.0, 10.0), (ZB, ZB + 38)), "#3b3d42", "part"),
        ("battery leads: XT30 + balance plug", *box_from((-53, -43.5), (-9.0, 9.0), (ZB + 4, ZB + 30)), "#3b3d42", "keep"),
        ("Raspberry Pi Zero 2 W (65 x 30)", *box_from((-38, 27), (20, 50), (zs, zs + 1.4 + 8.5)), "#1f5133", "part"),
        ("Pi GPIO jumper plugs", *box_from((-31, 20), (21, 26), (zs + 9.9, zs + 9.9 + 15)), "#1f5133", "keep"),
        ("Waveshare Bus Servo Adapter (A) (42 x 33)", *box_from((-39, 3), (-50, -17), (zs, zs + 18.5)), "#1c3f6e", "part"),
        ("driver board plugs (servo bus, power)", *box_from((-46, -39), (-50, -17), (zs, zs + 12)), "#1c3f6e", "keep"),
        # Mini560 5 V: 29 x 18 x 5.4 per its datasheet (not 23 x 18). Stands on its long edge on the torso floor in front of
        # the left yaw servo, taped to the servo's end-stop wall; input wires at the far end, 5 V out at the middle end.
        ("Mini560 5 V buck converter (29 x 18 x 5.4, datasheet)", *box_from((13.4, 19.0), (21, 50), (ZB, ZB + 18)), "#7a2b2b", "part"),
        ("Mini560 solder joints + wire bends", *box_from((13.4, 19.0), (16, 21), (ZB, ZB + 18)), "#7a2b2b", "keep"),
        ("Mini560 input solder joints + wire bends", *box_from((13.4, 19.0), (50, 55), (ZB, ZB + 18)), "#7a2b2b", "keep"),
        ("BNO085 IMU (25.4 x 17.8)", *box_from((10, 27.8), (-57, -31.6), (ZDT + 1, ZDT + 5.6)), "#2b2f6b", "part"),
        ("IMU STEMMA QT plug", *box_from((14, 24), (-31.6, -27.1), (ZDT + 1, ZDT + 6)), "#2b2f6b", "keep"),
        ("depth sensor header + jumper plugs (VL53L7CX)", *tof_plug_box(), "#2b2f6b", "keep"),
        ("power switch (6 mm panel hole)", *box_from((-53, -40), (-39, -31), (ZB + SWITCH_Z - 5.5, ZB + SWITCH_Z + 5.5)), "#111111", "part"),
    ]
    return E


def servo_pose(name):
    """Left-leg servo frames in world coordinates: (mid, axis, long direction)."""
    Y, D = Y_YAW, D_PITCH
    return {"yaw": ((0, Y, Z_YAWHORN + HORN), (0, 0, -1), (-1, 0, 0)),
            "roll": ((0, Y, Z_ROLL), (1, 0, 0), (0, 0, 1)),
            "pitch": ((0, Y + D, Z_PITCH), (0, 1, 0), (-1, 0, 0)),
            "knee": ((0, Y + D, Z_KNEE), (0, 1, 0), (0, 0, 1)),
            "ankle": ((0, Y + D, Z_ANKLE), (0, 1, 0), (1, 0, 0))}[name]


def plug_end(name, k):
    """Where the cable leaves the plug (k = 0 / 1 for the two sockets), world, left leg: straight out of the back face."""
    mid, ax, lg = servo_pose(name)
    R = frame(ax, lg)
    origin = np.array(mid, float) + CASE_FACE * np.array(ax, float)
    return tuple(origin + R @ np.array([14.0, (5.1, -5.1)[k], -(CASE_FACE + PAD + PLUG_H)]))


def leg_routes():
    """Servo bus cables of the left leg: name -> [(link, point)]. Links: torso, yaw, roll, thigh, shin, foot.
    Every cable leaves its plug straight out of the servo's back face (plug_end), runs down the INBOARD side of the leg
    (all pitch-line servos face their backs inboard) and crosses each joint close to its axis.
    check_wiring.py sweeps the joints to size each cable and checks the standing path against every solid."""
    Y, L = Y_YAW, Y_YAW + D_PITCH
    yi = L - HORN - TH - 7.0                     # 7 mm inboard of the inner leg plates
    return {
        "driver board -> hip yaw": [("torso", (-44, -24, ZDT + 10)), ("torso", (-43, -6, ZDT + 2)), ("torso", (-30, -2, ZD - 4)),
                                    ("torso", (-18, 14, ZD - 3)), ("torso", plug_end("yaw", 1))],
        "hip yaw -> hip roll": [("torso", plug_end("yaw", 0)), ("torso", (-14, Y + 14, ZD - 6)), ("torso", (-12, Y + 16, ZB + 8)),
                                ("torso", (-10, Y + 17, ZB - 1.25)),                      # through the base plate hole
                                ("yaw", (-24, Y + 16, Z_ROLL + 30)), ("yaw", (-31, Y + 8, Z_ROLL + 20)), ("yaw", plug_end("roll", 1))],
        "hip roll -> hip pitch": [("yaw", plug_end("roll", 0)), ("roll", (-40, Y - 2, Z_ROLL + 12)), ("roll", (-40, Y + 16, Z_ROLL + 8)),
                                  ("roll", (-20, yi - 2, Z_ROLL + 6)), ("roll", plug_end("pitch", 0))],
        "hip pitch -> knee": [("roll", plug_end("pitch", 1)), ("thigh", (-8, yi, Z_PITCH - 16)), ("thigh", (-2, yi, Z_KNEE + 32)),
                              ("thigh", plug_end("knee", 0))],
        "knee -> ankle": [("thigh", plug_end("knee", 1)), ("shin", (-6, yi, Z_KNEE - 2)), ("shin", (-6, yi, Z_ANKLE + 22)),
                          ("foot", (6, yi, Z_ANKLE + 8)), ("foot", plug_end("ankle", 1))],
    }


def torso_routes():
    """Power and signal wires inside the torso: name -> (points, colour, radius, what it is)."""
    return {
        "battery + -> switch": ([(-43, 3, ZB + 22), (-44, 4, ZB + 34), (-42, 2, ZDT + 12), (-47, -22, ZB + 70), (-40, -33, ZB + SWITCH_Z)], "#c0392b", 1.4, "18 AWG silicone, XT30"),
        "switch -> driver board power in": ([(-40, -36, ZB + 72), (-46, -38, ZB + 64), (-45, -44, ZDT + 11)], "#c0392b", 1.4, "18 AWG silicone"),
        "battery - -> driver board power in": ([(-43, -3, ZB + 22), (-44, -4, ZB + 34), (-42, -10, ZDT + 10), (-45, -42, ZDT + 11)], "#1a1a1a", 1.4, "18 AWG silicone"),
        "driver board power -> buck in": ([(-45, -46, ZDT + 12), (-30, -50, ZDT + 24), (2, -30, ZDT + 14), (8, -9, ZDT + 4), (8, -9, ZB + 42), (8, 9, ZB + 42), (21, 14, ZB + 30), (21, 40, ZB + 12), (17, 53, ZB + 9)], "#c0392b", 0.9, "22 AWG pair"),
        "buck 5 V -> Pi pins 2, 6": ([(17, 18, ZB + 9), (12, 9, ZB + 30), (12, 9, ZDT + 12), (18, 23.5, ZDT + 28)], "#e67e22", 0.9, "2 female jumpers (solder to buck)"),
        "Pi UART pins 8, 10, 14 -> driver board": ([(12, 23.5, ZDT + 28), (6, 6, ZDT + 30), (4, -26, ZDT + 22), (1, -30, ZDT + 14)], "#2e86c1", 0.8, "3 female-female jumpers"),
        "IMU -> Pi pins 1, 3, 5, 9": ([(19, -29, ZDT + 4), (19, -22, ZDT + 14), (16, 6, ZDT + 28), (15, 23.5, ZDT + 28)], "#8e44ad", 0.8, "STEMMA QT to female jumper cable"),
        "IMU 2nd port -> depth sensor": ([(19, -29, ZDT + 4), (16, -20, ZDT + 9), (10, -8, ZDT + 12), tof_to_world(-24.0, -3.0, 0.0)], "#8e44ad", 0.8, "STEMMA QT to female jumper cable"),
    }


def build():
    WHITE, BLACK, SERVO, HORNC, PCB, PCBB, BATT, TPU = "#e9e7e1", "#1d1d1f", "#2a2a2c", "#5b5c60", "#1f5133", "#2b2f6b", "#3b3d42", "#2f3033"
    leg_parts = [
        ("hip_yaw_bracket", part_hip_yaw(), (0, 0, 22)),
        ("hip_roll_bracket", part_hip_roll(), (0, 0, 8)),
        ("thigh", Pos(0, D_PITCH, 0) * part_link(Z_PITCH, Z_KNEE, Z_KNEE + L_FAR), (0, 0, -10)),
        ("shin", Pos(0, D_PITCH, 0) * part_shin(), (0, 0, -28)),
        ("foot", Pos(0, D_PITCH, 0) * part_foot(), (0, 0, -46)),
        ("sole_tpu", Pos(0, D_PITCH, 0) * part_sole(), (0, 0, -58)),
    ]
    for name, shape, ex in leg_parts:
        color = TPU if name == "sole_tpu" else WHITE
        left = Pos(0, Y_YAW, 0) * shape
        right = mirror(left, Plane.XZ)
        export_stl(left, str(OUT / "stl" / f"{name}_left.stl"), tolerance=0.02, angular_tolerance=0.1)
        export_stl(right, str(OUT / "stl" / f"{name}_right.stl"), tolerance=0.02, angular_tolerance=0.1)
        v, t = tess(left)
        add_mesh(f"{name} (left)", "printed", color, v, t, (ex[0], 18, ex[2]), "l")
        add_mesh(f"{name} (right)", "printed", color, mirror_y(v), t[:, ::-1], (ex[0], -18, ex[2]), "r")

    for name, shape, color, ex in (("torso_base", part_torso_base(), WHITE, (0, 0, 40)),
                                   ("torso_shell", part_torso_shell(), WHITE, (0, 0, 150)),
                                   ("electronics_deck", part_deck(), WHITE, (0, 0, 80)),
                                   ("tether_fin", part_tether(), WHITE, (0, 0, 190)),
                                   ("face_panel", part_face(), BLACK, (60, 0, 110)),
                                   ("eye_left", part_eye(17), WHITE, (75, 0, 110)),
                                   ("eye_right", part_eye(-17), WHITE, (75, 0, 110))):
        export_stl(shape, str(OUT / "stl" / f"{name}.stl"), tolerance=0.02, angular_tolerance=0.1)
        add_shape(name.replace("_", " "), "printed", color, shape, ex)

    # servos: (name, joint mid-point, axis, long direction, explode)
    case, band, horns, sockets = servo_solid()
    sv = {k: tess(s, 0.05) for k, s in (("case", case), ("band", band), ("horns", horns), ("sockets", sockets))}
    servos = [
        ("hip yaw servo", (0, 0, Z_YAWHORN + HORN), (0, 0, -1), (-1, 0, 0), (0, 0, 40)),
        ("hip roll servo", (0, 0, Z_ROLL), (1, 0, 0), (0, 0, 1), (0, 0, 22)),
        ("hip pitch servo", (0, D_PITCH, Z_PITCH), (0, 1, 0), (-1, 0, 0), (0, 0, 8)),
        ("knee servo", (0, D_PITCH, Z_KNEE), (0, 1, 0), (0, 0, 1), (0, 0, -10)),
        ("ankle servo", (0, D_PITCH, Z_ANKLE), (0, 1, 0), (1, 0, 0), (0, 0, -46)),
    ]
    for name, mid, ax, lg, ex in servos:
        R = frame(ax, lg)
        origin = np.array(mid, float) + CASE_FACE * np.array(ax, float)   # output case face
        for key, col in (("case", SERVO), ("band", "#3a3a3d"), ("horns", HORNC), ("sockets", "#d9d4c4")):
            v, t = sv[key]
            w = v @ R.T + origin
            for side, sgn in (("l", 1), ("r", -1)):
                ww = w.copy(); ww[:, 1] += Y_YAW
                if sgn < 0:
                    ww = mirror_y(ww); tt = t[:, ::-1]
                else:
                    tt = t
                add_mesh(f"{name} ({'left' if sgn > 0 else 'right'}) STS3215", "servos", col, ww, tt,
                         (ex[0], 18 * sgn, ex[2]), side)

    # electronics inside the torso
    for name, c, sz, col, kind in electronics():
        if kind == "part":
            add_shape(name, "electronics", col, ebox(c, sz), (0, 0, 110))

    wires()
    write_viewer()


# ---------------------------------------------------------------- wiring (smooth tubes through waypoints)
def tube(points, r, n=10, samples=14):
    P = np.array(points, float)
    # Catmull-Rom through the waypoints
    pts = []
    Pp = np.vstack([P[0], P, P[-1]])
    for i in range(1, len(Pp) - 2):
        p0, p1, p2, p3 = Pp[i - 1], Pp[i], Pp[i + 1], Pp[i + 2]
        for s in np.linspace(0, 1, samples, endpoint=False):
            pts.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3))
    pts.append(P[-1]); pts = np.array(pts)
    verts, tris = [], []
    nrm = None
    for i, p in enumerate(pts):
        tng = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        tng /= np.linalg.norm(tng) + 1e-9
        if nrm is None:
            nrm = np.cross(tng, [0, 0, 1.0])
            if np.linalg.norm(nrm) < 1e-6:
                nrm = np.cross(tng, [1.0, 0, 0])
        nrm = nrm - np.dot(nrm, tng) * tng          # parallel transport: keep the ring from twisting
        nrm /= np.linalg.norm(nrm) + 1e-9
        a, b = nrm, np.cross(tng, nrm)
        for k in range(n):
            th = 2 * np.pi * k / n
            verts.append(p + r * (np.cos(th) * a + np.sin(th) * b))
    for i in range(len(pts) - 1):
        for k in range(n):
            a0, a1 = i * n + k, i * n + (k + 1) % n
            b0, b1 = a0 + n, a1 + n
            tris += [[a0, b0, a1], [a1, b0, b1]]
    return np.array(verts), np.array(tris)


def wires():
    for name, pts in leg_routes().items():
        v, t = tube([p for _, p in pts], 1.3)
        add_mesh(f"bus: {name} (left)", "wiring", "#111214", v, t, (0, 18, 0), "l")
        add_mesh(f"bus: {name} (right)", "wiring", "#111214", mirror_y(v), t[:, ::-1], (0, -18, 0), "r")
    for name, (pts, col, r, what) in torso_routes().items():
        v, t = tube(pts, r)
        add_mesh(f"{name} ({what})", "wiring", col, v, t, (0, 0, 110))


# ---------------------------------------------------------------- viewer
def write_viewer():
    items = []
    for m in MESHES:
        v = m["verts"].astype(np.float32); t = m["tris"].astype(np.uint32)
        items.append(dict(name=m["name"], group=m["group"], color=m["color"], ex=m["explode"].tolist(),
                          v=base64.b64encode(v.tobytes()).decode(), t=base64.b64encode(t.tobytes()).decode()))
    html = (OUT / "viewer_template.html").read_text().replace("/*DATA*/null", json.dumps(items))
    (OUT / "viewer.html").write_text(html)
    stats = dict(height_mm=Z_TORSO0 - 2.5 + TORSO["h"], z=dict(ankle=Z_ANKLE, knee=Z_KNEE, pitch=Z_PITCH, roll=Z_ROLL, yaw_horn=Z_YAWHORN, torso=Z_TORSO0))
    (OUT / "dims.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), f"meshes={len(MESHES)}", f"viewer={(OUT / 'viewer.html').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    build()
