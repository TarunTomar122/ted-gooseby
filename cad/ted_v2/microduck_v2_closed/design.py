"""Ted V2 'MicroDuck legs', CLOSED version (19 Dec): the thigh, foot and both hip brackets are closed shells in the Open
Duck Mini v2 style; the shin stays open. Everything below the CLOSED PARTS line is new; the *_open functions are the
microduck_v2 parts, kept for reference and for the stiffness comparison. Joint axes, link lengths and servo poses are
unchanged.

Original microduck_v2 notes: same ten STS3215, narrower hips and feet. All CAD in mm, world frame x forward, y left, z up.

Layout (left leg; the right leg is the mirror image):
- Hip yaw axes 42 mm apart (Ted V1: 56). The battery moves from between the yaw servos to a crosswise pocket at the back
  of the torso, and the yaw axes move 5.5 mm forward inside the torso to make room for it.
- Hip roll servo flipped (output horn to the rear, plugs to the front) so the rear of the roll bracket can be a closed box.
- Hip pitch servo flipped (output horn inboard, plugs outboard, as in hip_study) and hung 9.5 mm below the roll axis,
  38.5 mm outboard of it (V1: 50 mm, same height). The torso stays at the V1 height: the gap above the roll servo drops
  from 10 to 0.5 mm, which pays for the 9.5 mm drop.
- Knee and ankle servos flipped the same way (plugs outboard), knee and ankle on the pitch plane. The ankle servo rides
  in the shin (body up, as MicroDuck), not lying in the foot: the foot is a plate on a fork. Thigh 58, shin 55 (V1 66/50).
- Short foot (66 x 50) set 8.5 mm inward of the leg plane, TPU sole nearly flat with 2 mm rounded edges.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAD = HERE.parent.parent
sys.path.insert(0, str(CAD))
import build_cad as B  # noqa: E402
from build123d import Cone, Axis, Box, Cylinder, GeomType, Location, Part, Plane, Polygon, Pos, Rot, extrude, fillet  # noqa: E402

# ------------------------------------------------------------------ key numbers
Y = 21.0          # hip yaw / roll axis to robot centre (V1 28)
D = 38.5          # roll axis to the leg (pitch-knee-ankle) plane, sideways (V1 50)
H = 9.5           # pitch axis below the roll axis (V1 0)
YL = Y + D        # leg plane to robot centre (V1 78)
XS = 5.5          # yaw axes sit this far forward of their V1 place in the torso (room for the battery behind them)
TOP_GAP = B.GAP   # roll servo far end to the yaw plate (V1 10.0)

Z_A = 21.4        # ankle axis (V1 18.4): the ankle servo now rides in the shin, its near end swings over the foot plate
SHIN, THIGH = 55.0, 58.0   # V1 50 / 66; same pitch-to-ankle sum within 3 mm, pitch axis at the V1 height
Z_K = Z_A + SHIN
Z_P = Z_K + THIGH
assert abs(Z_P - B.Z_PITCH) < 1e-6
Z_R = Z_P + H
Z_YH = Z_R + B.L_FAR + TOP_GAP + B.TH + B.YAW_BOSS     # yaw horn plane
assert abs(Z_YH - B.Z_YAWHORN) < 1e-6, Z_YH             # same torso height as V1

YAW_HW = 13.5     # half width of the yaw bracket walls (V1 15.4): clears the other leg at opposing yaw
FOOT_L, FOOT_W = 105.0, 50.0   # 19 Dec: 66 -> 105 (sim sole box 61 -> 100 mm, V1 length): push survival 44 -> 83 % at 0.4 N.s, 9/10 gate
FOOT_IN = 8.5     # sole centre inward of the leg plane
FOOT_CX = -1.5    # sole centre ahead of the ankle axis (set so it sits ~8 mm ahead of the CoM in the home pose)
SOLE_T, SOLE_EDGE, SOLE_R = 5.0, 2.0, 8.0   # TPU sole (closed V2: 5.0 rocker, open V2: 2.5 flat), bottom edge round, plan corner
PLATE_Z0 = SOLE_T  # PLA foot plate from here up to PLATE_TOP
PLATE_TOP = 8.0    # open V2: 5.5. The ankle axis stays at Z_A: the plate has a window under the servo's near-end sweep
SOLE_SIDE_R = 3.5                 # closed sole: side (long) bottom edges rounded 3.5 mm (toe/heel ends: SOLE_EDGE)
INB_T = 1.5                       # closed foot: plate thickness inboard of the shoe (leg-to-leg clearance)
ROCK_FLAT, ROCK_UP = 20.0, 0.0   # flat sole (review 19 Dec: the 3 mm rocker tipped the robot at 1.5 N); >0 gives the rocker back
LAND_UP = 2.0                     # toe/heel land height over the plate top (19 Dec, long foot)
WIN_X, WIN_Y = 9.5, 17.0         # plate window (half sizes) under the ankle servo's near-end corners (they reach z 6.2)

LIMITS = dict(hip_yaw=(-20, 20), hip_roll=(-22, 22), hip_pitch=(-100, 15), knee=(-10, 85), ankle=(-55, 57.5))  # design ranges; checked in clearance.py


def servo_pose(name):
    """Left-leg servo frames, world: (mid, axis = output face direction, long = toward the far end)."""
    return {"yaw": ((0, Y, Z_YH + B.HORN), (0, 0, -1), (-1, 0, 0)),
            "roll": ((0, Y, Z_R), (-1, 0, 0), (0, 0, 1)),
            "pitch": ((0, YL, Z_P), (0, -1, 0), (-1, 0, 0)),
            "knee": ((0, YL, Z_K), (0, -1, 0), (0, 0, 1)),
            "ankle": ((0, YL, Z_A), (0, -1, 0), (0, 0, 1))}[name]   # body up, held in the shin (V1: lying in the foot)


JOINT_PT = {"yaw": (0, Y, Z_YH), "roll": (0, Y, Z_R), "pitch": (0, YL, Z_P), "knee": (0, YL, Z_K), "ankle": (0, YL, Z_A)}


def cframe(mid, ax, lg):
    """Location that takes the 'cradle frame' (servo axis = +y toward the output face, long direction = +z, shaft at the
    origin) into the world. B.cradle_y, B.boss_plate('y') and B.case_lands((0,0,0),(0,1,0),(0,0,1)) are drawn in it."""
    ax, lg = np.array(ax, float), np.array(lg, float)
    return Location(Plane(origin=tuple(float(v) for v in mid), x_dir=tuple(np.cross(ax, lg)), z_dir=tuple(lg)))


def block(x0, x1, y0, y1, z0, z1, r=0.0, axis=Axis.Z):
    s = Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)
    return fillet(s.edges().filter_by(axis), r) if r else s


def cradle(half_w=B.HW + B.T, top_t=B.T, lo=None):
    """B.cradle_y(0, L_FAR) with a chosen wall width and top plate thickness (cradle frame)."""
    zt = B.L_FAR + B.GAP
    lo = B.FAR_HOLE_OUT - 4.5 if lo is None else lo
    top = Pos(0, 0, zt + top_t / 2) * Box(2 * half_w, 2 * (B.HORN + B.TH), top_t)
    out = Pos(0, (B.CASE_OUT + B.HORN + B.TH) / 2, (zt + top_t + lo) / 2) * Box(2 * half_w, B.HORN + B.TH - B.CASE_OUT, zt + top_t - lo)
    rear = Pos(0, -(-B.CASE_REAR + B.HORN + B.TH) / 2, (zt + top_t + lo) / 2) * Box(2 * half_w, B.HORN + B.TH + B.CASE_REAR, zt + top_t - lo)
    part = top + out + rear
    add, cut = B.case_lands((0, 0, 0), (0, 1, 0), (0, 0, 1), lo)
    part = (part + add) - cut
    for sx in (-B.HOLE_W, B.HOLE_W):
        part -= B.hole_y(sx, B.LAND_OUT, B.HORN + B.TH, B.FAR_HOLE_OUT)
        part -= B.hole_y(sx, B.LAND_REAR, -(B.HORN + B.TH), B.FAR_HOLE_REAR)
    return part


def plug_cut(name, lo, hi):
    """Room for a servo's plugs, swept through joint angles lo..hi (degrees, MuJoCo joint sign) of the part that
    turns against it. The sweep is about the servo's own shaft; the sign is fixed by the shaft direction vs the joint."""
    mid, ax, lg = servo_pose(name)
    joint_axis = {"roll": (1, 0, 0), "pitch": (0, 1, 0), "knee": (0, 1, 0), "ankle": (0, 1, 0)}[name]
    s = float(np.dot(ax, joint_axis))          # +1 if the shaft points along the joint axis
    a, b = sorted((s * lo, s * hi))
    # the part turns +q about the joint axis, so the plugs turn -q relative to it, i.e. -s*q about the shaft
    a, b = sorted((-a, -b))
    return B.plug_sweep(mid, ax, lg, a - 2.0, hi=b + 2.0, step=1.25)   # 2 degrees past each limit


# ------------------------------------------------------------------ hip yaw bracket (holds the roll servo, bolts to the yaw horn)
def part_hip_yaw_open():
    mid, ax, lg = servo_pose("roll")
    cr = cradle(half_w=YAW_HW, top_t=B.TH, lo=B.FAR_HOLE_OUT - 6)
    # the narrow walls leave only 0.55 mm of skin beside the M2 head pockets: open the pockets out through the side
    for sx in (-B.HOLE_W, B.HOLE_W):
        xa, xb = sorted((sx, sx + np.sign(sx) * (YAW_HW + 2 - abs(sx))))
        for y0, y1, zc in ((B.HORN + B.TH - 4.25, B.HORN + B.TH + 1, B.FAR_HOLE_OUT),
                           (-(B.HORN + B.TH) - 1, -(B.HORN + B.TH) + 3.25, B.FAR_HOLE_REAR)):
            cr -= Pos((xa + xb) / 2, (y0 + y1) / 2, zc) * Box(xb - xa, y1 - y0, 2 * B.M2_CB)
    part = cframe(mid, ax, lg) * cr
    z0 = Z_YH - B.YAW_BOSS - B.TH
    plate = block(-B.HORN - B.TH, B.HORN + B.TH, Y - YAW_HW, Y + YAW_HW, z0, z0 + B.TH, 4.0)
    part += plate
    part += Pos(0, Y, Z_YH - B.YAW_BOSS / 2) * Cylinder(10.35, B.YAW_BOSS)
    for a, b in B.HORN_HOLES:
        part -= Pos(a, Y + b, z0 + 2) * Cylinder(B.M3H, 8)
        part -= Pos(a, Y + b, z0 - 1 + 1.75) * Cylinder(3.0, 3.5)    # head pocket 2.5 deep: low-head M3x5 (5.5 head) sit flush, 0.5 mm over the roll servo
    part -= Pos(0, Y, z0 + 2) * Cylinder(3.0, 8)                   # horn centre screw head r 2.69; 1.0 mm web to the pockets
    ys = [e for e in part.edges().filter_by(Axis.Z) if e.center().Z < z0 - 1 and abs(abs(e.center().Y - Y) - YAW_HW) < 0.01]
    try:
        part = fillet(ys, 1.5)          # round the wall corners that swing toward the other leg
    except Exception:
        pass
    return part


# ------------------------------------------------------------------ hip roll bracket (roll horns -> boxed cradle for the pitch servo)
def part_hip_roll_open():
    R0 = (0, Y, Z_R)
    w = B.HORN + B.TH
    bridge_top, bridge_bot = Z_R - 16.0, Z_R - 19.5
    parts = Part()
    for x0, x1 in ((B.HORN, w), (-w, -B.HORN)):                     # front (idler hub) and rear (output horn) plates
        disc = Pos((x0 + x1) / 2, Y, Z_R) * Rot(Y=90) * Cylinder(11.0, x1 - x0)
        strip = block(x0, x1, Y - 11, Y + 11, bridge_bot, Z_R)
        parts += disc + strip
    parts += block(-w, w, Y - 11, Y + 11, bridge_bot, bridge_top, 2.0)  # bridge under the roll servo's near end
    top0 = Z_R + (-H + B.HW) + 0.5                                     # top plate 0.5 over the pitch servo
    top1 = top0 + 3.5
    # top plate over the back of the pitch servo, from clear of the roll servo's swing out to the outer plate line
    parts += block(-B.L_FAR - B.GAP - B.T, -6.0, Y + 17.5, YL + w, top0, top1, 3.0)   # stops behind x=-6: the thigh plates rise in front at deep flexion
    # rear web on the output horn plate, run outboard over the pitch servo: the short, deep load path to the roll horn
    parts += block(-w, -B.HORN, Y - 6, YL + w, top0, Z_R + 14.0)
    parts += Pos(-(w + B.HORN) / 2, Y, Z_R) * Rot(Y=90) * Cylinder(11.0, B.TH)   # keep the disc round at the inner end
    # outer stiffening wall along the top plate edge (box section with the top plate and the outer cradle cheek)
    parts += block(-B.L_FAR - B.GAP - B.T, -B.HORN, YL + w - 3.0, YL + w, top0, Z_R + 14.0)
    # pitch cradle (far end), both cheeks + end wall, 4 x M2
    mid, ax, lg = servo_pose("pitch")
    parts += cframe(mid, ax, lg) * cradle()
    for a, b in B.HORN_HOLES + [(0, 0)]:                             # horn screws on both roll plates
        r = 3.5 if (a, b) == (0, 0) else B.M3H
        parts -= Pos(0, Y + a, Z_R + b) * Rot(Y=90) * Cylinder(r, 2 * w + 2)
    parts -= plug_cut("roll", *LIMITS["hip_roll"])
    return parts


# ------------------------------------------------------------------ thigh (pitch horns -> knee cradle)
def side_plate(y0, y1, z_axis, z_low, half_low):
    """Plate in the x-z plane from a horn disc (r 11) at z_axis down to z_low, widening to +-half_low (deeper section
    than V1's 22 mm strip), with the 4 M3 horn holes and the centre access hole. y0 < y1."""
    pts = [(-11.0, z_axis), (11.0, z_axis), (half_low, z_low), (-half_low, z_low)]
    prof = Plane.XZ * Polygon(*pts, align=None)
    body = Pos(0, y0, 0) * extrude(prof, amount=y1 - y0)   # Plane.XZ extrudes toward +y here
    body += Pos(0, (y0 + y1) / 2, z_axis) * Rot(X=90) * Cylinder(11.0, y1 - y0)
    return body - B.horn_holes((y0 + y1) / 2, y1 - y0, z_axis)


def part_thigh_open():
    mid, ax, lg = servo_pose("knee")
    zt = Z_K + B.L_FAR + B.GAP                                   # underside of the knee cradle's top plate
    part = cframe(mid, ax, lg) * cradle()
    for c0, c1 in ((B.HORN, B.HORN + B.TH), (-B.HORN - B.TH, -B.HORN)):
        part += side_plate(YL + c0, YL + c1, Z_P, zt + B.T, B.HW + B.T)
    part -= plug_cut("pitch", *LIMITS["hip_pitch"])
    return part


# ------------------------------------------------------------------ shin (knee horns -> ankle servo cradle)
def part_shin_open():
    mid, ax, lg = servo_pose("ankle")
    top = Z_A + B.L_FAR + B.GAP + B.T                        # top face of the ankle cradle
    part = cframe(mid, ax, lg) * cradle()
    for c0, c1 in ((B.HORN, B.HORN + B.TH), (-B.HORN - B.TH, -B.HORN)):
        part += side_plate(YL + c0, YL + c1, Z_K, top - 0.01, B.HW + B.T)
    part -= plug_cut("knee", *LIMITS["knee"])
    return part


# ------------------------------------------------------------------ foot + sole
def sole_outline(z0, z1, grow=0.0):
    cx, cy = FOOT_CX, YL - FOOT_IN
    return block(cx - FOOT_L / 2 - grow, cx + FOOT_L / 2 + grow, cy - FOOT_W / 2 - grow, cy + FOOT_W / 2 + grow, z0, z1, SOLE_R + grow)


FORK_HW = 13.0   # half length of the ankle fork plates where they meet the foot plate


def part_foot_open():
    """Foot plate + a fork on both ankle horns. No servo in the foot, so the sole can sit where the balance wants it."""
    plate = sole_outline(PLATE_Z0, PLATE_TOP)
    w = B.HORN + B.TH
    # tab under the outboard fork plate, where it overhangs the inset sole; it stays 2.5 mm above the floor
    plate += block(-FORK_HW - 3, FORK_HW + 3, YL + 10, YL + w, PLATE_Z0, PLATE_TOP, 3.0)
    part = plate
    for c0, c1 in ((B.HORN, w), (-w, -B.HORN)):
        part += side_plate(YL + c0, YL + c1, Z_A, PLATE_Z0 + 0.5, FORK_HW)
    y0 = YL - w                                                # gussets: inner fork plate to the foot plate
    for xe in (-FORK_HW, FORK_HW - 3.0):
        part += block(xe, xe + 3.0, y0 - 4.0, y0, PLATE_TOP - 0.01, PLATE_TOP + 6.0)
    part -= plug_cut("ankle", *LIMITS["ankle"])
    return part


def part_sole_open():
    s = sole_outline(0, SOLE_T)
    bottom = s.edges().group_by(Axis.Z)[0]
    return fillet(bottom, SOLE_EDGE)


# ------------------------------------------------------------------ torso (V1 parts; base and deck changed)
BAT = dict(x=(-53.0, -33.0), y=(-37.0, 37.0), z=(0.0, 38.0))   # torso frame, z from ZB


def part_torso_base():
    """V1 base plate with the yaw servos at y = +-Y, x + XS, the battery crosswise at the back (torso frame, before the
    -XS shift)."""
    x0, x1, hw, wall = B.TORSO["x0"], B.TORSO["x1"], B.TORSO["half_w"], B.TORSO["wall"]
    ZB = B.ZB
    z0 = ZB - 2.5
    plate = Pos((x0 + x1) / 2, 0, z0 + 1.25) * Box(x1 - x0, 2 * hw, 2.5)
    plate = fillet(plate.edges().filter_by(Axis.Z), 14.0)
    for sy in (Y, -Y):
        cx = XS
        plate -= Pos(cx, sy, z0 + 1.25) * Cylinder(11.5, 4)
        rim = B.RIM_OUT - B.CASE_FACE
        land = Pos(cx - (B.L_FAR - B.L_NEAR) / 2, sy, ZB - rim / 2) * Box(B.L_FAR + B.L_NEAR, 2 * (B.HW + B.CLR_W), -rim)
        land -= Pos(cx, sy, ZB) * Cylinder(11.5, 4)
        plate += land
        xa = B.LABEL_X0 - B.POCKET_W
        plate -= Pos(cx - (xa + B.L_FAR + 1) / 2, sy, ZB + (-rim - B.POCKET_D) / 2 + 0.05) * \
            Box(B.L_FAR + 1 - xa, 2 * (B.LABEL_HW + B.POCKET_W), -rim + B.POCKET_D + 0.1)
        for dx in (8.30, B.FAR_HOLE_OUT):
            for dy in (-B.HOLE_W, B.HOLE_W):
                plate -= Pos(cx - dx, sy + dy, ZB) * Cylinder(B.M2H, 10)
                cb_top = ZB - rim - B.M2_UNDER
                plate -= Pos(cx - dx, sy + dy, (z0 - 1 + cb_top) / 2) * Cylinder(B.M2_CB, cb_top - z0 + 1)
                if dx < 20:
                    ang = math.degrees(math.atan2(dy, -dx))
                    plate -= Pos(cx, sy, ZB) * Rot(Z=ang) * Pos(12.2, 0, 0) * Box(2.2, 2 * B.M2H, 10)
        s = 1 if sy > 0 else -1
        # closed: bus cable hole 12 x 9 mm, r2.5 corners (an STS3215 plug passes any way round; V2 open: 8 x 8). It moves
        # back and out to sit outside the yaw bracket's swept circle (r 26.4 about the yaw axis; hole >= 29.0) and
        # clear of the pillar, so the bracket never passes under the cable. A 3 mm slot runs out to the plate edge so a
        # plugged-in cable slides in sideways.
        plate -= block(CAB_X[0], CAB_X[1], min(s * CAB_Y[0], s * CAB_Y[1]), max(s * CAB_Y[0], s * CAB_Y[1]), z0 - 1, z0 + 4, 2.5)
        plate -= block(CAB_SLOT[0], CAB_SLOT[1], min(s * (CAB_Y[1] - 1), s * (hw + 1)), max(s * (CAB_Y[1] - 1), s * (hw + 1)), z0 - 1, z0 + 4)
    yaw_walls = Part()
    for sy in (Y, -Y):
        xa, xb_ = XS - B.L_FAR - B.CLR - 2.5, XS - 16.0
        for sw in (1, -1):
            yw = sy + sw * (B.HW + B.CLR_W + 1.25)
            yaw_walls += Pos((xa + xb_) / 2, yw, ZB + 5) * Box(xb_ - xa, 2.5, 10)
        yaw_walls += Pos(XS + B.L_NEAR + B.CLR + 1.25, sy, ZB + 5) * Box(2.5, 2 * B.HW, 10)
    # battery pocket: side stops and two strap slots (strap runs under the plate, behind the yaw brackets' sweep)
    bat = Part()
    for s in (1, -1):
        bat += Pos((BAT["x"][0] + 1 + BAT["x"][1] - 1) / 2, s * (BAT["y"][1] + 1.25 + 0.5), ZB + 5) * Box(BAT["x"][1] - BAT["x"][0] - 2, 2.5, 10)
    xb = x0 + wall
    bwall = Pos(xb + 1.25, 0, ZB + 43) * Box(2.5, 88, 86)
    bwall -= Pos(xb + 1.25, -35, ZB + B.SWITCH_Z) * Rot(Y=90) * Cylinder(3.1, 6)
    ledges = Part()
    for sgn in (1, -1):
        for ya, yb in ((38, 46),):                       # V1's inner ledges (10-18) would block the battery: dropped
            ledges += Pos(xb + 2.5 + 3.0, sgn * (ya + yb) / 2, B.ZD - 1.5) * Box(6, yb - ya, 3)
    pillars = Part()
    px, py = B.PILLAR_X, B.PILLAR_Y
    for sgn in (1, -1):
        pil = Pos((px[0] + px[1]) / 2, sgn * (py[0] + py[1]) / 2, ZB + 47.25) * Box(px[1] - px[0], py[1] - py[0], 94.5)
        pil += Pos((px[0] + px[1]) / 2, sgn * (py[0] - 2), B.ZD - 1.5) * Box(px[1] - px[0], 4, 3)
        for zs in (ZB + 76, ZB + 88):
            pil -= Pos((px[0] + px[1]) / 2, sgn * 56, zs) * Rot(Y=90) * Cylinder(B.M2H, px[1] - px[0] + 2)
            cb1 = px[1] - B.M2_UNDER
            pil -= Pos((px[0] - 1 + cb1) / 2, sgn * 56, zs) * Rot(Y=90) * Cylinder(B.M2_CB, cb1 - px[0] + 1)
        top = [e for e in pil.edges().filter_by(Axis.X) if abs(e.center().Y) > py[1] - 0.5 and e.center().Z > ZB + 94]
        pillars += fillet(top, 9.0)
    fposts = Part()
    for sgn in (1, -1):
        fposts += Pos(28.5, sgn * 13, ZB + B.ZD / 2 - ZB / 2) * Box(5, 4, B.ZD - ZB)
    lip = fillet((Pos((x0 + x1) / 2, 0, ZB + 2) * Box(x1 - x0 - 2 * wall - 0.6, 2 * hw - 2 * wall - 0.6, 3)).edges().filter_by(Axis.Z), 9.7)
    lip -= fillet((Pos((x0 + x1) / 2, 0, ZB + 2) * Box(x1 - x0 - 2 * wall - 4.6, 2 * hw - 2 * wall - 4.6, 4)).edges().filter_by(Axis.Z), 7.7)
    base = plate + yaw_walls + bat + bwall + ledges + pillars + fposts + lip
    for sgn in (1, -1):                                  # closed: the cable slot also cuts the shell-locating lip
        base -= block(CAB_SLOT[0], CAB_SLOT[1], min(sgn * (CAB_Y[1] - 1), sgn * (hw + 1)), max(sgn * (CAB_Y[1] - 1), sgn * (hw + 1)), z0 - 1, ZB + 4)
    for sgn in (1, -1):                                  # closed: yaw zero-pin holes (3 mm pin from the yaw bracket tab)
        base -= Pos(ZERO_PIN["yaw"][0] + XS, sgn * ZERO_PIN["yaw"][1], z0 + 1.25) * Cylinder(1.7, 6)
    for s in (1, -1):                                    # strap slots, 10 mm Velcro, just outside the battery ends
        base -= Pos(-42.5, s * (BAT["y"][1] + 4.6), z0 + 1.25) * Box(11, 2.6, 4)
    for hx, hy in DECK_SCREWS:
        base -= Pos(hx, hy, B.ZD - 2.5) * Cylinder(B.M2_PILOT, 5.01)
    return base


CAB_X, CAB_Y, CAB_SLOT = (-28.5, -16.5), (40.0, 49.0), (-21.0, -18.0)   # torso frame (before the -XS shift)
DECK_SCREWS = tuple(p for p in B.DECK_SCREWS if p not in ((-50.5, 14), (-50.5, -14)))
PI_DX, DRV_DX, BUCK_DX = 6.0, 6.5, 6.1
BUCK_DY = 0.0


def part_deck():
    x0, x1, hw, wall = B.TORSO["x0"], B.TORSO["x1"], B.TORSO["half_w"], B.TORSO["wall"]
    ZD, DT, ZDT = B.ZD, B.DECK_T, B.ZDT
    xa, xb = x0 + wall + 2.5 + 0.4, x1 - wall - 0.4
    ya = hw - wall - 0.4
    deck = Pos((xa + xb) / 2, 0, ZD + DT / 2) * Box(xb - xa, 2 * ya, DT)
    deck = fillet(deck.edges().filter_by(Axis.Z), 11.0)
    deck -= Pos((xa - 2 + BAT["x"][1] + 0.5) / 2, 0, ZD + DT / 2) * Box(BAT["x"][1] + 0.5 - xa + 2, 2 * (BAT["y"][1] + 0.75), DT + 2)  # battery lifts out here
    deck = fillet([e for e in deck.edges().filter_by(Axis.Z) if e.center().X > BAT["x"][1] and abs(e.center().Y) < BAT["y"][1] + 1], 3.0)
    for sgn in (1, -1):
        deck -= Pos((B.PILLAR_X[0] + B.PILLAR_X[1]) / 2, sgn * 57, ZD + DT / 2) * Box(B.PILLAR_X[1] - B.PILLAR_X[0] + 0.8, 12.8, DT + 2)
    stand = Part()
    for hx, hy in [(x + PI_DX, y) for x in (-34.5, 23.5) for y in (23.5, 46.5)] + [(x + DRV_DX, y) for x in (-36.5, 0.5) for y in (-47.5, -19.5)]:
        stand += Pos(hx, hy, ZDT + 1.5) * Cylinder(2.6, 3.0)
        stand -= Pos(hx, hy, ZDT + 1.5) * Cylinder(B.M2_PILOT, 3.2)
    for hx, hy in DECK_SCREWS:
        deck -= Pos(hx, hy, ZD + DT / 2) * Cylinder(B.M2H, DT + 2)
    return deck + stand


def electronics():
    """V1 boxes with the battery crosswise at the back and the boards moved forward (torso frame, before the -XS shift)."""
    out = []
    ZB = B.ZB
    for name, c, s, col, kind in B.electronics():
        c, s = list(c), list(s)
        if name.startswith("2S"):
            c = [sum(BAT["x"]) / 2, 0.0, ZB + sum(BAT["z"]) / 2]
            s = [BAT["x"][1] - BAT["x"][0], BAT["y"][1] - BAT["y"][0], BAT["z"][1] - BAT["z"][0]]
        elif name.startswith("battery leads"):
            c, s = [sum(BAT["x"]) / 2, -(BAT["y"][1] + 5.0), ZB + 17], [18, 10, 26]
        elif name.startswith("Raspberry") or name.startswith("Pi GPIO"):
            c[0] += PI_DX
        elif name.startswith("Waveshare") or name.startswith("driver board"):
            c[0] += DRV_DX
        elif name.startswith("Mini560"):
            c[0] += BUCK_DX
            c[1] += BUCK_DY
        out.append((name, tuple(c), tuple(s), col, kind))
    return out


TORSO_SHIFT = (-XS, 0, 0)   # torso parts are drawn in V1 torso coordinates; this puts the yaw axes at x = 0


# ================================================================== CLOSED PARTS (Open Duck Mini v2 style, 19 Dec)
from shapely.geometry import Point as SPoint, Polygon as SPoly, box as sbox  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

W = B.HORN + B.TH          # 21.7: horn plate outer face from the servo mid-plane


def _pts(ring):
    return [(float(x), float(y)) for x, y in list(ring.coords)[:-1]]


def _polys(poly):
    poly = poly.simplify(0.02)
    ps = [poly] if poly.geom_type == "Polygon" else [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
    return [p for p in ps if p.area > 0.3]


def _prism(ring, plane, h):
    """Extrude a closed ring on plane by h, whichever way the ring winds; returns the solid spanning 0..h along the
    plane's +normal-free axis (callers place it)."""
    from shapely.geometry.polygon import orient
    pts = _pts(orient(SPoly(ring), 1.0).exterior)
    return extrude(plane * Polygon(*pts, align=None), amount=h)


def _place(s, axis, lo):
    bb = s.bounding_box()
    d = lo - {"x": bb.min.X, "y": bb.min.Y, "z": bb.min.Z}[axis]
    return Pos(*{"x": (d, 0, 0), "y": (0, d, 0), "z": (0, 0, d)}[axis]) * s


def xz_solid(poly, y0, y1):
    """shapely polygon in the (x, z) plane -> prism from y0 to y1 (holes kept)."""
    out = None
    for p in _polys(poly):
        s = _place(_prism(p.exterior, Plane.XZ, y1 - y0), "y", y0)
        for h in p.interiors:
            s -= _place(_prism(h, Plane.XZ, y1 - y0 + 2), "y", y0 - 1)
        out = s if out is None else out + s
    return out


def xy_solid(poly, z0, z1):
    out = None
    for p in _polys(poly):
        s = _place(_prism(p.exterior, Plane.XY, z1 - z0), "z", z0)
        for h in p.interiors:
            s -= _place(_prism(h, Plane.XY, z1 - z0 + 2), "z", z0 - 1)
        out = s if out is None else out + s
    return out


def rrect(x0, y0, x1, y1, r):
    return sbox(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, resolution=6)


def sector(cx, cz, a0, a1, R=250.0):
    a = np.radians(np.linspace(a0, a1, 64))
    return SPoly([(cx, cz)] + [(cx + R * np.cos(t), cz + R * np.sin(t)) for t in a])


def cradle_screw_cuts():
    """The four case-screw holes + counterbores of cradle() (cradle frame), to re-cut after material is added."""
    cut = Part()
    for sx in (-B.HOLE_W, B.HOLE_W):
        cut += B.hole_y(sx, B.LAND_OUT, B.HORN + B.TH, B.FAR_HOLE_OUT)
        cut += B.hole_y(sx, B.LAND_REAR, -(B.HORN + B.TH), B.FAR_HOLE_REAR)
    return cut


# ------------------------------------------------------------------ thigh: knee box + "drumstick" shell
KB_LO = 15.5         # knee box bottom above the knee axis: the shin plates reach Z_K+13.9 at 85 deg knee
KB_OUT_LO = 19.0     # outboard cheek bottom: above the knee plugs (top at Z_K+17.2), which stay open
DS_R = 22.3          # drumstick radius about the hip pitch axis (pitch plugs sweep out to r 19.8: rim 20.3..22.3)
DS_Y0 = 22.2         # drumstick rim starts 0.5 outboard of the roll bracket's outer face (YL+21.7)
DS_SKIN, DS_T = 32.0, 2.0   # skin inner face from the leg plane (plug keep-outs end at YL+30.2), wall thickness
DS_EDGE = 5.0        # outer round where the side cap's face meets its rim (inner round DS_EDGE - DS_T keeps the 2 mm wall)
KB_HW, KB_R = 15.4, 5.4      # knee box half width (x) and outer corner round; the cavity corners are KB_R - 2.4


DS_KNEE = [(sx * (KB_HW - KB_R), z, KB_R) for sx in (1, -1) for z in (Z_K + 12.0 + KB_R, Z_K + 42.0 - KB_R)]


def drumstick_outline():
    hip = SPoint(0, Z_P).buffer(DS_R, resolution=48)
    knee = unary_union([SPoint(x, z).buffer(r, resolution=24) for x, z, r in DS_KNEE])
    return unary_union([hip, knee]).convex_hull


def drumstick_prism(grow, y0, y1, r_edge):
    """Arc-exact drumstick outline (hull of the hip circle and the knee corner circles) grown by `grow`, extruded over
    y0..y1, with its y1 edges rounded r_edge."""
    c = [(0.0, Z_P, DS_R + grow)] + [(x, z, r + grow) for x, z, r in DS_KNEE]
    s = _place(extrude(Plane.XZ * _hull(c), amount=y1 - y0), "y", y0)
    if r_edge > 0:
        s = fillet([e for e in s.edges() if abs(e.center().Y - y1) < 1e-6], r_edge)
    return s


def side_plate_pts(y0, y1, pts, z_axis):
    prof = SPoly(pts).union(SPoint(0, z_axis).buffer(11.0, resolution=24))
    return xz_solid(prof, y0, y1) - B.horn_holes((y0 + y1) / 2, y1 - y0, z_axis)


COVER_SCREWS = [(9.0, Z_P - 17.0), (-6.5, Z_P - 19.5)]   # M2 x 8 self-tappers, cover -> pilot bosses on the outboard plate
COVER_RIBS = (3.0, -2.0)        # x of the cover's two 1.5 mm ribs (vertical, landing on the outboard plate / knee cheek)
DS_SKIN_C = 33.0                # cover skin inner face from the leg plane: 2.8 mm past the plug keep-outs (cable bend room)
DS_EDGE_C = 5.0                 # cover outer edge round (inner 3 keeps the 2 mm wall); 8 would exceed the 5.4 knee corners
DS_KNEE_C = [(x, Z_K + 13.9 if z < Z_K + 30 else z, r) for x, z, r in DS_KNEE]   # cover reaches 3.5 lower: wraps the knee plugs
PITCH_SLOT = (60.0, 203.0)      # (fixed 19 Dec recheck: 150..265 was sign-flipped) pitch cable slot along the cover rim: the cable
                                # stays put while the thigh turns through 115 deg
SLOT_DEPTH = 5.0                # slot depth into the rim from its open (inboard) edge
KNEE_NOTCH_HW = 6.0             # 12 mm notch in the bottom rim: knee horn screw head (knee 11..79 deg) and knee->ankle cable


def cover_prism(grow, y0, y1, r_edge):
    c = [(0.0, Z_P, DS_R + grow)] + [(x, z, r + grow) for x, z, r in DS_KNEE_C]
    s = _place(extrude(Plane.XZ * _hull(c), amount=y1 - y0), "y", y0)
    if r_edge > 0:
        s = fillet([e for e in s.edges() if abs(e.center().Y - y1) < 1e-6], r_edge)
    return s


APRON_R = 18.6     # apron hip radius: 2 mm over the r 16.6 servo sweep. Not DS_R (22.3): a 22.3 front corner swings up
                   # into the own yaw bracket at pitch -100 with roll > 14 deg; 18.6 stays below the idler pad (r 20)


def thigh_apron(ztop):
    """Full-width front apron: the thigh outline (hip circle r APRON_R + the knee corner circles) between the horn plates
    over the 262..367 deg sector (235 in the review: the pitch servo case corner reaches 252 deg at +15 pitch) (front and below the pitch axis), above the knee box, minus the pitch servo's near-end
    sweep (r 16.6). It ties the two horn plates together under the servo (z ~ 116-121) and closes the thigh's front;
    front-inboard edge round 4. The outboard cover (r 22.3) stands proud of it by up to 3.7 mm."""
    y0, y1 = YL - W, YL + W
    c = [(0.0, Z_P, APRON_R)] + list(DS_KNEE)
    a = _place(extrude(Plane.XZ * _hull(c), amount=y1 - y0), "y", y0)
    a = fillet([e for e in a.edges() if abs(e.center().Y - y0) < 1e-6], 4.0)     # front-inboard round (whole loop, then clipped)
    sec = sector(0, Z_P, 262, 367).intersection(sbox(-60, ztop - 0.5, 60, Z_P + 60))
    a = a & xz_solid(sec, y0 - 1, y1 + 1)
    a -= Pos(0, YL, Z_P) * Rot(X=90) * Cylinder(16.6, 2 * W + 2)
    # hollow between the plates: 2 mm front skin + 2 mm web hugging the servo sweep (r 16.6..18.6), not a solid block
    ci = [(0.0, Z_P, APRON_R - 2.0)] + [(x, z, r - 2.0) for x, z, r in DS_KNEE]
    inner = _place(extrude(Plane.XZ * _hull(ci), amount=2 * B.HORN), "y", YL - B.HORN)
    a -= inner - Pos(0, YL, Z_P) * Rot(X=90) * Cylinder(18.6, 2 * W + 4)
    return a


def part_thigh():
    mid, ax, lg = servo_pose("knee")
    zt = Z_K + B.L_FAR + B.GAP                 # underside of the knee cradle's top plate (the thigh's floor)
    ztop = zt + B.T
    loc = cframe(mid, ax, lg)
    part = loc * cradle()
    pts = [(-11.0, Z_P), (11.0, Z_P), (15.4, Z_P - 10.0), (15.4, ztop), (-15.4, ztop)]
    for c0, c1 in ((B.HORN, W), (-W, -B.HORN)):
        part += side_plate_pts(YL + c0, YL + c1, pts, Z_P)
    part += thigh_apron(ztop)
    # knee box: front, back and both cheeks around the knee servo body, rounded corners, two small vents at the back
    box = xy_solid(rrect(-KB_HW, YL - W, KB_HW, YL + W, KB_R), Z_K + KB_LO, ztop)
    box -= xy_solid(rrect(-13.0, YL - 17.0, 13.0, YL + B.HORN, KB_R - 2.4), Z_K + KB_LO - 1, zt + 0.01)
    box -= block(-13.0, 13.0, YL + 16.0, YL + W + 1, Z_K + KB_LO - 1, Z_K + KB_OUT_LO)
    for zv in (Z_K + 24.0, Z_K + 29.0):
        box -= block(-16.5, -12.0, YL - 5.0, YL + 5.0, zv - 0.75, zv + 0.75)
    try:   # 2.5 mm round on the knee box's bottom outer edge
        box = fillet([e for e in box.edges() if abs(e.center().Z - (Z_K + KB_LO)) < 1e-6 and
                      (abs(e.center().X) > 13.3 or e.center().Y < YL - 17.3) and e.center().Y < YL + 15.0], 2.0)
    except Exception as ex:          # noqa: BLE001
        print("knee box bottom round failed:", ex)
    part += box
    # pilot bosses for the removable cover (outboard plate / knee cheek out to the cover skin)
    for x, z in COVER_SCREWS:
        bo = Pos(x, YL + (W - 0.1 + DS_SKIN_C - 0.1) / 2, z) * Rot(X=90) * Cylinder(2.7, DS_SKIN_C - W)
        part += bo
        part -= Pos(x, YL + DS_SKIN_C - 3.5, z) * Rot(X=90) * Cylinder(B.M2_PILOT, 7.2)
    # re-cut what the new material covered: horn holes, knee case screws and their counterbores
    for a, b in B.HORN_HOLES:
        part -= Pos(a, YL + 27.0, Z_P + b) * Rot(X=90) * Cylinder(B.M3H, 20.0)
    part -= Pos(0, YL + 27.0, Z_P) * Rot(X=90) * Cylinder(3.5, 20.0)
    part -= loc * cradle_screw_cuts()
    for sx in (-B.HOLE_W, B.HOLE_W):
        y0 = YL + B.LAND_REAR * -1 + B.M2_UNDER
        y1 = YL + W + 1.0
        part -= Pos(sx, (y0 + y1) / 2, Z_K + B.FAR_HOLE_REAR) * Rot(X=90) * Cylinder(B.M2_CB, y1 - y0)
    part -= head_seats("pitch", YL + W, +1)
    part -= plug_cut("pitch", *LIMITS["hip_pitch"])
    # pitch zero pin: through the outboard plate into the pitch servo's spare near M2 hole (cover off)
    xp, zp, dp = ZERO_PIN["pitch"]
    part -= Pos(xp, YL + B.HORN + 10.0, zp) * Rot(X=90) * Cylinder(dp / 2 + 0.2, 22.0)
    part -= mark_y(-0.4, 0.4, Z_K + KB_LO + 2.5, Z_K + KB_LO + 6.5, YL - W, 1)
    return part


def part_thigh_cover():
    """Removable outboard cover ('drumstick'): 2 mm shell with no openings in its face, a 5 mm cable slot along the
    rim from 150 to 265 deg (pitch cable) and a 12 mm notch in the bottom rim (knee horn screw head, knee->ankle cable), two 1.5 mm ribs landing on the outboard plate, two flush countersunk M2 x 8 into the
    thigh's pilot bosses. Take it off to reach the pitch idler screws, the knee case screws, both plugs and the pitch
    zero pin. It wraps the knee plugs (keep-out ends at YL+30.2, skin inside at YL+33)."""
    y0 = YL + DS_Y0
    cap = cover_prism(0.0, y0, YL + DS_SKIN_C + DS_T, DS_EDGE_C)
    cap -= cover_prism(-DS_T, y0 - 1.0, YL + DS_SKIN_C, DS_EDGE_C - DS_T)
    for x in COVER_RIBS:
        rib = block(x - 0.75, x + 0.75, YL + W + 0.1, YL + DS_SKIN_C + 0.5, Z_K + KB_OUT_LO + 2.0, Z_P - 12.5)
        cap += rib & cover_prism(-DS_T + 0.3, y0 - 1.0, YL + DS_SKIN_C + 0.5, 0.0)
    # pitch cable slot: the rim wall itself (outline band) inside the 150..265 deg sector, SLOT_DEPTH in from the open edge
    c_out = [(0.0, Z_P, DS_R)] + list(DS_KNEE_C)
    outl = unary_union([SPoint(x, z).buffer(r, resolution=48) for x, z, r in c_out]).convex_hull
    band = outl.buffer(1.0).difference(outl.buffer(-(DS_T + 0.5)))
    slot = band.intersection(sector(0, Z_P, *PITCH_SLOT)).buffer(-1.0).buffer(1.0, resolution=8)
    cap -= xz_solid(slot, y0 - 1.0, y0 + SLOT_DEPTH)
    # bottom rim notch, 12 mm wide, through the full 2 mm rim, corners rounded 1
    zb = min(z - r for _, z, r in DS_KNEE_C)
    cap -= block(-KNEE_NOTCH_HW, KNEE_NOTCH_HW, y0 - 1.0, YL + 31.0, zb - 1.5, zb + DS_T + 0.5, 1.0, Axis.Y)
    for x, z in COVER_SCREWS:
        cap -= Pos(x, YL + DS_SKIN_C + 1.0, z) * Rot(X=90) * Cylinder(B.M2H, 4.0)
        cap -= Pos(x, YL + DS_SKIN_C + DS_T - 0.6, z) * Rot(X=-90) * Cone(B.M2H, 2.15, 1.2 + 0.01)
        cap -= Pos(x, YL + DS_SKIN_C - 1.0, z) * Rot(X=90) * Cylinder(2.95, 2.01)    # boss socket (0.25 clearance)
    return cap


def head_seats(name, face_y, outward):
    """Flat seats for the four M3 horn/idler screw heads (head envelope 5.5 x 2.5, cut 6.2 x 2.8 outward from the
    plate face at face_y). outward = +1 if the heads stand at y > face_y."""
    _, zj = {"pitch": (0, Z_P), "knee": (0, Z_K), "ankle": (0, Z_A)}[name]
    cut = Part()
    for a, b in B.HORN_HOLES:
        y0, y1 = sorted((face_y, face_y + outward * 2.8))
        cut += Pos(a, (y0 + y1) / 2, zj + b) * Rot(X=90) * Cylinder(3.1, y1 - y0 + 0.01)
    return cut


# ------------------------------------------------------------------ zero pins and marks
# Each joint gets a pin that only goes in at the calibration zero (legs straight, the pose of the zero jigs).
# yaw, roll: 3 mm pins through two printed parts. pitch, knee, ankle: no printed part of the servo holder lies beside the
# horn plates at zero, so the pin goes through the horn-side plate into the servo case's spare M2 hole (the near case
# hole, 8.25 mm from the shaft; the cradles only use the far holes). Use an M2 screw or a 2 mm pin there.
ZERO_PIN = {
    "yaw": (3.0, Y + 18.0, 3.0),            # (x, y) world, vertical: yaw box side tab -> torso base plate
    "roll": (Y, Z_R + 12.5, 3.0),           # (y, z), along x: yaw box rear lug -> roll bracket rear plate boss
    "pitch": (-8.25, Z_P - 10.25, 2.0),     # (x, z), along y: thigh outboard plate -> pitch servo back-face spare hole
    "knee": (10.25, Z_K + 8.25, 2.0),       # (x, z), along y: shin inboard plate lobe -> knee servo output-face spare hole
    "ankle": (10.25, Z_A + 8.25, 2.0),      # (x, z), along y: foot inboard wall lobe -> ankle servo output-face spare hole
}


def pin_y(key, y0, y1):
    x, z, d = ZERO_PIN[key]
    return Pos(x, (y0 + y1) / 2, z) * Rot(X=90) * Cylinder(d / 2 + 0.2, abs(y1 - y0))


def mark_y(x0, x1, z0, z1, face_y, inward):
    """0.8 mm wide, 0.6 mm deep zero-mark groove in a face normal to y (inward = +1 if the material is at y > face_y)."""
    return block(x0, x1, min(face_y - inward * 1.0, face_y + inward * 0.6), max(face_y - inward * 1.0, face_y + inward * 0.6), z0, z1)


def part_shin():
    """Open V2 shin, plus the knee zero-pin lobe on the inboard plate and zero marks (knee and ankle)."""
    part = part_shin_open()
    x, z, _ = ZERO_PIN["knee"]
    lobe = _place(extrude(Plane.XZ * _hull([(0.0, Z_K, 11.0), (x, z, 3.3)]), amount=B.TH), "y", YL - W)
    part += lobe - B.horn_holes(YL - W + B.TH / 2, B.TH, Z_K)
    part -= pin_y("knee", YL - W - 1, YL - B.HORN + 1)
    part -= mark_y(-0.4, 0.4, Z_K - 15.0, Z_K - 11.0, YL - W, 1)          # knee mark (thigh has the partner)
    part -= mark_y(-0.4, 0.4, Z_A + 24.5, Z_A + 28.5, YL - W, 1)          # ankle mark (foot has the partner)
    return part


# ------------------------------------------------------------------ foot: Open Duck wedge shoe on a rocker sole
def _hull(circles):
    from build123d import Circle, make_hull
    return make_hull([e for (x, z, r) in circles for e in (Pos(x, z) * Circle(r)).edges()])


def shoe_side(y0, y1, inboard):
    """One side wall of the shoe: heel cup, fork arm and toe as one convex hull, outer edges rounded 3 mm."""
    c = shoe_hull_circles()                               # the zero-pin hole (r 13.2 from the axis) is inside the dome
    s = _place(extrude(Plane.XZ * _hull(c), amount=y1 - y0), "y", y0)
    yo = y0 if inboard else y1
    edges = [e for e in s.edges() if abs(e.center().Y - yo) < 1e-6 and e.center().Z > PLATE_TOP - 0.5]
    try:
        s = fillet(edges, 3.0)
    except Exception:
        s = fillet(edges, 1.5)
    s &= shoe_outline(PLATE_Z0, 60.0)          # the dome circle reaches below the plate: stop at the plate bottom, round in plan
    return s - B.horn_holes((y0 + y1) / 2, y1 - y0, Z_A)


SHOE_X = (FOOT_CX - FOOT_L / 2, FOOT_CX + FOOT_L / 2)    # -34.5 .. 31.5
SHOE_Y = (YL - FOOT_IN - FOOT_W / 2, YL + W)             # 26 .. 81.2: the plate now runs out under the outboard wall
SHOE_R = 8.0
SOLE_INSET = 0.5                                         # sole outline = shoe bottom outline inset 0.5 all round


def shoe_outline(z0, z1, grow=0.0):
    return block(SHOE_X[0] - grow, SHOE_X[1] + grow, SHOE_Y[0] - grow, SHOE_Y[1] + grow, z0, z1, SHOE_R + grow)


SHOE_DOME = 23.5   # shoe top line about the ankle axis: 3.1 mm over the swept ankle plugs (r 20.4), 1 mm inside the
                   # shin cradle's r 24.5 sweep


def shoe_hull_circles():
    """Side profile of the shoe (x, z, r), the same on both walls: one smooth top line, highest over the ankle (a dome of
    r SHOE_DOME about the axis), easing down by tangent lines to a rounded heel (top 17.5) and a rounded 12.5 mm toe.
    The ankle horn hub, its M3 holes and the zero-pin hole all sit inside this line."""
    dx = 0.0    # 19 Dec: the approved dome shoe keeps its 66 mm walls; the longer plate + sole run out past it as a low flat
                # toe and heel (dx = (FOOT_L - 66) / 2 stretched the walls into a tall triangle "tent", rejected before)
    return [(0.0, Z_A, SHOE_DOME), (-29.5 - dx, 13.0, 4.5), (-31.3 - dx, 8.0, 3.7), (28.0 + dx, 8.5, 4.0)]   # low heel/toe circles reach past
    # the plate outline, so the walls run flush down its heel and toe faces (no ledge)


def shoe_cells(grow=0.0):
    """x-z outlines of the heel cup and the toe box (see part_foot); grow > 0 pushes the outer line past the shoe line."""
    from shapely import wkt
    env = wkt.loads((HERE / "ankle_envelope.wkt").read_text()).buffer(1.0)
    hull = unary_union([SPoint(x, z).buffer(r + grow, resolution=32) for x, z, r in shoe_hull_circles()]).convex_hull
    reg = hull.difference(env).intersection(sbox(-60, PLATE_Z0 + 0.3, 60, 80)).buffer(-1.5).buffer(1.5, resolution=8)
    return [g.simplify(0.05) for g in getattr(reg, "geoms", [reg]) if g.area > 20.0]


def ankle_plug_arc():
    """One clean arc pocket for the ankle plugs on the outboard wall (replaces the stepped union of swept boxes): a
    sector about the ankle axis, from just inside the plugs' inner radius outward, that contains the plug keep-out
    swept over the ankle range (+2 deg). The outboard wall keeps the hub (horn screws) and everything below."""
    pc = plug_cut("ankle", *LIMITS["ankle"])
    v = np.array([[q.X, q.Y, q.Z] for q in pc.vertices()])
    a = (np.degrees(np.arctan2(v[:, 2] - Z_A, v[:, 0])) + 90.0) % 360.0 - 90.0    # the sweep lies in -90..270
    r = np.hypot(v[:, 0], v[:, 2] - Z_A)
    a0, a1 = a.min() - 1.5, a.max() + 1.5
    # an open U-notch from the top (no hoop over it): the sector over the swept plugs runs out through the shoe line. The
    # notch bottom is the old window bottom (r 9.8 about the axis, over the horn hub); the wall's corners at the notch
    # edges and the notch bottom corners are rounded R2 in the side profile.
    hull = unary_union([SPoint(x, z).buffer(rr, resolution=32) for x, z, rr in shoe_hull_circles()]).convex_hull
    notch = SPoint(0, Z_A).buffer(60.0, resolution=64).difference(SPoint(0, Z_A).buffer(max(r.min() - 0.6, 9.8), resolution=64))
    notch = notch.intersection(sector(0, Z_A, a0, a1)).difference(unary_union(shoe_cells()).buffer(0.5))
    wall = hull.difference(notch).buffer(-2.0, resolution=16).buffer(2.0, resolution=16)     # R2 on the notch-edge corners
    wall = wall.buffer(2.0, resolution=16).buffer(-2.0, resolution=16)                      # R2 in the notch-bottom corners
    cut = hull.buffer(3.0).difference(wall).intersection(sbox(-60, Z_A - 9.0, 60, 80))
    cut = max(getattr(cut, "geoms", [cut]), key=lambda g: g.area)
    return xz_solid(cut, v[:, 1].min() - 0.3, v[:, 1].max() + 0.3), (round(a0, 1), round(a1, 1), round(r.min(), 1), round(r.max(), 1))


HEEL_CELL = [(-21.5, PLATE_Z0 + 0.3), (-21.5, 20.0), (-24.0, 21.2), (-31.5, 15.0), (-33.6, 10.0), (-33.6, PLATE_Z0 + 0.3)]
TOE_CELL = [(15.3, PLATE_Z0 + 0.3), (15.3, 15.3), (17.5, 15.2), (26.5, 11.0), (29.3, 8.5), (29.3, PLATE_Z0 + 0.3)]
# heel cell back wall inner face x = -21.5, top 20.0: 1.3 mm under the servo body's edge at -55 deg ankle.
# toe crest (15.3, 15.3): 0.9 mm outside the servo's near-end corner circle and 1.15 mm under its edge at +57.5 deg.


def inboard_fairing():
    """The shoe's inboard side: from the inboard wall it slopes down at 45 deg to the stepped plate edge, so the shoe
    covers the whole sole. Profile (u = mm in from the sole's inner edge): rounded edge chamfer to u 1.4, 6.5 high to
    u 2.5, then up 1:1 to the wall. The other foot's rolled-in sole (hip roll -22, legs straight) passes over u < 2.3,
    which sets those heights. Height is capped by the side wall's own profile, so heel and toe follow the shoe line."""
    y0 = YL - FOOT_IN - FOOT_W / 2
    yw = YL - W + 0.5
    zt = PLATE_Z0 + INB_T
    prof = SPoly([(y0 + 2.5, zt - 0.6), (y0 + 2.5, zt), (yw - 1.0, zt + (yw - 1.0 - y0 - 2.5)), (yw, zt + (yw - 1.0 - y0 - 2.5)),
                  (yw, zt - 0.6)]).buffer(-0.8).buffer(0.8, resolution=6)
    s = _place(extrude(Plane.YZ * Polygon(*_pts(orient_ccw(prof).exterior), align=None), amount=FOOT_L + 4), "x", FOOT_CX - FOOT_L / 2 - 2)
    c = shoe_hull_circles()
    side = _place(extrude(Plane.XZ * _hull(c), amount=yw - y0 + 2), "y", y0 - 1)
    s = s & side & shoe_outline(PLATE_Z0, 40.0)
    return s


def part_foot():
    """Wedge shoe: two side walls (heel cup + fork arm + toe in one rounded shape) joined by a closed heel cell and a
    closed toe cell, on a 3 mm plate with a window under the ankle servo. The rocker TPU sole goes underneath."""
    plate = shoe_outline(PLATE_Z0, PLATE_TOP)
    # 19 Dec (105 mm plate): round the plate's top rim BEFORE the walls go on. The walls now stop short of the plate ends,
    # so a rim fillet on the finished part runs along the tangent chain into a wall foot and fails; the walls fill the
    # round where they stand (they reach down to the plate bottom), so their outboard faces still run flush
    plate = fillet([e for e in plate.edges() if abs(e.center().Z - PLATE_TOP) < 0.05], 2.0)
    part = plate
    part += shoe_side(YL + B.HORN, YL + W, False)
    part += shoe_side(YL - W, YL - B.HORN, True)
    part += inboard_fairing()
    # heel cup and toe box: everything inside the shoe line that the ankle servo and shin never sweep (ankle range +-2 deg,
    # ankle_envelope.wkt from ankle_envelope.py) with 1 mm to spare, rounded, as 2 mm shells with one vent each
    # the cell's outer skin is cut by the walls' own exact hull prism (not the polygon), so it meets the walls on one surface
    hull_prism = _place(extrude(Plane.XZ * _hull(shoe_hull_circles()), amount=2 * W - 1.6), "y", YL - W + 0.8) & shoe_outline(PLATE_Z0, 60.0)
    for cell, big in zip(shoe_cells(), shoe_cells(grow=2.0)):
        inner = cell.buffer(-2.0)
        part += (xz_solid(big, YL - W + 0.8, YL + W - 0.8) & hull_prism) - xz_solid(inner, YL - B.HORN + 0.3, YL + B.HORN - 0.3)
        if inner.area > 1.0:
            px, pz = inner.representative_point().coords[0]
            for yc in (YL - 8.0, YL + 8.0):
                part -= Pos(px, yc, pz + 15.0) * Cylinder(1.5, 30.0)
    # toe and heel lands (the plate past the walls) 2 mm thicker: 5 mm of PLA instead of 3 cuts the tip bend under a full
    # body-weight toe load about 5x (h^3): ~0.05 mm / 0.15 deg instead of ~0.25 mm / 1.1 deg. Not on the stepped inboard strip
    xe = [x for c in shoe_hull_circles()[1:] for x in (c[0] - c[2], c[0] + c[2])]
    # lands reach 3 mm into the walls: at 2 mm the toe land's top round lands on the toe cell edge and OCC returns 2 solids
    for xa, xb in ((SHOE_X[0] - 1, min(xe) + 3.0), (max(xe) - 3.0, SHOE_X[1] + 1)):
        if xb - xa > 4.0:
            land = block(xa, xb, YL - W - 0.5, SHOE_Y[1] + 1, PLATE_TOP - 0.3, PLATE_TOP + LAND_UP) & shoe_outline(PLATE_Z0, PLATE_TOP + LAND_UP)
            try:
                land = fillet([e for e in land.edges() if abs(e.center().Z - PLATE_TOP - LAND_UP) < 0.05], 1.5)
            except Exception:      # noqa: BLE001
                pass
            v0 = part.volume
            part += land
            assert part.volume > v0 + 0.3 * land.volume and part.is_valid and len(part.solids()) == 1, "toe/heel land union failed"
    x0, x1 = SHOE_X
    y0, y1 = SHOE_Y
    # window under the ankle servo's near end, with a 1.2 mm floor (the servo comes down to z 7.06 over it at +59 deg)
    part -= block(-WIN_X, WIN_X, YL - WIN_Y, YL + WIN_Y, PLATE_Z0 + 1.2, PLATE_TOP + 1)
    # inboard of the shoe the plate steps down to 1.5 mm: with the 5 mm sole the plate top sits 2.5 mm higher than V2
    # open's, and the other foot's rolled-in sole passes over this edge (hip roll -22 deg, straight legs)
    part -= block(SHOE_X[0] - 1, SHOE_X[1] + 1, YL - FOOT_IN - FOOT_W / 2 - 1, YL - W - 0.5, PLATE_Z0 + INB_T, PLATE_TOP + 1) - inboard_fairing()
    part -= Pos(FOOT_CX, YL - FOOT_IN - FOOT_W / 2, PLATE_Z0 + INB_T) * Rot(X=45) * Box(FOOT_L + 2, 2.0, 2.0)   # 1.4 mm chamfer on that edge
    # the servo's back pad (outboard face, flush with the idler horn) sweeps above the axis: keep 0.5 mm off it
    pad = SPoint(0, Z_A).buffer(32.0).difference(SPoint(0, Z_A).buffer(16.0)).intersection(sector(0, Z_A, -3, 183))
    part -= xz_solid(pad, YL + 17.5, YL + B.HORN + 0.5)
    part -= ankle_plug_arc()[0]
    part -= head_seats("ankle", YL - W, -1)                       # flat seats for the inboard M3 horn screw heads
    part -= pin_y("ankle", YL - W - 1, YL - B.HORN + 1)
    part -= mark_y(-0.4, 0.4, Z_A + 12.5, Z_A + 16.5, YL - W, 1)    # ankle zero mark, lines up with the shin's
    return part


SOLE_BOT_R = 2.0    # round on the sole's bottom edge only (the top edge meets the foot plate square)


def sole_xy():
    """Sole plan outline (x0, x1, y0, y1, corner r): the shoe's bottom outline inset SOLE_INSET all round."""
    d = SOLE_INSET
    return SHOE_X[0] + d, SHOE_X[1] - d, SHOE_Y[0] + d, SHOE_Y[1] - d, SHOE_R - d


def sole_rocker():
    """Rocker profile numbers: half length L about the sole centre xc, flat +-F, ends lifted U, arc radius R."""
    x0, x1, *_ = sole_xy()
    L, F, U = (x1 - x0) / 2, ROCK_FLAT, ROCK_UP
    if U <= 0:
        return (x0 + x1) / 2, L, L, 0.0, math.inf
    return (x0 + x1) / 2, L, F, U, ((L - F) ** 2 + U ** 2) / (2 * U)


def part_sole():
    """5 mm TPU rocker sole under the whole shoe (its outline inset 0.5): flat under the ankle (+-20 mm), toe and heel
    lifted 3 mm on true circular arcs that run out to the tips, only the bottom edge rounded (2 mm)."""
    from build123d import Line, ThreePointArc, Wire, Face
    x0, x1, y0, y1, rc = sole_xy()
    xc, L, F, U, R = sole_rocker()
    if U <= 0:              # flat sole: the rounded block, bottom edge rounded SOLE_BOT_R
        s = block(x0, x1, y0, y1, 0.0, SOLE_T, rc)
        return fillet([e for e in s.edges() if abs(e.center().Z) < 1e-6], SOLE_BOT_R)
    def arc_mid(sg):
        u = (L + F) / 2
        return (xc + sg * u, R - math.sqrt(R * R - (u - F) ** 2))
    P = lambda x, z: (x, z)
    edges = [ThreePointArc(Plane.XZ.from_local_coords(P(xc - L, U)) if False else (xc - L, 0, U), (arc_mid(-1)[0], 0, arc_mid(-1)[1]), (xc - F, 0, 0)),
             Line((xc - F, 0, 0), (xc + F, 0, 0)),
             ThreePointArc((xc + F, 0, 0), (arc_mid(1)[0], 0, arc_mid(1)[1]), (xc + L, 0, U)),
             Line((xc + L, 0, U), (xc + L, 0, SOLE_T)), Line((xc + L, 0, SOLE_T), (xc - L, 0, SOLE_T)),
             Line((xc - L, 0, SOLE_T), (xc - L, 0, U))]
    prof = Face(Wire(edges))
    side = extrude(prof, amount=-(y1 - y0 + 2), dir=(0, 1, 0)) if False else extrude(prof, amount=y1 - y0 + 2, dir=(0, -1, 0))
    side = _place(side, "y", y0 - 1)
    s = side & block(x0, x1, y0, y1, -1.0, SOLE_T, rc)
    bot = [e for e in s.edges() if e.center().Z < SOLE_T - 0.5 and not (abs(e.center().X - xc) < L - 0.5 and abs(e.center().Y - (y0 + y1) / 2) < (y1 - y0) / 2 - 0.5)]
    try:
        s = fillet(bot, SOLE_BOT_R)
    except Exception as ex:          # noqa: BLE001
        print("sole bottom round failed:", ex)
    return s


def orient_ccw(p):
    from shapely.geometry.polygon import orient
    return orient(p, 1.0)


# ------------------------------------------------------------------ hip pod: closed yaw box + roll bracket tube
SIDE_HW = 15.0     # yaw box half width outboard (V2 open: 13.5 walls on the x faces only)
YAW_RING_H = 0.3   # anti-rock ring on the yaw plate top: 0.3 mm high, leaves 0.3 mm play under the torso base plate


def mark_x(x_face, y0, y1, z0, z1):
    """0.8 mm zero-mark groove, 0.6 deep, in a face normal to x at x_face (material at x > x_face)."""
    return block(x_face - 1.0, x_face + 0.6, y0, y1, z0, z1)


def part_hip_yaw():
    mid, ax, lg = servo_pose("roll")
    part = part_hip_yaw_open()
    z0 = Z_YH - B.YAW_BOSS - B.TH
    # plate widened outboard only: an inboard wall would cost 1.5 mm of leg-to-leg gap when the hips yaw toward each other
    part += block(-B.HORN - B.TH, B.HORN + B.TH, Y - 13.5, Y + SIDE_HW, z0, z0 + B.TH, 1.9)   # corners match the walls' r1.9
    ya, yb = Y + 13.0, Y + SIDE_HW
    # outboard side wall. Bottom at Z_R+19.5: the thigh's inboard top reaches Z_R+18.2 in this zone at roll +22 / pitch -100
    # (it was Z_R+15, 1.7 mm over the roll bracket's top plate swing, and the thigh hit it from roll 18 at pitch -100)
    part += block(-17.5, W, ya, yb, Z_R + 19.5, z0 + 0.01)
    part += block(-W, -17.4, ya, yb, Z_R + 23.0, z0 + 0.01)         # behind: the rear web swings up to Z_R+21
    # shelf in front of the plate for the removable hip cover, with a pilot block under it: the cover's two M2 x 6 go in
    # along -x from the open front (straight driver line), 2.3 mm pilots 5.5 deep (4 mm of thread)
    part += block(W - 0.5, HIPC_X1, Y + HIPC_Y0, Y + SIDE_HW, z0, z0 + B.TH, 1.9)
    # the block stops at y+7.4, 2.85 mm short of the roll servo's front case screw line (y+10.25, head r1.9, driver r1.6)
    pb = sbox(HIPC_BLOCK_X0, Y + HIPC_Y0 + 0.2, HIPC_X0, Y + 7.4).intersection(hip_cover_void().buffer(-0.05))
    part += xy_solid(pb, Z_R + 23.5, z0 + 0.01)
    for by, bz in HIPC_SCREWS:
        part -= Pos(HIPC_X0 - 2.75, by, bz) * Rot(Y=90) * Cylinder(B.M2_PILOT, 5.5)
    # yaw zero-pin tab (3 mm pin up into the torso base plate) and the anti-rock ring under the base plate
    xp, yp, _ = ZERO_PIN["yaw"]
    part += block(xp - 5.0, xp + 5.0, Y + 12.0, yp + 4.5, z0, z0 + B.TH, 3.0)
    part -= Pos(xp, yp, z0 + B.TH / 2) * Cylinder(1.7, B.TH + 2)          # 3.4 hole for the 3 mm yaw zero pin
    ring = SPoint(0, Y).buffer(16.0, resolution=48).difference(SPoint(0, Y).buffer(13.5, resolution=48))
    part += xy_solid(ring.intersection(rrect(-W, Y - 13.5, W, Y + SIDE_HW, 4.0)), z0 + B.TH - 0.01, z0 + B.TH + YAW_RING_H)
    # roll zero-pin lug: hangs from the rear plate, 0.5 mm behind the roll bracket's rear plate, pin along x
    yr, zr, _ = ZERO_PIN["roll"]
    part += block(-W - 3.2, -W + 0.2, yr - 3.0, yr + 3.0, Z_R + 23.0, Z_R + 30.0)
    part += block(-W - 3.2, -W - 0.5, yr - 3.0, yr + 3.0, zr - 2.7, Z_R + 30.0, 1.0)   # bottom zr-2.7: 0.6 over the roll horn heads at 22 deg
    part -= Pos(-W - 2, yr, zr) * Rot(Y=90) * Cylinder(1.7, 8)
    part -= mark_x(-W - 3.2, yr - 0.4, yr + 0.4, zr - 2.7, zr - 1.9)     # roll zero mark on the lug's bottom tip
    for xv in (-8.0, -2.0, 4.0, 10.0):
        part -= block(xv - 1.0, xv + 1.0, Y - SIDE_HW - 1, Y + SIDE_HW + 1, Z_R + 22.5, Z_R + 31.0)   # vent slots, both sides
    # re-open the M2 head pockets the side walls covered, the horn screw holes and pockets in the widened plate
    pock = Part()
    for sx in (-B.HOLE_W, B.HOLE_W):
        xa, xb = sorted((sx, sx + np.sign(sx) * (SIDE_HW + 2 - abs(sx))))
        for y0, y1, zc in ((B.HORN + B.TH - 4.25, B.HORN + B.TH + 1, B.FAR_HOLE_OUT),
                           (-(B.HORN + B.TH) - 1, -(B.HORN + B.TH) + 3.25, B.FAR_HOLE_REAR)):
            pock += Pos((xa + xb) / 2, (y0 + y1) / 2, zc) * Box(xb - xa, y1 - y0, 2 * B.M2_CB)
    part -= cframe(mid, ax, lg) * (pock + cradle_screw_cuts())
    # yaw horn screws: V1's pocket width (6.5) and centre hole (6.4). V1's 1.4 mm pocket depth (3.5 mm under the head) does
    # not fit: horn face to roll servo top is 1.4 boss + 3.5 plate + 0.5 gap = 5.4 mm here, and a 2.5 mm head on 3.5 mm
    # of plastic needs 6.0. So the pocket stays 2.5 deep (2.4 mm under the head, head flush with the plate bottom).
    for a, b in B.HORN_HOLES:
        part -= Pos(a, Y + b, z0 + 2) * Cylinder(B.M3H, 8)
        part -= Pos(a, Y + b, z0 - 1 + 1.75) * Cylinder(YAW_POCKET_R, 3.5)
    part -= Pos(0, Y, z0 + 2) * Cylinder(YAW_CENTRE_R, 8)
    try:
        ed = [e for e in part.edges().filter_by(Axis.Z) if e.center().Z < z0 - 1 and abs(abs(e.center().X) - W) < 0.01
              and abs(abs(e.center().Y - Y) - SIDE_HW) < 0.01]
        part = fillet(ed, 1.9)                    # r < the 2 mm wall (r3 left a sliver at the wall ends)
    except Exception:
        pass
    return part


YAW_POCKET_R, YAW_CENTRE_R = 3.25, 3.2   # V1 build_cad part_hip_yaw: counterbore r3.25, centre hole r3.2
HIPC_X0, HIPC_X1 = 32.0, 34.0    # hip cover front plate: 1.8 mm in front of the roll plug keep-out (x <= 30.2), cable room
HIPC_YLOW = 8.0                  # lower front plate (below Z_R+19.5) outboard edge, from the roll axis
HIPC_Y0 = 2.0                    # cover spans y = Y+2 .. Y+15: the inboard half stays open (cables, opposing-yaw clearance)
HIPC_SCREWS = [(Y + 5.0, Z_R + 26.5), (Y + 5.0, Z_R + 33.2)]   # (y, z): M2 x 6 driven from the front along -x, through the cover's 2 mm
                                                  # front plate into the pilot block under the shelf, beside the driver channel
                                                  # of the roll servo's front case screw (y+10.25, z Z_R+32.8). Both at y+5:
                                                  # past y+7 the cover's r6 inner corner thickens its plate
HIPC_BLOCK_X0 = 25.5                              # pilot block x 25.5 .. HIPC_X0-0.05, z Z_R+23.5 .. z0 (roll plug tops: Z_R+17.2)


def hip_cover_void():
    """Plan outline (x-y) inside the hip cover's upper L: front plate inner face x HIPC_X0, side return inner face y Y+SIDE_HW-2,
    inner corner r6 (outer r8: an even 2 mm wall round the corner)."""
    ya, yb = Y + HIPC_Y0, Y + SIDE_HW
    return rrect(W - 20, ya - 22, HIPC_X0, yb - 2.0, 6.0).intersection(sbox(W - 1, ya - 1, HIPC_X0, yb - 2.0))


def part_hip_cover():
    """Removable hip front cover (Fable's bib, as a screw-on part per Astra): 2 mm front plate at x 32..34 over the
    outboard half of the yaw bracket, from Z_R-13 up to the shelf, a side return in the yaw wall's plane above Z_R+19.5,
    8 mm vertical round on the front-outboard corner, 6 mm round on the bottom-outboard corner, two M2 x 6 through the
    front plate along x into the yaw bracket's pilot block (driven from the open front). It goes on after the roll servo, its plug and the case screws are in."""
    z0 = Z_YH - B.YAW_BOSS - B.TH
    ya, yb = Y + HIPC_Y0, Y + SIDE_HW
    zlo, zw = Z_R - 13.0, Z_R + 19.5
    # upper L (plan view): front plate + side return, outer corner r8 (inner r6), over zw..z0
    outer = rrect(W + 0.3 - 20, ya - 20, HIPC_X1, yb, 8.0).intersection(sbox(W + 0.3, ya, HIPC_X1, yb))
    inner = hip_cover_void()
    cov = xy_solid(outer.difference(inner), zw, z0 - 0.3)
    # lower front plate (y-z profile, bottom-outboard corner r6), and its 8 mm-rounded outboard edge strip
    # below the side return the plate stops at y = Y+8: the raised thigh (pitch <= -75) rolled +-22 deg sweeps y > Y+10
    # there; the full-width part above Z_R+19.5 stays clear of it (thigh top reaches Z_R+18.2)
    yl = Y + HIPC_YLOW
    low = rrect(ya - 20, zlo, yl, zw + 20, 4.0).intersection(sbox(ya, zlo, yl, zw + 0.01))
    from build123d import Plane as Pl
    lp = _place(_prism(SPoly(_pts(low.exterior)).exterior if hasattr(low, "exterior") else low, Pl.YZ, HIPC_X1 - HIPC_X0), "x", HIPC_X0)
    cov += lp
    # two M2 clearance holes through the front plate, along x, onto the yaw bracket's pilot block
    for by, bz in HIPC_SCREWS:
        cov -= Pos((HIPC_X0 + HIPC_X1) / 2, by, bz) * Rot(Y=90) * Cylinder(B.M2H, HIPC_X1 - HIPC_X0 + 2.0)
    return cov


TUBE_Y0 = 31.5     # inner end of the roll bracket tube: outboard of the roll horn screws' screwdriver lines (y <= 28.7)


def part_hip_roll():
    mid, ax, lg = servo_pose("pitch")
    parts = part_hip_roll_open()
    top0 = Z_R + (-H + B.HW) + 0.5
    top1 = top0 + 3.5
    tx0 = -B.L_FAR - B.GAP - B.T
    # rear roll plate carried out to just short of the thigh's inboard plate (YL-21.7) and up to the tube top
    parts += block(-W, -B.HORN, Y - 6, 36.5, Z_R - 19.5, Z_R + 14.0)
    # closed torsion tube behind the roll servo: front = rear plate, floor = top plate over the pitch servo
    tube = xz_solid(rrect(tx0, top0, -B.HORN, Z_R + 14.0, 4.5), TUBE_Y0, YL + W)   # 4.5 mm rounds: the tube is only 10.6 tall (6 asked)
    tube -= xz_solid(rrect(tx0 + 2.0, top1, -W, Z_R + 12.0, 2.5), TUBE_Y0 + 2.0, YL + W - 3.0)
    parts += tube
    # floor under the pitch servo's far end: closes the cradle into a box (thigh swings to x = -20.6 at +15 deg)
    parts += block(tx0, -22.0, YL - W, YL + W, Z_P - 15.4, Z_P - 13.0, 3.0)
    for yv in (YL - 6.0, YL + 6.0):
        parts -= block(-34.0, -25.0, yv - 1.0, yv + 1.0, top0 - 1.0, Z_R + 15.0)       # chimney vents: servo top -> tube -> out
        parts -= block(-35.0, -26.0, yv - 1.0, yv + 1.0, Z_P - 16.0, Z_P - 12.9)       # vents in the floor
    yr, zr, _ = ZERO_PIN["roll"]
    parts += block(-W, -B.HORN, yr - 4.5, yr + 4.5, Z_R + 10.0, zr + 3.5, 1.5, Axis.X)     # zero-pin boss over the rear plate
    parts -= Pos(-W, yr, zr) * Rot(Y=90) * Cylinder(1.7, 2 * B.TH + 1)
    parts -= cframe(mid, ax, lg) * cradle_screw_cuts()
    for a, b in B.HORN_HOLES + [(0, 0)]:
        r = 3.5 if (a, b) == (0, 0) else B.M3H
        parts -= Pos(0, Y + a, Z_R + b) * Rot(Y=90) * Cylinder(r, 2 * W + 2)
    parts += roll_spine_web(top0, tx0, mid, ax, lg)
    return parts


def roll_spine_web(top0, tx0, mid, ax, lg, t=4.0, y_web=28.0):
    """Stiffness fix (reports/stiffness_1219, 19 Dec: 3.77 -> 0.31 deg at stall, +3.7 g). Spine: t mm plate on the back
    of the rear roll plate (x -W-t..-W, y Y-11..36.5, bridge to tube floor) with counterbores at the rear roll-horn
    screws (r 3.6 = 0.85 mm round the heads) and the centre screw (r 3.5). Web: spine back -> pitch cradle inboard cheek
    (y 28 = 0.45 mm past the horn screwdriver lines .. YL-W), with r 2.8 bores along y on the two inboard pitch-case
    screw driver lines. Closes the open section into a box."""
    s = block(-W - t, -W + 0.05, Y - 11.0, 36.5, Z_R - 19.5, top0, 1.0, Axis.X)
    for (a, b), r in [(hb, 3.6) for hb in B.HORN_HOLES] + [((0, 0), 3.5)]:
        s -= Pos(-W - t / 2 + 0.03, Y + a, Z_R + b) * Rot(Y=90) * Cylinder(r, t + 1.1)
    w = block(tx0, -W - t + 0.05, y_web, YL - W + 0.05, Z_R - 19.5, top0, 1.0, Axis.Y)
    mid, ax, lg = (np.array(v, float) for v in (mid, ax, lg))
    wdir = np.cross(ax, lg)
    for sg in (1, -1):
        p = mid + B.FAR_HOLE_OUT * lg + sg * B.HOLE_W * wdir
        w -= Pos(p[0], (y_web + YL - W) / 2, p[2]) * Rot(X=90) * Cylinder(2.8, YL - W - y_web + 2)
    return s + w


# ------------------------------------------------------------------ fall-friendly torso shell
SHELL_R_VERT, SHELL_R_TOP, SHELL_R_BOT = 18.0, 14.0, 2.5    # V1: 12 on every outer edge (its bottom round, cut 2.6 mm up, left a feather edge)
SHELL_RI_VERT, SHELL_RI_TOP = 15.5, 11.5                     # inner = outer - wall, so the corners keep the 2.5 mm wall (V1: 10, 8)
SHELL_BULGE = 4.0                                            # convex back: 4 mm sagitta across the 128 mm width


def part_torso_shell():
    """V1 shell with rounder corners (18 mm vertical, 14 mm roof edges, V1 12) and a 4 mm convex back. The inner
    corners follow (15.5 / 11.5) so the wall stays 2.5 mm all round; the base's lip fillets and pillar tops change to
    match (see part_torso_base). Face cut-out, tether tab slot and switch hole as V1 (the switch hole is longer to pass
    the bulge)."""
    x0, x1, hw, wall, h = B.TORSO["x0"], B.TORSO["x1"], B.TORSO["half_w"], B.TORSO["wall"], B.TORSO["h"]
    z0 = B.Z_TORSO0 - 2.5
    xb = x0 - SHELL_BULGE
    Rb = (hw ** 2 + SHELL_BULGE ** 2) / (2 * SHELL_BULGE)
    outer = Pos((xb + x1) / 2, 0, z0 + h / 2) * Box(x1 - xb, 2 * hw, h)
    outer &= Pos(xb + Rb, 0, z0 + h / 2) * Cylinder(Rb, h + 2)
    vert = [e for e in outer.edges() if e.geom_type == GeomType.LINE and abs(e.tangent_at(0.5).Z) > 0.99]
    outer = fillet(vert, SHELL_R_VERT)
    outer = fillet(outer.edges().group_by(Axis.Z)[-1], SHELL_R_TOP)
    outer = fillet(outer.edges().group_by(Axis.Z)[0], SHELL_R_BOT)
    inner = Pos((x0 + x1) / 2, 0, z0 + h / 2 - wall) * Box(x1 - x0 - 2 * wall, 2 * hw - 2 * wall, h)
    inner = fillet(inner.edges().filter_by(Axis.Z), SHELL_RI_VERT)
    inner = fillet(inner.edges().group_by(Axis.Z)[-1], SHELL_RI_TOP)
    shell = outer - inner
    # hollow the bulge (else the back wall is 6.5 mm thick at the centre): a lens pocket behind the flat inner back face,
    # following the outer arc at the 2.5 mm wall, kept inside the inner corner rounds and under the roof round
    zl0, zl1, yl = z0 + 3.0, z0 + h - wall - SHELL_RI_TOP, hw - wall - SHELL_RI_VERT
    lens = Pos((xb - 1 + x0 + wall + 0.01) / 2, 0, (zl0 + zl1) / 2) * Box(x0 + wall + 1.01 - xb, 2 * yl, zl1 - zl0)
    lens &= Pos(xb + Rb, 0, (zl0 + zl1) / 2) * Cylinder(Rb - wall, zl1 - zl0 + 2)
    shell -= lens
    shell -= Pos((xb + x1) / 2, 0, z0 + 1.25) * Box(x1 - xb + 2, 2 * hw + 2, 2.6)
    face = Pos(x1 - wall / 2, 0, z0 + h * 0.58) * Box(wall + 2, 84, 40)
    shell -= Pos((B.FIN_X[0] + B.FIN_X[1]) / 2, 0, z0 + h - wall / 2) * Box(B.FIN_X[1] - B.FIN_X[0] + 0.8, 40.8, wall + 2)
    shell -= Pos((xb - 1 + x0 + wall + 1) / 2, -35, B.ZB + B.SWITCH_Z) * Rot(Y=90) * Cylinder(3.1, x0 + wall - xb + 2)
    return shell - fillet(face.edges().filter_by(Axis.X), 8.0)


# ------------------------------------------------------------------ head v11 (cad/head_v10/build_head_v11.py), 19 Dec
# The user's head v12 (cad/head_v10/build_head_v12.py) replaces the torso shell above (part_torso_shell is kept for
# reference only) and the V1 face and eyes. Its cavity is exactly the V1 cavity (walls grow outward to 2.8 mm, front face
# 2.6 mm forward), so the V2 base and deck are unchanged; no corner screws, the tether fin beam clamps the roof as in V1.
HEAD_DIR = CAD / "head_v10"
sys.path.insert(0, str(HEAD_DIR))
_HEAD = {}
HEAD_MODULES = ("oled_glass", "oled_glow", "oled_pcb", "cam_body", "cam_lens", "xiao", "xiao_parts")


def head():
    """Head v12 shell, panel and modules in V1 torso coordinates (before TORSO_SHIFT); built once."""
    if not _HEAD:
        import build_head_v12 as H12
        s, holes = H12.shell()
        _HEAD.update(shell=s, panel=H12.panel(), holes=holes)
        _HEAD.update(H12.modules())
    return _HEAD


def part_head_shell():
    return head()["shell"]


def part_face_panel():
    return head()["panel"]
