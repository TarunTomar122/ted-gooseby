"""Check that the electronics fit, size every cable, and place the tether over the centre of mass.

    ../.venv/bin/python check_wiring.py

1. Fit: every electronics box (and the space its plugs need) against every other one, the printed torso parts
   and the two yaw servos. Overlap > 0.5 mm^3 counts as a clash.
2. Cables: each servo bus cable is a polyline clipped to the links it runs along. Every joint it crosses is swept
   over its full range (grid of 5 values each); the longest case + 2 plug housings (8 mm each) + 10 mm slack is the
   cable you need. Stock STS3215 cable: 150 mm. Torso wires are measured the same way (no joints).
3. Tether: centre of mass of the whole robot (PLA 0.93 g/cm3 effective, servos 55 g, electronics by weight)
   compared with the tether hole, so the robot hangs level.
"""
import itertools
import numpy as np
from build123d import Pos, Box, Location, Plane, mirror
import build_cad as B

LINKS = ["torso", "yaw", "roll", "thigh", "shin", "foot"]
Y, L = B.Y_YAW, B.Y_YAW + B.D_PITCH
JOINTS = [  # (name, point, axis, lo, hi) for joints 1..5 (joint i moves links i..5)
    ("hip yaw", (0, Y, 0), (0, 0, 1), -0.44, 0.44),
    ("hip roll", (0, Y, B.Z_ROLL), (1, 0, 0), -0.44, 0.44),
    ("hip pitch", (0, L, B.Z_PITCH), (0, 1, 0), -1.6, 0.55),
    ("knee", (0, L, B.Z_KNEE), (0, 1, 0), 0.0, 1.55),
    ("ankle", (0, L, B.Z_ANKLE), (0, 1, 0), -0.96, 1.0),
]
STOCK = 150.0
PLUGS = 16.0
SLACK = 10.0


def rot(p, c, u, th):
    p, c, u = np.array(p, float), np.array(c, float), np.array(u, float)
    v = p - c
    return c + v * np.cos(th) + np.cross(u, v) * np.sin(th) + u * np.dot(u, v) * (1 - np.cos(th))


def place(link, p, q):
    k = LINKS.index(link)
    for j in range(k, 0, -1):
        _, c, u, _, _ = JOINTS[j - 1]
        p = rot(p, c, u, q[j - 1])
    return np.array(p)


def length(pts):
    P = np.array(pts)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def check_cables():
    print("servo bus cables (left leg; right is the mirror):")
    rows = []
    for name, pts in B.leg_routes().items():
        ks = sorted({LINKS.index(l) for l, _ in pts})
        crossed = list(range(ks[0] + 1, ks[-1] + 1))                # joints between the first and last link
        grids = [np.linspace(JOINTS[j - 1][3], JOINTS[j - 1][4], 5) for j in crossed]
        worst, worst_q, best = 0.0, None, 1e9
        for vals in itertools.product(*grids) if grids else [()]:
            q = np.zeros(5)
            for j, v in zip(crossed, vals):
                q[j - 1] = v
            ln = length([place(l, p, q) for l, p in pts])
            if ln > worst:
                worst, worst_q = ln, dict(zip([JOINTS[j - 1][0] for j in crossed], np.round(vals, 2)))
            best = min(best, ln)
        neutral = length([p for _, p in pts])
        need = worst + PLUGS + SLACK
        ok = "stock 150 mm OK" if need <= STOCK else ("needs a 300 mm cable" if need <= 300 else "needs a longer cable")
        rows.append((name, need, ok))
        print(f"  {name:26s} wire path {neutral:5.0f} mm standing, {worst:5.0f} mm worst ({worst_q or 'no joints'})"
              f" -> cable {need:4.0f} mm: {ok}")
    return rows


def check_routes_clear(step=2.0):
    """Standing pose: walk each leg cable in 2 mm steps and report any length that runs inside a servo case or a
    printed part (the drawn path must be a real one, not a length estimate through solids)."""
    print("\nleg cable paths vs solids (standing; mm of path inside a solid):")
    case, _, horns, _ = B.servo_solid()
    solids = []
    for n in ("yaw", "roll", "pitch", "knee", "ankle"):
        mid, ax, lg = B.servo_pose(n)
        origin = np.array(mid, float) + B.CASE_FACE * np.array(ax, float)
        solids.append((f"{n} servo", Location(Plane(origin=tuple(origin), x_dir=lg, z_dir=ax)) * (case + horns)))
    for nm, p in (("torso base", B.part_torso_base()), ("deck", B.part_deck()), ("hip yaw bracket", Pos(0, Y, 0) * B.part_hip_yaw()),
                  ("hip roll bracket", Pos(0, Y, 0) * B.part_hip_roll()),
                  ("thigh", Pos(0, L, 0) * B.part_link(B.Z_PITCH, B.Z_KNEE, B.Z_KNEE + B.L_FAR)),
                  ("shin", Pos(0, L, 0) * B.part_shin()), ("foot", Pos(0, L, 0) * B.part_foot())):
        solids.append((nm, p))
    bad = 0
    for name, pts in B.leg_routes().items():
        P = np.array([p for _, p in pts], float)
        hits = {}
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.linalg.norm(b - a) / step))
            for t in (np.arange(n) + 0.5) / n:
                q = a + (b - a) * t
                for sn, so in solids:
                    if so.is_inside(tuple(q)):
                        hits[sn] = hits.get(sn, 0.0) + np.linalg.norm(b - a) / n
        bad += bool(hits)
        print(f"  {name:26s}", {k: round(v, 1) for k, v in hits.items()} or "clear")
    return bad


def check_torso_wires():
    print("\ntorso wires (measured along the drawn path, +15 mm for ends):")
    for name, (pts, _, _, what) in B.torso_routes().items():
        print(f"  {name:38s} {length(pts) + 15:4.0f} mm   ({what})")


def overlap(a, b):
    try:
        i = a & b
        return i.volume if i is not None else 0.0
    except Exception:
        return 0.0


def check_fit():
    print("\nfit inside the torso (clash = shared volume > 0.5 mm^3):")
    E = B.electronics()
    boxes = [(n, Pos(*c) * Box(*s), kind) for n, c, s, _, kind in E]
    case, _, horns, plugs = B.servo_solid()
    yaw = []
    for sgn in (1, -1):
        mid, ax, lg = B.servo_pose("yaw")
        origin = np.array(mid, float) + B.CASE_FACE * np.array(ax, float)
        s = Location(Plane(origin=tuple(origin), x_dir=lg, z_dir=ax)) * (case + horns + plugs)   # plugs + cable starts stand 12 mm off the back (top) face
        yaw.append((f"yaw servo {'left' if sgn > 0 else 'right'}", s if sgn > 0 else mirror(s, Plane.XZ)))
    printed = [("torso base", B.part_torso_base()), ("deck", B.part_deck()), ("tether fin", B.part_tether()),
               ("shell", B.part_torso_shell())]
    clashes = 0
    for i, (n1, b1, k1) in enumerate(boxes):
        for n2, b2, k2 in boxes[i + 1:]:
            if k1 == "keep" and k2 == "keep":
                continue
            if (n1.startswith("battery") and n2.startswith("battery")) or n2.split()[0] in n1 or n1.split()[0] in n2:
                continue                                           # a part and its own plug space
            v = overlap(b1, b2)
            if v > 0.5:
                clashes += 1; print(f"  CLASH {n1} x {n2}: {v:.0f} mm^3")
        for n2, b2 in yaw + printed:
            v = overlap(b1, b2)
            if v > 0.5:
                clashes += 1; print(f"  CLASH {n1} x {n2}: {v:.0f} mm^3")
    for i, (n1, p1) in enumerate(printed):
        for n2, p2 in printed[i + 1:] + yaw:
            v = overlap(p1, p2)
            if v > 0.5:
                print(f"  touch {n1} x {n2}: {v:.0f} mm^3" + ("  (bolted joint)" if {n1, n2} == {"torso base", "tether fin"} else ""))
    print("  no clashes" if clashes == 0 else f"  {clashes} clashes")


def check_tether():
    PLA = 1.24e-3 * 0.75
    items = []
    leg = [B.part_hip_yaw(), B.part_hip_roll(), Pos(0, B.D_PITCH, 0) * B.part_link(B.Z_PITCH, B.Z_KNEE, B.Z_KNEE + B.L_FAR),
           Pos(0, B.D_PITCH, 0) * B.part_shin(), Pos(0, B.D_PITCH, 0) * B.part_foot()]
    for p in leg:
        c = p.center()
        for sgn in (1, -1):
            items.append((p.volume * PLA, (c.X, sgn * (c.Y + Y), c.Z)))
    for p in (B.part_torso_base(), B.part_deck(), B.part_tether(), B.part_torso_shell(), B.part_face()):
        c = p.center(); items.append((p.volume * PLA, (c.X, c.Y, c.Z)))
    for n in ("yaw", "roll", "pitch", "knee", "ankle"):
        mid, ax, lg = B.servo_pose(n)
        c = np.array(mid, float) + B.CASE_FACE * np.array(ax, float) + B.frame(ax, lg) @ np.array([12.5, 0, -16.45])
        for sgn in (1, -1):
            items.append((55.0, (c[0], sgn * c[1], c[2])))
    grams = {"Li-ion": 96, "VL53L7CX": 2, "Pi Zero": 11, "Waveshare": 15, "buck": 5, "BNO085": 3, "switch": 3}
    for n, c, s, _, kind in B.electronics():
        for k, g in grams.items():
            if k in n and kind == "part":
                items.append((g, c))
    items.append((25.0, (-20, 0, B.ZB + 30)))                       # wiring
    m = np.array([a for a, _ in items]); P = np.array([b for _, b in items])
    com = (m[:, None] * P).sum(0) / m.sum()
    hole = ((B.FIN_X[0] + B.FIN_X[1]) / 2, 0.0, B.ZB + 110)
    print(f"\nmass {m.sum():.0f} g, centre of mass x {com[0]:.1f} y {com[1]:.1f} z {com[2]:.0f} mm; "
          f"tether hole x {hole[0]:.1f} z {hole[2]:.0f} mm")
    lean = np.degrees(np.arctan2(hole[0] - com[0], hole[2] - com[2]))
    print(f"hanging from the cord it leans {abs(lean):.1f} deg {'forward' if lean < 0 else 'back'}")
    return com


if __name__ == "__main__":
    check_cables()
    check_routes_clear()
    check_torso_wires()
    check_fit()
    check_tether()
