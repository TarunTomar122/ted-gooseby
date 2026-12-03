"""Check every printed leg part against the REAL STS3215 model (not our box model), the way the SO-101 parts sit on it.

Run:  ../.venv/bin/python check_servo_fit.py          (reads stl/*_left.stl, so run build_cad.py first)

The real servo mesh (cad/vendor/sts3215_03a_v1.stl, the one the SO-101 URDF uses) is placed at every
leg servo. For each part that touches a servo it reports:
  1. how deep the part reaches into the real servo (20k surface samples per part, so it stays light)
  2. every case screw: is there a hole in the part, how far off the servo's hole it is, the air gap between the part
     and the servo case AT that screw, and how much of an M2x6 screw thread reaches into the servo
  3. every horn / hub plate: gap to the horn or hub face, and M3 holes vs the horn's holes
FAIL rules: part reaches > 0.3 mm into the servo (the intended clamp press is 0.15), screw gap > 0.2 mm, hole off > 0.3 mm,
thread in the servo < 2.5 mm, plate-to-horn gap > 0.2 mm.
"""
from pathlib import Path
import sys
import numpy as np
import trimesh
import build_cad as B

HERE = Path(__file__).parent
MESH = HERE / "vendor" / "sts3215_03a_v1.stl"   # STS3215 mesh from the SO-ARM100 repo (TheRobotStudio, Apache-2.0)

# mesh frame -> our servo frame (x along the body to the far end, z = shaft, origin on the output case face):
# the mesh has the shaft at x = +12.5, body toward -x, label face at z = +17.0, back pad at -17.7.
SHAFT_X, FACE_Z = 12.5, 17.0
M2X6, M3X6 = 6.0, 6.0
HOLES_OUT = [(8.25, 10.25), (8.25, -10.25), (29.0, 10.25), (29.0, -10.25)]    # case holes, horn face (from shaft, y)
HOLES_BACK = [(8.25, 10.25), (8.25, -10.25), (32.75, 10.25), (32.75, -10.25)]

PARTS = {"yaw": "torso_base", "roll": "hip_yaw_bracket_left", "pitch": "hip_roll_bracket_left", "knee": "thigh_left", "ankle": "foot_left"}
PLATES = {"yaw": ("hip_yaw_bracket_left", ("out",)), "roll": ("hip_roll_bracket_left", ("out", "back")),
          "pitch": ("thigh_left", ("out", "back")), "knee": ("shin_left", ("out", "back")), "ankle": ("shin_left", ("out", "back"))}
HORN_HOLES = [(4.95, 4.95), (-4.95, 4.95), (4.95, -4.95), (-4.95, -4.95)]
# joint sweeps (left leg, world): axis point, axis, sim range (export_sim LIMITS) + 2.5 deg margin, fixed side, moving side
SWEEPS = [("hip yaw", "yaw", (0, 0, 1), (-25, 25), ["torso_base", "S:yaw"], ["hip_yaw_bracket_left", "S:roll", "hip_roll_bracket_left"]),
          ("hip roll", "roll", (1, 0, 0), (-35, 25), ["hip_yaw_bracket_left", "S:roll", "torso_base", "S:yaw"],
           ["hip_roll_bracket_left", "S:pitch", "thigh_left"]),
          ("hip pitch", "pitch", (0, 1, 0), (-115, 27.5), ["hip_roll_bracket_left", "S:pitch", "hip_yaw_bracket_left", "S:roll"],
           ["thigh_left", "S:knee"]),
          ("knee", "knee", (0, 1, 0), (-10, 85), ["thigh_left", "S:knee", "S:pitch"], ["shin_left"]),
          ("ankle", "ankle", (0, 1, 0), (-55, 57.5), ["shin_left", "S:knee"], ["foot_left", "S:ankle"])]


def servo_local():
    m = trimesh.load(MESH); m.apply_scale(1000.0)
    v = m.vertices
    loc = np.c_[SHAFT_X - v[:, 0], -v[:, 1], v[:, 2] - FACE_Z]
    m2 = trimesh.Trimesh(loc, m.faces[:, ::-1], process=True)   # x and y flipped: keep normals outward
    assert m2.is_watertight
    return m2


def to_world(sname):
    mid, ax, lg = B.servo_pose(sname)
    R = B.frame(ax, lg)
    origin = np.array(mid, float) + B.CASE_FACE * np.array(ax, float)
    return R, origin


def part_in_servo(part, sname):
    R, origin = to_world(sname)
    m = trimesh.load(HERE / "stl" / f"{part}.stl")
    return trimesh.Trimesh((m.vertices - origin) @ R, m.faces, process=True)


def inside_vox(m, P, chunk=1000):
    """Point-in-servo by counting crossings of a short ray straight up (+z) from each point, in chunks of 1000.
    Straight-up rays only touch the triangles in their own column, so memory stays small. trimesh's contains()
    hit 3 GB on 20k points and voxelized().fill() hit 9.6 GB (2026-11-27): never use those here."""
    out = np.zeros(len(P), bool)
    d = np.array([0.0, 0.0, 1.0])
    for i in range(0, len(P), chunk):
        Q = P[i:i + chunk]
        _, idx, _ = m.ray.intersects_location(Q, np.tile(d, (len(Q), 1)), multiple_hits=True)
        cnt = np.bincount(idx, minlength=len(Q)) if len(idx) else np.zeros(len(Q), int)
        out[i:i + chunk] = cnt % 2 == 1
    return out


def overlap(a, b, n=20000):
    """How deep part a reaches into servo b: sample n points on a's surface (fixed count, so memory stays small),
    keep the ones inside b, and return (count inside, deepest point's distance to b's surface in mm)."""
    lo = np.maximum(a.bounds[0], b.bounds[0]) - 0.5; hi = np.minimum(a.bounds[1], b.bounds[1]) + 0.5
    if np.any(hi <= lo):
        return 0, 0.0
    P, _ = trimesh.sample.sample_surface(a, n, seed=0)
    P = P[np.all((P > lo) & (P < hi), axis=1)]
    if len(P) == 0:
        return 0, 0.0
    ins = inside_vox(b, P)
    if not ins.any():
        return 0, 0.0
    _, dist, _ = trimesh.proximity.closest_point(b, P[ins][:2000])
    return int(ins.sum()), float(dist.max())


def first_hit(mesh, origins, d):
    origins = np.asarray(origins, float)
    loc, idx, _ = mesh.ray.intersects_location(origins, np.tile(d, (len(origins), 1)), multiple_hits=False)
    out = np.full(len(origins), np.inf)
    if len(idx):
        out[idx] = np.abs((np.asarray(loc).reshape(-1, 3) - origins[idx]) @ np.asarray(d, float))
    return out


def screw_report(part_m, servo_m, face):
    """face 'out': horn face (z = 0, outward +z); 'back': back face (z = -34.7, outward -z)."""
    d = np.array([0, 0, 1.0]) if face == "out" else np.array([0, 0, -1.0])
    z_in = -3.0 if face == "out" else -31.7              # start inside the case, cast outward
    rows = []
    for xs, y in (HOLES_OUT if face == "out" else HOLES_BACK):
        g = np.arange(-3.0, 3.01, 0.1); GX, GY = np.meshgrid(g, g)
        pts = np.c_[xs + GX.ravel(), y + GY.ravel(), np.full(GX.size, z_in)]
        srv = first_hit(servo_m, pts, d)                  # servo surface (from inside: its own face)
        prt = first_hit(part_m, pts, d)
        near = prt < 12.0
        if near.sum() < 40:
            continue                                      # no part on this hole
        r = np.hypot(GX.ravel(), GY.ravel())
        open_ = ~near & (r < 1.6)
        if open_.sum() == 0:
            rows.append(dict(face=face, x=xs, y=y, hole=False)); continue
        cx, cy = GX.ravel()[open_].mean(), GY.ravel()[open_].mean()
        ring = (r > 1.6) & (r < 2.6) & near & np.isfinite(srv)   # rays that start in the servo's own hole find no case
        gap = float(np.min(prt[ring] - srv[ring])) if ring.any() else float("nan")
        # wall thickness at the hole ring and the counterbore depth: how much plastic is under the head
        far = first_hit(part_m, pts[ring] + d * (prt[ring][:, None] + 0.05), d) if ring.any() else np.array([np.nan])
        under = float(np.median(far)) if ring.any() else float("nan")
        cb = pts[(r < 2.4) & (r > 1.5)]
        c0 = np.array([[xs + cx, y + cy, z_in]])
        hits = []
        loc, idx, _ = part_m.ray.intersects_location(c0, d[None], multiple_hits=True)
        blocked = len(idx) > 0                   # the hole is open all the way, so any hit is plastic over the screw
        rows.append(dict(face=face, x=xs, y=y, hole=True, off=float(np.hypot(cx, cy)), gap=gap, under=under,
                         thread=M2X6 - under - gap, blocked=blocked))
    return rows


def plate_report(part_m, servo_m, face):
    """Plate bolted on the output horn (face 'out', horn face at z = +1.7) or the back hub (z = -34.7): gap to the horn /
    hub face around each M3 hole, hole offset, and the centre access hole."""
    d = np.array([0, 0, 1.0]) if face == "out" else np.array([0, 0, -1.0])
    z_in = 1.0 if face == "out" else -34.0
    rows = []
    for hx, hy in HORN_HOLES:
        g = np.arange(-2.4, 2.41, 0.1); GX, GY = np.meshgrid(g, g)
        pts = np.c_[hx + GX.ravel(), hy + GY.ravel(), np.full(GX.size, z_in)]
        srv = first_hit(servo_m, pts, d); prt = first_hit(part_m, pts, d)
        r = np.hypot(GX.ravel(), GY.ravel())
        near = prt < 6
        near = prt < 4.2                         # plate is 3.5 thick: look only through the plate itself
        open_ = ~near & (r < 1.6)
        ring = (r > 1.9) & (r < 2.4) & near & np.isfinite(srv)
        if near.sum() < 40:
            rows.append((hx, hy, None, None)); continue
        off = float(np.hypot(GX.ravel()[open_].mean(), GY.ravel()[open_].mean())) if open_.any() else float("nan")
        gap = float(np.median(prt[ring] - srv[ring])) if ring.any() else float("nan")
        _, idx, _ = part_m.ray.intersects_location(np.array([[hx, hy, z_in]]), d[None], multiple_hits=True)
        blocked = len(idx) > 0                   # anything on the screw's line (through the open hole) blocks it
        rows.append((hx, hy, off, gap, blocked))
    return rows


def sample_world(name, S, n=8000):
    if name.startswith("S:"):
        R, o = to_world(name[2:])
        m = trimesh.Trimesh(S.vertices @ R.T + o, S.faces, process=False)
    else:
        m = trimesh.load(HERE / "stl" / f"{name}.stl")
    P, _ = trimesh.sample.sample_surface(m, n, seed=1)
    return m, P


def rot(P, pt, ax, deg):
    R = trimesh.transformations.rotation_matrix(np.radians(deg), ax, pt)
    return P @ R[:3, :3].T + R[:3, 3]


def sweeps(S):
    """Turn each joint through its sim range (+2.5 deg) and check moving parts / servos against fixed ones, where at
    least one of the pair is a REAL servo mesh (part-to-part is check_fit.py's job). Fail if anything goes > 0.3 mm in."""
    bad = 0
    cache = {}
    def get(n):
        if n not in cache:
            cache[n] = sample_world(n, S)
        return cache[n]
    for jname, sv, ax, (lo, hi), fixed, moving in SWEEPS:
        mid, _, _ = B.servo_pose(sv)
        worst = (0.0, None)
        for a in np.arange(lo - 2.5, hi + 2.51, 5.0):
            for mv in moving:
                for fx in fixed:
                    if not (mv.startswith("S:") or fx.startswith("S:")):
                        continue
                    for A, Bn, sign in ((mv, fx, 1), (fx, mv, -1)):       # points of A inside B
                        mA, PA = get(A); mB, _ = get(Bn)
                        P = rot(PA, mid, ax, a) if A == mv else PA
                        if Bn == mv:                                        # test against the moving body: un-rotate the points
                            P = rot(PA, mid, ax, -a)
                        lo_b, hi_b = mB.bounds[0] - 0.1, mB.bounds[1] + 0.1
                        P = P[np.all((P > lo_b) & (P < hi_b), axis=1)]
                        if not len(P):
                            continue
                        ins = inside_vox(mB, P)
                        if ins.any():
                            _, dist, _ = trimesh.proximity.closest_point(mB, P[ins][:1500])
                            if dist.max() > worst[0]:
                                worst = (float(dist.max()), f"{A} into {Bn} at {a:+.1f} deg")
        flag = "FAIL" if worst[0] > 0.3 else "ok"
        bad += flag == "FAIL"
        print(f"   {jname:9s} {lo:+.1f}..{hi:+.1f} deg: deepest {worst[0]:.2f} mm" + (f" ({worst[1]})" if worst[1] else "") + f" [{flag}]")
    return bad


def main():
    S = servo_local()
    bad = 0
    print("real STS3215 mesh in our servo frame: x %.1f..%.1f  z %.1f..%.1f (our box: x -10.2..35.2, z -34.7..+1.7 horn)"
          % (S.bounds[0][0], S.bounds[1][0], S.bounds[0][2], S.bounds[1][2]))
    for sname, part in PARTS.items():
        pm = part_in_servo(part, sname)
        n_in, depth = overlap(pm, S)
        flag = "FAIL" if depth > 0.3 else "ok"
        bad += flag == "FAIL"
        print(f"\n== {sname} servo held by {part}: part reaches {depth:.2f} mm into the real servo ({n_in} surface samples inside) [{flag}]")
        for face in ("out", "back"):
            for r in screw_report(pm, S, face):
                if not r["hole"]:
                    print(f"   {face:4s} hole {r['x']:5.2f}/{r['y']:+.2f}: part covers the servo hole but has NO hole"); continue
                f = []
                if not all(np.isfinite([r["off"], r["gap"], r["under"], r["thread"]])): f.append("NOT MEASURED")
                if r["off"] > 0.3: f.append("hole off")
                if r["gap"] > 0.2: f.append("AIR GAP")
                if r["thread"] < 2.5: f.append("short thread")
                if r["blocked"]: f.append("PART BLOCKS THE SCREW")
                bad += bool(f)
                print(f"   {face:4s} screw at {r['x']:5.2f} mm, y {r['y']:+.2f}: hole off {r['off']:.2f}  gap {r['gap']:.2f}  "
                      f"plastic under head {r['under']:.2f}  M2x6 thread in servo {r['thread']:.2f}  [{', '.join(f) or 'ok'}]")
    print("\nhorn / hub plates (M3 holes on the horn's 14 mm circle; gap = plate to horn or hub face):")
    for sname, (part, faces) in PLATES.items():
        pm = part_in_servo(part, sname)
        for face in faces:
            for hx, hy, off, gap, blocked in plate_report(pm, S, face):
                if off is None:
                    print(f"   {sname:5s} {face:4s} hole ({hx:+.2f},{hy:+.2f}): no plate there"); bad += 1; continue
                f = []
                if not blocked and (not np.isfinite(off) or off > 0.3): f.append("hole off")
                if not np.isfinite(gap) or abs(gap) > 0.2: f.append("gap")
                if blocked: f.append("PART BLOCKS THE SCREW")
                bad += bool(f)
                print(f"   {sname:5s} {face:4s} {part:22s} hole ({hx:+.2f},{hy:+.2f}): off {off:.2f}  gap {gap:+.2f}  [{', '.join(f) or 'ok'}]")
    print("\njoint sweeps against the real servo meshes:")
    bad += sweeps(S)
    print("\nFAILS:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
