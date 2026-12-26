"""Mount check of every V2 servo pocket and horn plate against the REAL STS3215 mesh (cad/vendor), with the V1 rules of
cad/check_servo_fit.py: part reaches <= 0.3 mm into the servo; each case screw has a hole, is off <= 0.3 mm, gap to the
case <= 0.2 mm, >= 2.5 mm of M2x6 thread in the servo and is not blocked; each horn plate has 4 M3 holes on the horn,
off <= 0.3, |gap| <= 0.2, not blocked. Reads stl/*_left.stl (run build.py first). Writes fit.json. Exit 1 on any fail.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
try:
    import fcl          # python-fcl: PYTHONPATH=reports/night_1217/cad_deps
except ImportError:     # pragma: no cover
    fcl = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design as V  # noqa: E402
from design import B  # noqa: E402

sys.path.insert(0, str(V.CAD))
import check_servo_fit as fit  # noqa: E402

STL = HERE / "stl"
# servo -> (part that holds the case, [(part bolted to the horns, faces)])
MOUNTS = {
    "yaw": ("torso_base", [("hip_yaw_bracket_left", ("out",))]),
    "roll": ("hip_yaw_bracket_left", [("hip_roll_bracket_left", ("out", "back"))]),
    "pitch": ("hip_roll_bracket_left", [("thigh_left", ("out", "back"))]),
    "knee": ("thigh_left", [("shin_left", ("out", "back"))]),
    "ankle": ("shin_left", [("foot_left", ("out", "back"))]),
}


def in_servo(part, sname):
    mid, ax, lg = V.servo_pose(sname)
    R = B.frame(ax, lg)
    origin = np.array(mid, float) + B.CASE_FACE * np.array(ax, float)
    m = trimesh.load(STL / f"{part}.stl")
    return trimesh.Trimesh((m.vertices - origin) @ R, m.faces, process=True)


HEAD_D, HEAD_H = 5.5, 2.5      # M3 horn screw head envelope (Astra review): must sit on a flat face, touching nothing else


def head_envelopes():
    """Every M3 horn screw head of roll, pitch, knee and ankle (both plates): a 5.5 x 2.5 mm cylinder standing on the
    plate's outer face (|z| = HORN + TH in the servo frame). Sampled on a 0.25 mm grid against every left-side printed
    part at zero; any sample inside plastic is a fail (reported as mm3). The yaw heads sit in 6.0 mm pockets in the yaw
    plate (1.0 mm left above them) and are not tested here."""
    parts = {p.stem: trimesh.load(p) for p in sorted(STL.glob("*_left.stl"))} | {"torso_base": trimesh.load(STL / "torso_base.stl")}
    g = np.arange(-HEAD_D / 2, HEAD_D / 2 + 1e-9, 0.25)
    gx, gy = np.meshgrid(g, g)
    disk = np.c_[gx.ravel(), gy.ravel()][np.hypot(gx.ravel(), gy.ravel()) <= HEAD_D / 2]
    zs = np.arange(0.125, HEAD_H, 0.25)
    out = []
    W = B.HORN + B.TH
    for sname in ("roll", "pitch", "knee", "ankle"):
        mid, ax, lg = V.servo_pose(sname)
        R = B.frame(ax, lg)
        origin = np.array(mid, float) + B.CASE_FACE * np.array(ax, float)
        for face, sg in (("out", 1), ("back", -1)):
            for hx, hy in B.HORN_HOLES:
                zf = sg * W - B.CASE_FACE                       # plate outer face in the servo frame (case-face origin)
                pts = np.array([[hx + dx, hy + dy, zf + sg * z] for dx, dy in disk for z in zs])
                w = pts @ R.T + origin
                hits = {}
                for nm, m in parts.items():
                    k = int(m.contains(w).sum())
                    if k:
                        hits[nm] = round(k * 0.25 ** 3, 2)
                out.append(dict(servo=sname, face=face, x=hx, y=hy, plastic_mm3=hits, ok=not hits))
    nbad = sum(not h["ok"] for h in out)
    print(f"horn screw heads (5.5 x 2.5): {len(out) - nbad}/{len(out)} clear", flush=True)
    for h in out:
        if not h["ok"]:
            print("   FAIL head", h)
    return out


def head_sweeps():
    """Every M3 horn screw head (clearance.horn_heads, 36 per leg, both legs) over full single-joint sweeps at 1 deg, from
    straight legs and from home, against every object on another link (printed parts, servos, plug keep-outs, the other
    leg); plus, at zero, each head against the servos, plugs and covers of its own link. Needs python-fcl
    (PYTHONPATH=reports/night_1217/cad_deps)."""
    import clearance as C
    A = C.Assembly(HERE / "sim" / "biped.xml")
    hp = [i for i, (a, b) in enumerate(A.pairs) if "_head" in a or "_head" in b]
    ia, ib = A.ia[hp], A.ib[hp]
    fails = {}
    nposes = 0
    for i, j in enumerate(C.JOINTS):
        lo, hi = V.LIMITS[j]
        for bn, base in (("straight", np.zeros(5)), ("home", C.HOME)):
            for a in np.unique(np.r_[np.arange(lo, hi, 1.0), hi]):
                l = base.copy()
                l[i] = a
                q = np.radians(np.r_[l, C.mirror_q(base)])     # left leg swept, right leg held at the base pose (as clearance.py)
                A.place(q)
                nposes += 1
                ok = np.all((A.hi[ia] >= A.lo[ib]) & (A.hi[ib] >= A.lo[ia]), axis=1)
                for k in np.where(ok)[0]:
                    x, y = A.pairs[hp[k]]
                    if fcl.collide(A.obj[x], A.obj[y], A.req, fcl.CollisionResult()):
                        fails.setdefault(f"{x} / {y}", []).append(f"{j} {a:g} ({bn})")
    # static: heads against the other objects of their own link (servos, plugs, covers), at zero
    A.place(np.zeros(10))
    own = {"yaw": "yaw", "roll": "roll", "pitch": "pitch", "knee": "knee", "ankle": "ankle"}
    for h in [n for n in A.names if "_head" in n]:
        sv = h[2:].split("_head")[0]
        for n in A.names:
            if n == h or "_head" in n or A.body[n] != A.body[h] or n == f"{h[:2]}{own[sv]}":
                continue
            if fcl.collide(A.obj[h], A.obj[n], A.req, fcl.CollisionResult()):
                fails.setdefault(f"{h} / {n}", []).append("zero (same link)")
    nh = sum("_head" in n for n in A.names)
    print(f"horn screw heads over full sweeps (1 deg, straight + home, left leg swept, {nposes} poses, {nh} heads): "
          f"{len(fails)} colliding pairs", flush=True)
    for k, v in fails.items():
        print(f"   FAIL {k}: {len(v)} poses, {v[0]} .. {v[-1]}")
    return fails


def main():
    S = fit.servo_local()
    res, bad = {}, 0
    for sname, (holder, plates) in MOUNTS.items():
        row = {}
        pm = in_servo(holder, sname)
        n, depth = fit.overlap(pm, S, 30000)
        row["holder"] = holder
        row["holder_depth_mm"] = round(depth, 3)
        bad += depth > 0.3
        screws = []
        for face in ("out", "back"):
            for r in fit.screw_report(pm, S, face):
                if r["hole"] and not r.get("blocked") and not np.isfinite(r["gap"]):
                    # the +-3 mm scan window caught plastic beside the hole (e.g. the roll bracket's top plate just above
                    # the pitch servo's near holes) but nothing sits on the case around it: not a clamp, no screw there
                    row.setdefault("beside_not_on", []).append(dict(face=face, x=r["x"], y=r["y"]))
                    continue
                ok = r["hole"] and not r.get("blocked") and r["off"] <= 0.3 and r["gap"] <= 0.2 and r["thread"] >= 2.5 \
                    and np.isfinite([r["off"], r["gap"], r["thread"]]).all()
                screws.append({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
                               for k, v in r.items()} | {"ok": bool(ok)})
                bad += not ok
        row["case_screws"] = screws
        bad += len(screws) < 4
        row["plates"] = {}
        for part, faces in plates:
            qm = in_servo(part, sname)
            n2, d2 = fit.overlap(qm, S, 30000)
            prow = {"depth_mm": round(d2, 3), "holes": []}
            bad += d2 > 0.3
            for face in faces:
                for hx, hy, *rest in fit.plate_report(qm, S, face):
                    if not rest or rest[0] is None:
                        prow["holes"].append(dict(face=face, x=hx, y=hy, plate=False, ok=False))
                        bad += 1
                        continue
                    off, gap, blocked = rest
                    ok = (not blocked) and np.isfinite(off) and off <= 0.3 and np.isfinite(gap) and abs(gap) <= 0.2
                    bad += not ok
                    prow["holes"].append(dict(face=face, x=hx, y=hy, off=round(off, 3), gap=round(gap, 3), blocked=bool(blocked), ok=bool(ok)))
            row["plates"][part] = prow
        res[sname] = row
        print(f"{sname:5s} held by {holder:22s} depth {depth:.2f} mm, {sum(s['ok'] for s in screws)}/{len(screws)} case screws ok; "
              + "; ".join(f"{p}: depth {v['depth_mm']:.2f}, {sum(h['ok'] for h in v['holes'])}/{len(v['holes'])} horn holes ok"
                          for p, v in row["plates"].items()), flush=True)
        for s in screws:
            if not s["ok"]:
                print("   FAIL screw", s)
    heads = head_envelopes()
    res["horn_screw_heads"] = heads
    bad += sum(not h["ok"] for h in heads)
    sw = head_sweeps()
    res["horn_screw_heads_swept"] = sw
    bad += len(sw)
    res["fails"] = int(bad)
    (HERE / "fit.json").write_text(json.dumps(res, indent=1) + "\n")
    print("FAILS:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
