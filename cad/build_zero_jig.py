"""Zero jig: Ted lies on his side in it and gravity puts all 5 joints of the lower leg at exactly 0 degrees.

The jig is a flat plate (printed flat, no supports) with pockets cut from the leg parts' own side outlines:
  - hip roll bracket, thigh, shin and foot plate each drop into their pocket  -> hip pitch, knee, ankle
  - the leg's outer faces lie on the plate and the torso's side wall lies on the raised frame  -> hip roll, hip yaw
The right jig is the mirror image. Run after build_cad.py:  ../.venv/bin/python build_zero_jig.py
Writes stl/zero_jig_left.stl and _right.stl (print orientation) and checks the fit against every part at 0 degrees.
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from build123d import Face, Mode, Part, Pos, Wire, export_stl, extrude, mirror, Plane, Rot
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

import build_cad as B

HERE = Path(__file__).parent
CLR = 0.2             # pocket clearance per side (mm)
LEAD = 0.6            # extra clearance in the top 1 mm of each pocket, so the leg drops in
Y_REST = 99.7         # outer faces of thigh and shin: they lie on the plate
Y_WALL = 96.4         # pocket walls reach this far in (the servos end before it)
Y_FOOT = 106.3        # foot plate is wider than the leg: its slot goes this deep
Y_TABLE = 107.7       # underside of the jig
Y_TORSO = 64.0        # torso side wall
X_T, Z_T = (-38.0, 20.0), (203.0, 231.0)     # raised frame under the torso side
load = lambda n: trimesh.load(HERE / "stl" / f"{n}.stl")


def outline(mesh, y):
    """Filled outline of the part cut at height y, as (x, z) polygons (holes ignored)."""
    s = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    return unary_union([Polygon(d[:, [0, 2]]).buffer(0) for d in s.discrete if len(d) > 3])


def slab(shape, y0, y1):
    """Extrude an (x, z) shape from y0 to y1 (y0 < y1)."""
    out = Part()
    for p in (shape.geoms if isinstance(shape, MultiPolygon) else [shape]):
        p = p.simplify(0.02)
        if p.area < 1:
            continue
        w = lambda ring: Wire.make_polygon([(x, y0, z) for x, z in list(ring.coords)[:-1]], close=True)
        f = Face(w(p.exterior), [w(r) for r in p.interiors])
        out += extrude(f, amount=y1 - y0, dir=(0, 1, 0))
    return out


def build():
    link = {"bracket": outline(load("hip_roll_bracket_left"), 98.0), "thigh": outline(load("thigh_left"), 98.0),
            "shin": outline(load("shin_left"), 98.0)}
    foot_up, foot_pl = outline(load("foot_left"), 98.0), outline(load("foot_left"), 102.0)
    foot_pl = foot_pl.union(outline(load("foot_left"), 99.9)).union(outline(load("sole_tpu_left"), 101.0))
    legs = unary_union(list(link.values()))
    frame_out = box(X_T[0], Z_T[0], X_T[1], Z_T[1]); frame_in = frame_out.buffer(-2.4, join_style=2)
    foot_wall = box(-54, -4, 54, 12)
    plate = unary_union([legs.buffer(5), foot_wall, frame_out, box(-38, 140, -30, 205), box(12, 110, 20, 205),
                         box(-11, 140, 22, 152), box(-40, 5, -20, 24), box(9, 12, 40, 24),
                         box(-40, 16, -32, 150), box(24, 16, 32, 116), box(12, 108, 32, 116)])   # two spines: keep the plate stiff past the knee
    plate = plate.buffer(2).buffer(-2)
    horns = unary_union([Point(0, z).buffer(10.2) for z in (B.Z_PITCH, B.Z_KNEE, B.Z_ANKLE)])   # M3 heads stand proud here
    m2 = [(-29, 124.15), (-29, 144.65), (-10.25, 97.4), (10.25, 97.4)]      # foot tower screws sit 0.8 mm clear already
    heads = unary_union([Point(p).buffer(3.6) for p in m2])
    foot_slot = foot_pl.buffer(CLR, join_style=2)
    # nearer the leg the foot plate is longer (rounded corners), so the upper walls use the outline at their own height
    foot_hi = unary_union([outline(load(n), y) for n in ("foot_left", "sole_tpu_left") for y in (Y_WALL, 98.0, 99.6)]).intersection(box(-60, -5, 60, 5.6))
    foot_slot = foot_slot.union(box(-48.7, -0.5, 48.7, 1.6)); foot_hi = foot_hi.union(box(-50, -0.5, 50, 1.6))   # 0.5 mm spare under the soft sole
    floor = plate.difference(frame_in).difference(horns).difference(heads)
    jig = slab(floor, Y_FOOT, Y_TABLE)
    jig += slab(floor.difference(foot_slot), Y_REST, Y_FOOT)
    tower = foot_up.difference(box(-60, -5, 60, 5.6)).buffer(1.2)                  # foot tower: free, it has no job here
    for y0, y1, c in ((Y_WALL + 1.0, Y_REST, CLR), (Y_WALL, Y_WALL + 1.0, CLR + LEAD)):
        pocket = legs.buffer(c, join_style=2).union(tower).union(foot_hi.buffer(c, join_style=2)).union(foot_slot)
        wall = plate.difference(frame_in).difference(frame_out).difference(pocket)
        wall = wall.intersection(legs.buffer(5).union(foot_wall))
        jig += slab(wall, y0, y1)
    jig += slab(frame_out.difference(frame_in), Y_TORSO, Y_REST)
    return jig, link, foot_pl


def slop(poly, others):
    """Degrees the part can turn in its pocket before it touches a wall."""
    pocket = poly.buffer(CLR, join_style=2); c = poly.centroid
    r = []
    for s in (1, -1):
        a = 0.0
        while a < 5 and pocket.contains(affinity.rotate(poly, s * a, origin=c)):
            a += 0.05
        r.append(a)
    return r


def main():
    jig, link, foot = build()
    print("solids", len(jig.solids()), "volume %.1f cm3" % (jig.volume / 1000), "size", [round(v, 1) for v in jig.bounding_box().size])
    tmp = HERE / "stl" / "_jig_world.stl"; export_stl(jig, str(tmp)); jm = trimesh.load(tmp); tmp.unlink()
    print("watertight", jm.is_watertight)
    # fit at 0 degrees: no point of any part or real servo may be inside the jig, and no jig point inside a part
    import check_servo_fit as C
    S = C.servo_local(); bad = 0
    for n in ["torso_base", "torso_shell", "hip_yaw_bracket_left", "hip_roll_bracket_left", "thigh_left", "shin_left", "foot_left",
              "sole_tpu_left", "S:roll", "S:pitch", "S:knee", "S:ankle"]:
        m, P = C.sample_world(n, S, 40000); worst = 0.0
        J, _ = trimesh.sample.sample_surface(jm, 60000, seed=2)
        for a, pts in ((jm, np.asarray(P)), (m, np.asarray(J))):
            q = pts[np.all((pts > a.bounds[0]) & (pts < a.bounds[1]), axis=1)]
            if len(q):
                i = C.inside_vox(a, q + 1e-4)
                if i.any():
                    worst = max(worst, float(trimesh.proximity.closest_point(a, q[i][:1500])[1].max()))
        bad += worst > 0.05
        print(f"  {n:24s} reaches {worst:.2f} mm into the jig")
    for k, p in {**link, "foot": foot}.items():
        print(f"  {k:8s} can turn {slop(p, None)} deg in its pocket")
    for side in ("left", "right"):
        j = jig if side == "left" else mirror(jig, about=Plane.XZ)
        j = Rot(-90 if side == "left" else 90, 0, 0) * j                           # table side down
        b = j.bounding_box(); j = Pos(-b.min.X, -b.min.Y, -b.min.Z) * j
        export_stl(j, str(HERE / "stl" / f"zero_jig_{side}.stl"), tolerance=0.02)
        e = trimesh.load(HERE / "stl" / f"zero_jig_{side}.stl"); low = e.triangles_center[:, 2] < 0.01
        print(side, "print size", e.extents.round(1), "watertight", e.is_watertight, "bed contact mm2", round(float(e.area_faces[low].sum())))
    print("FAIL" if bad else "FIT OK")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
