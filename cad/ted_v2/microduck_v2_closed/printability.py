"""Printability screen of the ACTUAL print exports (print/*.stl, left and right, already turned onto the bed by
build.py; the right parts use the mirrored rotation). For each file:
- print orientation: the six axis-aligned ones are scored by unsupported overhang area (faces steeper than 45 deg below
  horizontal that are not on the bed); the build.py choice is reported next to the best one;
- wall thickness: 20 000 surface samples, ray cast inward along the normal to the opposite face;
- size vs the Bambu P2S bed (256 x 256 x 256).
Writes printability.json. Mesh-based screen, not a slicer.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import PRINT_ROT  # noqa: E402

PARTS = sorted(p.stem for p in (HERE / "print").glob("*.stl"))
ORIENT = {"z up": (0, 0, 0), "z down": (180, 0, 0), "x up": (0, -90, 0), "x down": (0, 90, 0), "y up": (90, 0, 0), "y down": (-90, 0, 0)}


def turned(m, rot):
    R = Rotation.from_euler("xyz", rot, degrees=True).as_matrix()
    v = m.vertices @ R.T
    v[:, 2] -= v[:, 2].min()
    return trimesh.Trimesh(v, m.faces, process=False)


def overhang(m, angle=45.0, bed=0.3):
    n = m.face_normals
    c = m.triangles_center
    a = m.area_faces
    down = n[:, 2] < -np.cos(np.radians(angle))
    on_bed = c[:, 2] < bed
    flat_bed = (n[:, 2] < -0.99) & on_bed
    return float(a[down & ~on_bed].sum()), float(a[flat_bed].sum())


def thickness(m, n=20000):
    P, fi = trimesh.sample.sample_surface(m, n, seed=0)
    N = m.face_normals[fi]
    o = P - N * 0.02
    loc, idx, _ = m.ray.intersects_location(o, -N, multiple_hits=False)
    t = np.full(len(P), np.nan)
    t[idx] = np.linalg.norm(loc - o[idx], axis=1) + 0.02
    ok = np.isfinite(t)
    return t[ok], P[ok]


def main():
    out = {}
    for name in PARTS:
        m = trimesh.load(HERE / "print" / f"{name}.stl")
        scores = {k: overhang(turned(m, r)) for k, r in ORIENT.items()}
        best = min(scores, key=lambda k: (round(scores[k][0], -1), -scores[k][1]))
        chosen = overhang(m)
        t, P = thickness(m, 40000)
        thin = t < 2.0
        ext = m.extents
        base = name.replace("_left", "").replace("_right", "")
        rec = dict(volume_cm3=round(m.volume / 1000, 2), watertight=bool(m.is_volume), bodies=int(m.body_count),
                   print_rotation_deg=PRINT_ROT.get(base), on_bed=bool(abs(m.bounds[0, 2]) < 1e-3),
                   overhang_mm2_as_exported=round(chosen[0]), bed_contact_mm2=round(chosen[1]),
                   best_axis_orientation_of_export=best, overhang_mm2_best=round(scores[best][0]),
                   wall_p1_mm=round(float(np.percentile(t, 1)), 2), wall_p5_mm=round(float(np.percentile(t, 5)), 2),
                   wall_median_mm=round(float(np.median(t)), 2), area_below_2mm_pct=round(100 * thin.mean(), 2),
                   area_below_1p2mm_pct=round(100 * float((t < 1.2).mean()), 2),
                   thin_region_bbox=None if not thin.any() else [P[thin].min(0).round(1).tolist(), P[thin].max(0).round(1).tolist()],
                   print_extents_mm=ext.round(1).tolist(), fits_p2s_bed=bool((ext <= 256).all()))
        out[name] = rec
        print(f"{name:24s} overhang {rec['overhang_mm2_as_exported']:5d} mm2 (best {best}: {rec['overhang_mm2_best']}), bed {rec['bed_contact_mm2']:5d} mm2, "
              f"wall p1 {rec['wall_p1_mm']} p5 {rec['wall_p5_mm']}, <1.2mm {rec['area_below_1p2mm_pct']}%, ext {rec['print_extents_mm']}", flush=True)
    (HERE / "printability.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
