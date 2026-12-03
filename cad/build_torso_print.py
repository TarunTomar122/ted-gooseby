"""Lay the torso parts flat for printing: stl/torso1_*.stl (run build_cad.py first).

Orientation per part (supports: tree, build plate only):
  torso_base       as built, plate on the bed (counterbores open on the bed face)
  electronics_deck as built, plate on the bed, standoffs up
  torso_shell      roof on the bed (smooth top), open bottom up; only the roof fillet lip and the face opening need support
  tether_fin       lying on its side (the screw pilots go sideways into the pillars, so they print as holes in the plate)
  face_panel       front face on the bed, sensor holder up (black filament)
  eye_left/right   front face on the bed
"""
import numpy as np
import trimesh
from check_servo_fit import HERE

STL = HERE / "stl"
R = {
    "torso_base": np.eye(3),
    "electronics_deck": np.eye(3),
    "torso_shell": np.diag([1.0, -1.0, -1.0]),                     # 180 deg about x: roof down
    "tether_fin": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),   # x (thickness) -> z
    "face_panel": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),   # +x (front) -> -z (bed)
    "eye_left": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
    "eye_right": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
}

for name, rot in R.items():
    m = trimesh.load(STL / f"{name}.stl")
    assert abs(np.linalg.det(rot) - 1) < 1e-9
    v = m.vertices @ rot.T
    v -= [v[:, 0].mean(), v[:, 1].mean(), v[:, 2].min()]
    out = trimesh.Trimesh(v, m.faces, process=True)
    parts = out.split(only_watertight=False)
    out = trimesh.util.concatenate([b for b in parts if len(b.faces) > 50])   # drop stray tessellation triangles
    out.merge_vertices(); out.remove_unreferenced_vertices()
    out.export(STL / f"torso1_{name}.stl")
    e = out.extents
    print(f"{name:18s} {e[0]:6.1f} x {e[1]:6.1f} x {e[2]:6.1f} mm  watertight {out.is_watertight}  bodies {len(out.split(only_watertight=False))}")
