"""Overlap check of head v12 (cad/head_v10/build_head_v12.py) on the CLOSED V2 torso: shell, face panel and modules
against the V2 torso base, the unchanged V2 deck, the deck screw heads, the tether fin and the V2 electronics layout
(battery crosswise at the back), plus module-to-module. No pair is skipped, the shell vs the tether fin and the XIAO
board vs its own parts included. Also lowers the shell onto base + deck + fin from above (assembly path). All in V1
torso coordinates, the same placement as the build (TORSO_SHIFT). Writes head_check.json. Exit 1 on overlap."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hashlib  # noqa: E402

import trimesh  # noqa: E402
from build123d import import_step  # noqa: E402

import design as V  # noqa: E402
from design import B, Box, Cylinder, Part, Pos  # noqa: E402

STL = HERE / "stl"

TOL = 0.05   # mm3


def main():
    H = V.head()
    parts = {k: H[k] for k in ("shell", "panel") + V.HEAD_MODULES}
    # the head solids must be the ones in cad/head_v10/v12_*.stl (same generator): volumes agree within 0.5 %
    files = {}
    for k in parts:
        f = V.HEAD_DIR / f"v12_{k}.stl"
        m = trimesh.load(f)
        files[f.name] = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest()[:16], stl_mm3=round(float(m.volume), 1),
                             solid_mm3=round(parts[k].volume, 1))
        assert abs(m.volume - parts[k].volume) <= 0.005 * parts[k].volume + 0.5, f"{f.name} differs from the built v12 solid"
    # the torso base and deck are the exported build solids (stl/*.step, world frame), moved back to V1 torso coordinates
    back = Pos(*[-c for c in V.TORSO_SHIFT])
    base, deck = (back * import_step(str(STL / f"{n}.step")) for n in ("torso_base", "electronics_deck"))
    for n in ("torso_base", "electronics_deck"):
        f = STL / f"{n}.step"
        files[f"stl/{f.name}"] = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest()[:16])
    heads = sum((Pos(hx, hy, B.ZDT + 1.0) * Cylinder(2.1, 2.0) for hx, hy in V.DECK_SCREWS), start=Part())
    inside = {"torso base (exported)": base, "deck (exported)": deck, "deck screw heads": heads,
              "tether fin": B.part_tether()}
    for name, c, sz, _col, kind in V.electronics():
        if "VL53L7CX" in name:
            continue                                      # the XIAO camera replaces the depth sensor
        inside[name[:34]] = Pos(*c) * Box(*sz)
    rows, touch, bad = [], [], 0
    for an, a in parts.items():
        for bn, b in inside.items():
            v = (a & b).volume
            if v > TOL:
                rows.append(dict(a=an, b=bn, mm3=round(v, 2))); bad += 1
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = (parts[a] & parts[b]).volume
            if v > TOL:
                rows.append(dict(a=a, b=b, mm3=round(v, 2))); bad += 1
            elif (parts[a] & parts[b]).area > 0.01:
                touch.append(f"{a} x {b}")
    ctx = inside["torso base (exported)"] + inside["deck (exported)"] + inside["tether fin"]
    path = [(dz, round((Pos(0, 0, dz) * H["shell"] & ctx).volume, 2)) for dz in (0.5, 1, 2, 3, 5, 10, 20, 35, 50, 70, 90, 110)]
    path_ok = all(v < TOL for _, v in path)
    out = dict(head="v12", inputs=files, overlaps=rows, n_overlaps=bad, skipped_pairs=[], touching=touch,
               assembly_path_clear=path_ok, assembly_path_mm3=path, checked_against=list(inside))
    (HERE / "head_check.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(f"OVERLAP {r['a']} x {r['b']}: {r['mm3']} mm3")
    print("ALL CLEAR" if bad == 0 else f"{bad} overlaps", "| no pair skipped |", len(parts), "head bodies x", len(inside),
          "torso bodies + head pairs | assembly path", "CLEAR" if path_ok else path)
    return bad + (0 if path_ok else 1)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
