"""Export Ted's visual model (sim/biped.xml) for the live 3D page: tools/twin/model.json + mesh.bin.

Uses MuJoCo's compiled model, so mesh vertices are already in each geom's frame (MuJoCo recentres meshes
and folds the shift into geom_pos/geom_quat). Only visual geoms (group 2) are exported.

    python tools/export_twin.py                       V1: sim/biped.xml -> tools/twin
    python tools/export_twin.py <biped.xml> <folder>  any other body, e.g. V2 -> tools/twin_v2
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(__file__).resolve().parent / "twin"


def main():
    m = mujoco.MjModel.from_xml_path(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "sim" / "biped.xml"))
    OUT.mkdir(exist_ok=True)
    blob, meshes = bytearray(), {}

    def mesh_entry(mid):
        if mid in meshes:
            return meshes[mid]
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        verts = m.mesh_vert[va:va + vn].astype("<f4")
        faces = m.mesh_face[fa:fa + fn].astype("<u2" if vn < 65536 else "<u4")
        while len(blob) % 4:
            blob.append(0)
        e = {"name": m.mesh(mid).name, "vOff": len(blob), "vCount": int(vn)}
        blob.extend(verts.tobytes())
        e["fOff"], e["fCount"], e["fType"] = len(blob), int(fn), "u2" if vn < 65536 else "u4"
        blob.extend(faces.tobytes())
        meshes[mid] = e
        return e

    bodies = []
    for b in range(1, m.nbody):
        joint = None
        for j in range(m.njnt):
            if m.jnt_bodyid[j] == b and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                joint = {"name": m.joint(j).name, "axis": m.jnt_axis[j].round(6).tolist(),
                         "range": m.jnt_range[j].round(4).tolist()}
        bodies.append({"name": m.body(b).name, "parent": int(m.body_parentid[b]) - 1,
                       "pos": m.body_pos[b].round(6).tolist(), "quat": m.body_quat[b].round(6).tolist(),
                       "joint": joint})

    geoms = []
    for g in range(m.ngeom):
        if m.geom_group[g] != 2:
            continue
        t = m.geom_type[g]
        e = {"body": int(m.geom_bodyid[g]) - 1, "pos": m.geom_pos[g].round(6).tolist(),
             "quat": m.geom_quat[g].round(6).tolist(), "rgba": m.geom_rgba[g].round(3).tolist()}
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            e["mesh"] = mesh_entry(m.geom_dataid[g])["name"]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            e["box"] = (2 * m.geom_size[g]).round(6).tolist()
        else:
            continue
        geoms.append(e)

    (OUT / "mesh.bin").write_bytes(bytes(blob))
    (OUT / "model.json").write_text(json.dumps({"bodies": bodies, "geoms": geoms,
                                                "meshes": list(meshes.values())}))
    print(f"{len(bodies)} bodies, {len(geoms)} geoms, {len(meshes)} meshes, mesh.bin {len(blob) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
