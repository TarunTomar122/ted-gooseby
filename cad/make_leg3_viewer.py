"""3D viewer for leg print v3: both legs' printed parts in orange, each holding the REAL STS3215 model (the SO-101 mesh,
with its raised label strip and back pad), the rest of the robot faded. Out: print/leg_v3_viewer.html"""
import json, base64
import numpy as np
import build_cad as B
import check_servo_fit as C

B.build()
ORANGE = "#f08a24"
PARTS = ("hip_yaw_bracket", "hip_roll_bracket", "thigh", "shin", "foot")
HI = {f"{p} ({s})" for p in PARTS for s in ("left", "right")}
S = C.servo_local()
items, seen = [], {}
for m in B.MESHES:
    name = m["name"]
    if name.endswith("STS3215") and "yaw servo" not in name or (name.endswith("STS3215") and "hip yaw" in name):
        seen.setdefault(name, m["explode"].tolist())          # replaced by the real servo below
        continue
    hi = name in HI
    v = m["verts"].astype(np.float32); t = m["tris"].astype(np.uint32)
    items.append(dict(name=name + ("  <- PRINT v3" if hi else ""), group=m["group"], color=ORANGE if hi else m["color"],
                      fade=not hi, ex=m["explode"].tolist(),
                      v=base64.b64encode(v.tobytes()).decode(), t=base64.b64encode(t.tobytes()).decode()))
POSE = {"hip yaw servo": "yaw", "hip roll servo": "roll", "hip pitch servo": "pitch", "knee servo": "knee", "ankle servo": "ankle"}
for name, ex in seen.items():
    key = POSE[name.split(" (")[0]]
    R, o = C.to_world(key)
    v = S.vertices @ R.T + o
    t = S.faces
    if "(right)" in name:
        v = v * np.array([1, -1, 1]); t = t[:, ::-1]
    items.append(dict(name=name.replace("STS3215", "STS3215 (real model)"), group="servos", color="#2a2a2c", fade=False, ex=ex,
                      v=base64.b64encode(v.astype(np.float32).tobytes()).decode(),
                      t=base64.b64encode(np.ascontiguousarray(t).astype(np.uint32).tobytes()).decode()))
html = (B.OUT / "viewer_template.html").read_text().replace("/*DATA*/null", json.dumps(items))
rep = [
    ("<title>Biped v1 (compact) assembly</title>", "<title>Leg print v3</title>"),
    ("<h1>Biped v1 (compact)</h1>", "<h1>Leg print v3: left + right</h1>"),
    ('<div class="sub">10 × STS3215 · printed parts in white PLA</div>',
     '<div class="sub"><b style="color:#f08a24">Orange</b> = the 10 parts to print (2 plates, 3 h 34 min + 76 g each). '
     'Servos = the real STS3215 model. Use Explode and turn the leg to see the rim strips and pockets on each servo wall.</div>'),
    ("m.userData = { name: d.name, group: d.group,", "m.userData = { fade: !!d.fade, name: d.name, group: d.group,"),
    ("    m.material.transparent = ghost && shellLike; m.material.opacity = ghost && shellLike ? 0.18 : 1;\n"
     "    m.material.depthWrite = !(ghost && shellLike);\n"
     "    m.castShadow = !(ghost && shellLike);",
     "    const see = m.userData.fade || (ghost && shellLike);\n"
     "    m.material.transparent = see; m.material.opacity = m.userData.fade ? 0.1 : see ? 0.18 : 1;\n"
     "    m.material.depthWrite = !see;\n"
     "    m.castShadow = !see;"),
    ("controls.target.set(0, 165, 0);", "controls.target.set(0, 95, 0);"),
    ("camera.position.set(560, 360, 760);", "camera.position.set(420, 250, 420);"),
]
for a, b in rep:
    assert html.count(a) == 1, a[:50]
    html = html.replace(a, b)
(B.OUT / "print" / "leg_v3_viewer.html").write_text(html)
print("wrote print/leg_v3_viewer.html", len(items), "meshes,", len(seen), "real servos")
