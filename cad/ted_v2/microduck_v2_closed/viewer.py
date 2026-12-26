"""Offline Three.js viewer: Ted V1, open Ted V2 (microduck_v2) and closed Ted V2 side by side, meshes straight from the
three twins (legs straight).
Usage: python viewer.py /path/to/node_modules   (three@0.160.0 + esbuild, as ../viewer.py)
Writes reports/microduck_closed_1219/viewer.html.
"""
import base64
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = [REPO / "sim" / "biped.xml", HERE.parent / "microduck_v2" / "sim" / "biped.xml", HERE / "sim" / "biped.xml"]


def parts(src, v2, closed=False):
    root = ET.parse(src)
    folder = src.parent / root.find("compiler").get("meshdir")
    paths = {m.get("name"): folder / m.get("file") for m in root.findall("asset/mesh")}

    def visit(b, base):
        origin = base + np.fromstring(b.get("pos"), sep=" ") * 1000
        for g in b.findall("geom"):
            key = g.get("mesh")
            if not key:
                continue
            m = trimesh.load(paths[key])
            m.apply_scale(1000.0 / 1000.0)
            m.apply_translation(origin + np.fromstring(g.get("pos", "0 0 0"), sep=" ") * 1000)
            servo = "servo" in key
            new = v2 and key[:2] in ("l_", "r_") and not servo and "sole" not in key
            color = ("#2f8f9d" if new else "#262b33" if servo else "#171b20" if key == "face"
                     else "#33373c" if "sole" in key else "#e1e4e6")
            if closed and new:   # Open Duck colours: white covers, orange shoes, open grey shin
                color = "#e9813a" if key.endswith("_ankle") else "#9aa0a4" if key.endswith("_knee") else "#fafaf8"
            if closed and not new:   # head v12: white shell, black face panel, module colours
                color = {"torso_shell": "#fafaf8", "face_panel": "#15181c", "head_oled_glass": "#0b0d10", "head_oled_glow": "#8fd8ff",
                         "head_oled_pcb": "#1f4a8c", "head_cam_body": "#202326", "head_cam_lens": "#0b0d10", "head_flex": "#c9822a",
                         "head_xiao": "#1f5a34", "head_xiao_parts": "#b4b6b8"}.get(key, color)
            yield key, m, color, new
        for c in b.findall("body"):
            yield from visit(c, origin)

    yield from visit(root.find("worldbody/body"), np.zeros(3))


def enc(a, t):
    return base64.b64encode(np.asarray(a, t).tobytes()).decode()


if __name__ == "__main__":
    mods = Path(sys.argv[1]).resolve()
    index, models = {}, []
    for i, src in enumerate(MODELS):
        items = []
        for key, m, c, new in parts(src, i >= 1, i == 2):
            mid = m.bounds.mean(0)
            v, f = enc(np.round(m.vertices - mid, 4), "f"), enc(m.faces, "I")
            items.append([key, index.setdefault((v, f), len(index)), mid.tolist(), c, new])
        models.append(items)
    js = subprocess.check_output([str(mods / ".bin/esbuild"), "--bundle", "--minify", "--legal-comments=inline"],
                                 cwd=mods.parent, input=(HERE / "viewer" / "viewer.js").read_bytes()).decode()
    html = (HERE / "viewer" / "template.html").read_text()
    html = html.replace("/*DATA*/", json.dumps([models, list(index)], separators=(",", ":"))).replace("/*CODE*/", js) \
        .replace("/*LICENSE*/", (mods / "three/LICENSE").read_text())
    out = REPO / "reports" / "microduck_closed_1219" / "viewer.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB")
