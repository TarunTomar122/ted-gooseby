"""Side-by-side pictures of Ted V2 open (microduck_v2) and Ted V2 closed (this folder), rendered from the two twins with
MuJoCo (orthographic, same scale), a plan view of the footprints and one 3/4 picture of the closed robot in its home
crouch (white covers, orange shoes, dark servos). Writes into reports/microduck_closed_1219/.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "reports" / "microduck_closed_1219"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import design as V  # noqa: E402

MODELS = {"Ted V2 open": HERE.parent / "microduck_v2" / "sim" / "biped.xml", "Ted V2 closed": HERE / "sim" / "biped.xml"}
SAN_KEY = {"Ted V2 open": "v2_open", "Ted V2 closed": "v2_closed"}
CLOSED_RGBA = {"_yaw": (0.96, 0.955, 0.94, 1), "_roll": (0.96, 0.955, 0.94, 1), "_pitch": (0.96, 0.955, 0.94, 1), "_cover": (0.96, 0.955, 0.94, 1),
               "_ankle": (0.91, 0.50, 0.23, 1), "_knee": (0.80, 0.81, 0.80, 1), "_sole": (0.13, 0.13, 0.14, 1),
               "torso_shell": (0.96, 0.955, 0.94, 1), "face_panel": (0.08, 0.09, 0.11, 1)}


def recolour(m):
    """Closed-model colours: white covers, orange shoes, grey open shin, dark soles (servos stay dark)."""
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        nm = m.mesh(m.geom_dataid[g]).name
        if "servo" in nm:
            continue
        for k, c in CLOSED_RGBA.items():
            if nm.endswith(k) or nm == k:
                m.geom_rgba[g] = c
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONTB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
W, H = 900, 1000


def shot(path, az, el, pose="home", span=0.36, z=0.15, motors=True, closed_colours=None):
    m = mujoco.MjModel.from_xml_path(str(path))
    if closed_colours if closed_colours is not None else (Path(path).resolve().parent.parent == HERE):
        recolour(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    m.vis.quality.shadowsize = 8192
    m.vis.headlight.ambient[:] = 0.42
    m.vis.headlight.diffuse[:] = 0.42
    m.mat_texrepeat[:] = [24, 24]
    d = mujoco.MjData(m)
    if pose == "home":
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        d.qpos[2] = 0.2
        d.qpos[3] = 1
    mujoco.mj_forward(m, d)
    if pose != "home":
        low = min(d.geom_xpos[g][2] for g in range(m.ngeom) if m.geom_contype[g] == 3) - 0.003
        d.qpos[2] -= low
        mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, z]
    cam.distance, cam.azimuth, cam.elevation = 1.2, az, el
    cam.orthographic = 1
    m.vis.global_.fovy = span * 1000 / 1.2 / 1000 * 57.2958 if False else m.vis.global_.fovy
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    r.update_scene(d, cam, opt)
    # orthographic extent: MuJoCo uses fovy as the vertical size in metres for orthographic cameras
    r.scene.camera[0].frustum_top = span / 2
    r.scene.camera[1].frustum_top = span / 2
    r.scene.camera[0].frustum_bottom = -span / 2
    r.scene.camera[1].frustum_bottom = -span / 2
    w = span / 2 * W / H
    for c in r.scene.camera:
        c.frustum_center = 0
        c.frustum_width = w
    img = r.render()
    r.close()
    return Image.fromarray(img)


def label(img, title, lines):
    pad = 150
    canvas = Image.new("RGB", (img.width, img.height + pad), (246, 246, 244))
    canvas.paste(img, (0, 0))
    dr = ImageDraw.Draw(canvas)
    dr.text((30, img.height + 14), title, fill=(25, 30, 33), font=ImageFont.truetype(FONTB, 38))
    f = ImageFont.truetype(FONT, 26)
    for i, ln in enumerate(lines):
        dr.text((30, img.height + 64 + 32 * i), ln, fill=(70, 78, 82), font=f)
    return canvas


def pair(az, el, name, lines, pose="home"):
    ims = [label(shot(p, az, el, pose), t, lines[t]) for t, p in MODELS.items()]
    out = Image.new("RGB", (sum(i.width for i in ims) + 20, ims[0].height), (210, 212, 210))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width + 20
    out.save(OUT / name)
    print("wrote", OUT / name)
    return out


def footprint(san):
    """Plan view of the soles in the home pose, both robots on one sheet, 4 px / mm."""
    s = 4.0
    Wp, Hp = 1840, 760
    img = Image.new("RGB", (Wp, Hp), (250, 250, 248))
    dr = ImageDraw.Draw(img)
    f, fb = ImageFont.truetype(FONT, 24), ImageFont.truetype(FONTB, 30)
    for k, (title, path) in enumerate(MODELS.items()):
        m = mujoco.MjModel.from_xml_path(str(path))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        ox, oy = 460 + k * 920, 390          # screen position of the robot centre
        P = lambda x, y: (ox - y * 1000 * s, oy - x * 1000 * s)   # forward = up, left = left
        dr.text((ox - 420, 18), title, fill=(25, 30, 33), font=fb)
        for side in "lr":
            pts = []
            for g in range(m.ngeom):
                if m.body(m.geom_bodyid[g]).name == f"{side}_foot" and m.geom_contype[g] == 3:
                    R, p, sz = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                        pts += [p + R @ np.array([a * sz[0], b * sz[1], 0]) for a in (-1, 1) for b in (-1, 1)]
                    else:
                        ax = R[:, 2] * sz[1]
                        pts += [e + sz[0] * np.array([np.cos(t), np.sin(t), 0]) for e in (p - ax, p + ax) for t in np.linspace(0, 6.28, 12)]
            pts = np.array(pts)
            x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
            a, b = P(x1, y1), P(x0, y0)
            dr.rounded_rectangle([a, b], radius=int(8 * s) if k else int(11 * s), fill=(214, 222, 224), outline=(60, 70, 74), width=3)
            ank = d.xanchor[m.joint(f"{side}_ankle").id]
            yaw = d.xanchor[m.joint(f"{side}_hip_yaw").id]
            dr.line([P(x0 - 0.012, ank[1]), P(x1 + 0.012, ank[1])], fill=(150, 156, 160), width=2)
            dr.ellipse([P(yaw[0], yaw[1])[0] - 7, P(yaw[0], yaw[1])[1] - 7, P(yaw[0], yaw[1])[0] + 7, P(yaw[0], yaw[1])[1] + 7], outline=(200, 90, 40), width=3)
        c = d.subtree_com[1]
        cx, cy = P(c[0], c[1])
        dr.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(30, 110, 200))
        v = san[SAN_KEY[title]]
        txt = [f"stance (foot centres) {v['stance_width_mm']:.0f} mm, gap between soles {v['inner_sole_gap_mm']:.0f} mm",
               f"sole {v['sole_length_mm']:.0f} x {v['sole_width_mm']:.0f} mm, support polygon {v['support_polygon_area_cm2']:.0f} cm2",
               f"CoM (blue) {v['com_margin_to_polygon_edge_mm']:.0f} mm from the heel edge; {v['com_margin_flat_contact_mm']:.0f} mm on flat-ground contact"]
        for i, t in enumerate(txt):
            dr.text((ox - 420, Hp - 120 + 32 * i), t, fill=(60, 66, 70), font=f)
    dr.line([(920, 60), (920, Hp - 140)], fill=(200, 200, 200), width=2)
    dr.text((20, 60), "plan view, home pose, 4 px/mm, forward is up", fill=(120, 120, 120), font=f)
    img.save(OUT / "footprint.png")
    print("wrote", OUT / "footprint.png")


if __name__ == "__main__":
    san = json.loads((HERE / "sanity.json").read_text())
    lines = {}
    for t, k in SAN_KEY.items():
        v = san[k]
        lines[t] = [f"mass {v['mass_kg'] * 1000:.0f} g, CoM {v['com_height_mm']:.1f} mm high, leg {v['leg_mass_g_each']:.0f} g each",
                    f"sole {v['sole_length_mm']:.0f} x {v['sole_width_mm']:.0f} mm, stood 5 s: {v['stood_5s']}"]
    a = pair(180, 0, "compare_front.png", lines)
    b = pair(145, -18, "compare_34.png", lines)
    s = pair(90, 0, "compare_side.png", lines)
    sheet = Image.new("RGB", (a.width, a.height + b.height + 20), (210, 212, 210))
    sheet.paste(a, (0, 0))
    sheet.paste(b, (0, a.height + 20))
    sheet.save(OUT / "compare.png")
    footprint(san)
    hero = shot(MODELS["Ted V2 closed"], 145, -16, "home", span=0.33, z=0.145)
    hero.save(OUT / "closed_34_home.png")
    print("wrote", OUT / "closed_34_home.png")
