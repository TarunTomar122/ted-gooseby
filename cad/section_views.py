"""Cross-sections through every servo wall of the leg, cut from the exported STLs and the REAL STS3215 mesh.
Each cut is across the servo (looking along its body) at a case-screw position: horn-face screws at 29.0 mm from the
shaft, back screws at 32.75 mm, plus one through the back pad (25 mm). Out: print/leg_v3_sections.png (and a
side-by-side with the printed v2 when the v2 STLs are given)."""
import sys
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
import check_servo_fit as C

S = C.servo_local()
HOLDERS = [("ankle", "foot_left", "foot"), ("knee", "thigh_left", "thigh"), ("roll", "hip_yaw_bracket_left", "hip yaw bracket"),
           ("pitch", "hip_roll_bracket_left", "hip roll bracket")]
CUTS = [(29.0, "at the horn-face screws (29.0 mm)"), (32.75, "at the back screws (32.75 mm)"), (25.0, "through the back pad (25 mm)")]
SC = 14   # px per mm


def font(n):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)
    except Exception:
        return ImageFont.load_default()


def polys(mesh, x):
    sec = mesh.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
    if sec is None:
        return []
    T = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, -x], [0, 0, 0, 1]], float)
    p2, _ = sec.to_2D(to_2D=T)
    return p2.polygons_full


def draw_poly(d, pg, X, fill, outline):
    d.polygon([X(*c) for c in pg.exterior.coords], fill=fill, outline=outline)
    for h in pg.interiors:
        d.polygon([X(*c) for c in h.coords], fill=(250, 249, 246), outline=outline)


def panel(sname, part, x, title):
    W, H = 30 * SC, 52 * SC
    im = Image.new("RGB", (W, H), (250, 249, 246)); d = ImageDraw.Draw(im)
    X = lambda y, z: (W / 2 + y * SC, H * 0.12 - (z - 6) * SC)        # y across, z = shaft axis (horn face up)
    pm = C.part_in_servo(part, sname)
    for pg in polys(S, x):
        draw_poly(d, pg, X, (70, 70, 76), (30, 30, 30))
    for pg in polys(pm, x):
        draw_poly(d, pg, X, (240, 138, 36), (120, 60, 0))
    for yy in (-10.25, 10.25):                                         # screw axes
        for z in np.arange(-44, 8, 1.2):
            d.line([X(yy, z), X(yy, z + 0.6)], fill=(30, 90, 220), width=2)
    d.text((8, 6), title, font=font(18), fill=(0, 0, 0))
    return im


def sheet(out, label):
    rows = []
    for sname, part, nice in HOLDERS:
        ims = [panel(sname, part, x, f"{nice}: {t}") for x, t in CUTS]
        w = sum(i.width for i in ims) + 10 * (len(ims) - 1)
        row = Image.new("RGB", (w, ims[0].height), (210, 210, 210))
        xo = 0
        for i in ims:
            row.paste(i, (xo, 0)); xo += i.width + 10
        rows.append(row)
    W = rows[0].width; H = sum(r.height for r in rows) + 10 * (len(rows) - 1) + 60
    sh = Image.new("RGB", (W, H), (210, 210, 210))
    d = ImageDraw.Draw(sh)
    d.text((10, 14), label, font=font(26), fill=(0, 0, 0))
    yo = 60
    for r in rows:
        sh.paste(r, (0, yo)); yo += r.height + 10
    sh.save(out)
    print("wrote", out, sh.size)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else str(C.HERE / "print" / "leg_v3_sections.png")
    label = sys.argv[2] if len(sys.argv) > 2 else ("Leg v3 cut across each servo: orange = printed part, dark = real STS3215, "
                                                   "blue dashes = M2 screw lines (horn face up, back face down)")
    sheet(out, label)
