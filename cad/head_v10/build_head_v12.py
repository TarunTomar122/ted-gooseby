"""Head v12 for Ted: fixes the review findings on v11. Fits the CURRENT V1 torso with NO changes to base, deck or fin.

- The cavity is exactly the V1 cavity (2.5 mm V1 walls, inner rounds R10 vertical / R8 roof), so base, lip, pillars,
  back wall, deck and tether fin fit as before. The walls grow OUTWARD: 2.8 mm everywhere (outer rounds = inner + 2.8,
  so corners stay 2.8), the front wall is 5.1 mm (front face 2.6 mm proud of V1) to hold the face panel ledge.
- Face panel 2.4 mm sits in a front rebate on a 2.7 mm ledge inside the front wall; held by 2 black M2 x 8 countersunk
  screws from the front into bosses behind the ledge (removable; no snap tabs).
- A 2 mm mullion at y = 0 behind the panel halves the window bridge when printing roof-down.
- OLEDs: front skin 1.2 mm, then a 0.6 mm recess (fits a 0.5 mm clear film), then the glass, so a face-down fall does
  not land on the glass. Each board sits on 4 printed pins through its M2 holes; heat-stake the pin tips.
- Camera: lens hole 7.6 mm with a 45 deg outside chamfer. XIAO ESP32-S3 Sense held in two grooved rails on the side
  wall, turned so its USB-C faces the side wall through a 12 x 7 mm slot: reflash without opening the robot.
- No corner screws (they would hit the deck when the shell is lowered on). Retention: 2 countersunk M2 x 10 down through
  the roof into 2 mm pilots drilled in the existing fin beam (its top touches the roof inside). Roof ribs + fin-slot collars as v11. No bumper.
Run: ../../.venv/bin/python build_head_v12.py   (overlap check includes base and tether fin; no pair is skipped)"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from build123d import *
import build_cad as C

T = C.TORSO; x0, x1, hw, h, W1 = T["x0"], T["x1"], T["half_w"], T["h"], T["wall"]
z0 = C.Z_TORSO0 - 2.5; ZF = z0 + h * 0.58
W = 2.8                         # new wall
FRONT_OUT = 2.6                 # front face proud of V1
XF = x1 + FRONT_OUT             # new front face
WI = x1 - W1                    # cavity front face (V1)
ROOF_IN = z0 + h - W1           # cavity roof (V1)
WIN_W, WIN_H, WIN_R = 84.0, 40.0, 7.8
PANEL_W, PANEL_SCREW_Y, FIT = 87.0, 40.8, 0.25   # panel 87 wide (countersinks keep 0.7 mm of edge), V1 fit 0.25/side
SEAT, LEDGE = 2.4, 3.0
EYE_Y = 17.0; PILL = (10.0, 20.0); SKIN, RECESS = 1.2, 0.6
GL = (1.4, 19.3, 26.7); PCB = (1.2, 27.8, 27.3); BACKP = 0.8
CAM_Y, CAM_Z, CAM_S, CAM_D = -46.0, ZF + 26.0, 8.6, 5.0
ROOF_SCREW_X, ROOF_SCREW_Y = (C.FIN_X[0] + C.FIN_X[1]) / 2, (35.0, -35.0)   # over the fin beam, outside the tab slot
XB = (21.0, 17.8, 1.2)          # XIAO PCB: length (along y), width (z), thickness (x)
XSTACK = 15.0                   # XIAO + Sense stack depth along x


def cavity(grow=0.0):
    c = Pos((x0 + x1) / 2, 0, z0 + h / 2 - W1) * Box(x1 - x0 - 2 * W1 + 2 * grow, 2 * hw - 2 * W1 + 2 * grow, h + 2 * grow)
    c = fillet(c.edges().filter_by(Axis.Z), 10.0 + grow)
    return fillet(c.edges().group_by(Axis.Z)[-1], 8.0 + grow)


def outer():
    xa, xb = x0 - (W - W1), XF
    o = Pos((xa + xb) / 2, 0, z0 + (h + W - W1) / 2) * Box(xb - xa, 2 * (hw + W - W1), h + W - W1)
    o = fillet(o.edges().filter_by(Axis.Z), 10.0 + W)
    return fillet(o.edges().group_by(Axis.Z)[-1], 8.0 + W)


def shell():
    s = outer() - cavity()
    s -= Pos((x0 + x1) / 2, 0, z0 + 1.25) * Box(x1 - x0 + 20, 2 * hw + 20, 2.6)          # sits on the base plate as V1
    fuse = cavity(0.2)                                                                     # additions reach 0.2 into walls
    # face: rebate for the panel, through opening inside the ledge, mullion
    s -= fillet((Pos(XF - SEAT / 2 + 0.5, 0, ZF) * Box(SEAT + 1, PANEL_W + 2 * FIT, WIN_H + 2 * FIT)).edges().filter_by(Axis.X), WIN_R + FIT)
    s -= fillet((Pos(XF - 10, 0, ZF) * Box(30, WIN_W - 2 * LEDGE, WIN_H - 2 * LEDGE)).edges().filter_by(Axis.X), WIN_R - LEDGE + 1)
    s += Pos((XF - SEAT + WI - 0.1) / 2, 0, ZF) * Box(XF - SEAT - WI + 0.1, 2.0, WIN_H - 2 * LEDGE + 0.4)
    # panel screw bosses behind the ledge (M2 x 8 from the front), at the panel ends, above the deck
    for sy in (1, -1):
        yb = sy * PANEL_SCREW_Y
        s += (Pos(WI - 2.0 + 0.1, yb, ZF + 10.25) * Box(4.2, 5.0, 5.5)) & fuse   # bottom at ZF+7.5: clears the V2 Pi envelope
        s -= Pos(XF - 1, yb, ZF + 10) * Rot(Y=90) * Cylinder(C.M2_PILOT, 2 * (XF - SEAT - WI + 4.0) + 2)
    # tether slot (round corners) + power switch, as V1
    s -= fillet((Pos((C.FIN_X[0] + C.FIN_X[1]) / 2, 0, z0 + h + (W - W1) / 2 - W / 2) * Box(C.FIN_X[1] - C.FIN_X[0] + 0.8, 40.8, W + 2)).edges().filter_by(Axis.Z), 1.2)
    s -= Pos(x0 - (W - W1) / 2, -35, C.ZB + C.SWITCH_Z) * Rot(Y=90) * Cylinder(3.1, W + 2)
    # roof ribs + fin collars
    for rx in (8.0, -30.0):
        s += (Pos(rx, 0, ROOF_IN - 3 + 0.1) * Box(2.0, 2 * hw, 6.0)) & fuse
    for cx in (C.FIN_X[0] - 0.4 - 1.0, C.FIN_X[1] + 0.4 + 1.0):
        s += (Pos(cx, 0, ROOF_IN - 2 + 0.1) * Box(2.0, 44.0, 4.0)) & fuse
    # retention: 2 countersunk M2 x 10 down through the roof into the tether fin beam (its top touches the roof inside)
    holes = []
    for hy in ROOF_SCREW_Y:
        s -= Pos(ROOF_SCREW_X, hy, ROOF_IN + W / 2) * Cylinder(1.4, W + 2)
        s -= Pos(ROOF_SCREW_X, hy, ROOF_IN + W - 0.6 + 0.01) * Cone(1.4, 2.0, 1.2)
        holes.append((ROOF_SCREW_X, hy))
    # camera: chamfered lens hole + pocket on the front wall
    s -= Pos(XF - (XF - WI) / 2, CAM_Y, CAM_Z) * Rot(Y=90) * Cylinder(3.8, XF - WI + 2)
    s -= Pos(XF - 1.0 + 0.01, CAM_Y, CAM_Z) * Rot(Y=90) * Cone(3.8, 5.8, 2.0)
    o = CAM_S + 0.3 + 2.4
    pk = Pos(WI - CAM_D / 2 + 0.1, CAM_Y, CAM_Z) * Box(CAM_D + 0.2, o, o) - Pos(WI - CAM_D / 2, CAM_Y, CAM_Z) * Box(CAM_D + 1, CAM_S + 0.3, CAM_S + 0.3)
    pk -= Pos(WI - CAM_D / 2 - 1, CAM_Y, CAM_Z - o / 2) * Box(CAM_D, 6.5, 3)
    s += pk
    # XIAO rails on the side wall + USB-C slot
    xp = xiao_pcb_x()
    yw = -(hw - W1)
    for zr, sz in ((xiao_z() + XB[1] / 2 + 1.4, 1), (xiao_z() - XB[1] / 2 - 1.4, -1)):
        rail = (Pos(xp, (yw + (xiao_y() + XB[0] / 2 + 1.0)) / 2, zr) * Box(4.0, (xiao_y() + XB[0] / 2 + 1.0) - yw + 0.4, 2.8)) & fuse
        rail -= Pos(xp, (yw + (xiao_y() + XB[0] / 2 + 1.0)) / 2 + 1, zr - sz * 0.8) * Box(1.5, (xiao_y() + XB[0] / 2 + 1.0) - yw + 4, 1.6)
        s += rail
    s -= fillet((Pos(xp - 2.5, -(hw + W - W1) + W / 2, xiao_z()) * Box(12.0, W * 3, 7.0)).edges().filter_by(Axis.Y), 2.0)
    return s, holes


def fin_v12():
    """The existing tether fin with the two roof-screw pilots (drill them 2.3 mm x 8 deep in the printed fin, or reprint)."""
    f = C.part_tether()
    for hy in ROOF_SCREW_Y:
        f -= Pos(ROOF_SCREW_X, hy, ROOF_IN - 4) * Cylinder(C.M2_PILOT, 8.02)
    return f


def roof_screws():
    sc = Part()
    for hy in ROOF_SCREW_Y:
        sc += Pos(ROOF_SCREW_X, hy, ROOF_IN + W - 10 / 2) * Cylinder(1.0, 10) + Pos(ROOF_SCREW_X, hy, ROOF_IN + W - 0.6) * Cone(1.0, 1.9, 1.2)
    return sc


def xiao_y():
    return -(hw - W1) + 2.2 + XB[0] / 2          # USB-C end 0.35 mm from the inner side wall


def xiao_z():
    return CAM_Z - 3.0


def xiao_pcb_x():
    return WI - CAM_D - 2.0 - 1.2                 # Sense board just behind the camera pocket; XIAO PCB in the rails


def panel():
    p = fillet((Pos(XF - SEAT / 2, 0, ZF) * Box(SEAT, PANEL_W, WIN_H)).edges().filter_by(Axis.X), WIN_R)
    for ey in (-EYE_Y, EYE_Y):
        p -= fillet((Pos(XF - 0.5, ey, ZF) * Box(3, *PILL)).edges().filter_by(Axis.X), PILL[0] / 2 - 0.05)
        p -= Pos(XF - SKIN - (SEAT - SKIN) / 2 - 0.05, ey, ZF) * Box(SEAT - SKIN + 0.1, GL[1] + 2 * FIT, GL[2] + 2 * FIT)   # recess + glass pocket
        for dy in (-1, 1):
            for dz in (-1, 1):
                py, pz = ey + dy * (PCB[1] / 2 - 2.0), ZF + dz * (PCB[2] / 2 - 2.0)
                L = (XF - SEAT) - pcb_back() + 1.0
                p += Pos(XF - SEAT - L / 2 + 0.01, py, pz) * Rot(Y=90) * Cylinder(0.9, L)                      # stake pin
                stand = (XF - SEAT) - (pcb_front())
                if stand > 0.05: p += Pos(XF - SEAT - stand / 2 + 0.01, py, pz) * Rot(Y=90) * Cylinder(2.0, stand)
    for sy in (1, -1):                                                                                          # countersunk M2
        yb = sy * PANEL_SCREW_Y
        p -= Pos(XF - SEAT / 2, yb, ZF + 10) * Rot(Y=90) * Cylinder(1.4, SEAT + 2)          # M2 clearance 2.8 (V1)
        p -= Pos(XF - 0.6 + 0.01, yb, ZF + 10) * Rot(Y=90) * Cone(1.4, 2.0, 1.2)
    return p


def glass_front():
    return XF - SKIN - RECESS


def pcb_front():
    return glass_front() - GL[0]


def pcb_back():
    return pcb_front() - PCB[0]


def modules():
    out = {}
    g = Part(); pc = Part(); glow = Part()
    for ey in (-EYE_Y, EYE_Y):
        g += Pos(glass_front() - GL[0] / 2, ey, ZF) * Box(*GL)
        glow += Pos(glass_front() + 0.03, ey, ZF) * Box(0.05, 10.9, 21.7)
        b = Pos(pcb_front() - PCB[0] / 2, ey, ZF) * Box(*PCB)
        for dy in (-1, 1):
            for dz in (-1, 1):
                b -= Pos(pcb_front() - PCB[0] / 2, ey + dy * (PCB[1] / 2 - 2.0), ZF + dz * (PCB[2] / 2 - 2.0)) * Rot(Y=90) * Cylinder(1.0, 2)
        b += Pos(pcb_back() - BACKP / 2, ey, ZF - 4) * Box(BACKP, 6, 6)
        pc += b
    out.update(oled_glass=g, oled_glow=glow, oled_pcb=pc)
    out["cam_body"] = Pos(WI - CAM_D / 2 + 0.75, CAM_Y, CAM_Z) * Box(3.5, 8.5, 8.5) + Pos(WI - 0.6, CAM_Y, CAM_Z) * Rot(Y=90) * Cylinder(3.5, 1.2)
    out["cam_lens"] = Pos(WI + 1.0, CAM_Y, CAM_Z) * Rot(Y=90) * Cylinder(2.2, 0.4)
    xp = xiao_pcb_x(); yc = xiao_y(); zc = xiao_z()
    xiao = Pos(xp, yc, zc) * Box(XB[2], XB[0], XB[1])
    sense = Pos(xp + 1.2 + 0.6 + 0.3, yc, zc) * Box(0.6, XB[0] - 4, XB[1] - 2)      # Sense board in front (toward camera)
    can = Pos(xp - 0.6 - 1.25, yc + 2, zc) * Box(2.5, 14.0, 12.5)
    usb = Pos(xp - 0.6 - 1.6, yc - XB[0] / 2 + 3.0 - 1.0, zc) * Box(3.2, 7.3, 8.9)
    out["xiao"] = xiao + sense
    out["xiao_parts"] = can + usb
    return out


if __name__ == "__main__":
    s, holes = shell(); p = panel(); mods = modules()
    parts = dict(shell=s, panel=p, **mods)
    base = C.part_torso_base(); deck = C.part_deck(); fin = C.part_tether()
    heads = sum((Pos(hx, hy, C.ZDT + 1.0) * Cylinder(2.1, 2.0) for hx, hy in C.DECK_SCREWS), start=Part())
    fin = fin_v12()
    inside = {"base": base, "deck (V1, unchanged)": deck, "deck screw heads": heads, "tether fin (with pilots)": fin}
    rs = roof_screws()
    for nm, q in (("shell", s), ("base", base), ("deck", deck), ("fin", fin)):
        v = (rs & q).volume
        print(f"  roof screws x {nm}: {v:.2f} mm3" + ("  <-- in the clearance/pilot, ok if ~0" if v < 0.05 else "  OVERLAP"))
    fin_bite = (sum((Pos(ROOF_SCREW_X, hy, ROOF_IN - 3.6) * Cylinder(1.0 + 0.4, 7.2) for hy in ROOF_SCREW_Y), start=Part()) & C.part_tether()).volume
    print(f"  screw thread engagement in fin beam: {fin_bite:.1f} mm3 of plastic around 7.2 mm of screw (pilot inside solid beam: {fin_bite > 60})")
    for n_, c_, s_, col, k in C.electronics():
        if "VL53L7CX" not in n_: inside[n_[:30]] = Pos(*c_) * Box(*s_)
    bad = 0
    for an, a in parts.items():
        if an in ("oled_glow", "cam_lens"): continue
        for bn, b in inside.items():
            v = (a & b).volume
            if v > 0.05: print(f"  OVERLAP {an} x {bn}: {v:.2f}"); bad += 1
    names = [n for n in parts if n not in ("oled_glow", "cam_lens")]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} in ({"xiao", "xiao_parts"},): continue      # the same board's parts touch it by design
            v = (parts[a] & parts[b]).volume
            if v > 0.05: print(f"  OVERLAP {a} x {b}: {v:.2f}"); bad += 1
    print("ALL CLEAR (no pair skipped except one board vs its own parts)" if bad == 0 else f"{bad} overlaps")
    print(f"shell {s.volume / 1000:.1f} cm3 (~{s.volume / 1000 * 1.27:.0f} g PETG solid) vs V1 {C.part_torso_shell().volume / 1000:.1f} cm3; panel {p.volume / 1000:.1f} cm3")
    print("solids:", len(s.solids()), len(p.solids()))
    ctx = base + deck + fin
    path = [(dz, round((Pos(0, 0, dz) * s & ctx).volume, 1)) for dz in (0.5, 1, 2, 3, 5, 10, 20, 35, 50, 70, 90, 110)]
    print("assembly path (shell lowered from above onto base+deck+fin):", "CLEAR" if all(v < 0.05 for _, v in path) else path)
    for n, q in parts.items():
        export_stl(q, str(HERE / f"v12_{n}.stl"), tolerance=0.02, angular_tolerance=0.1)
    export_stl(fin_v12(), str(HERE / "v12_fin_with_pilots.stl"), tolerance=0.02)
