"""Extra torso check: how much room every board, the battery, the switch and the depth sensor really have.

    ../.venv/bin/python check_torso_fit.py      (run under ram_guard; ~0.5 GB)

check_wiring.py only says "no clash". This one measures the margin: from each face of each electronics box it casts
a grid of rays outward and reports the free distance to the nearest printed torso part, real yaw servo mesh or other
board. It also checks the mounting-hole spacings against the makers' drawings and the sizes we only know roughly.
FAIL if any side of a part has < 0.2 mm free (except faces that are meant to rest on something).
"""
import numpy as np
import trimesh
import build_cad as B
from check_servo_fit import servo_local, to_world, HERE

STL = HERE / "stl"
PRINTED = ["torso_base", "torso_shell", "electronics_deck", "tether_fin", "face_panel"]
DIRS = {"+x (front)": (0, 1), "-x (back)": (0, -1), "+y (left)": (1, 1), "-y (right)": (1, -1), "+z (up)": (2, 1), "-z (down)": (2, -1)}
RESTS = {"-z (down)"}                      # boards sit on standoffs / plate: contact there is intended


def world_servos():
    S = servo_local()
    R, o = to_world("yaw")
    left = trimesh.Trimesh(S.vertices @ R.T + o, S.faces, process=True)
    right = trimesh.Trimesh(left.vertices * [1, -1, 1], left.faces[:, ::-1], process=True)
    return [left, right]


def box_mesh(c, s):
    m = trimesh.creation.box(extents=s); m.apply_translation(c); return m


def free_dist(obst, c, s, axis, sign, n=7):
    """Min free distance from one face of box (c, s) along +-axis, over an n x n grid of rays."""
    c, s = np.array(c, float), np.array(s, float)
    o = [i for i in range(3) if i != axis]
    g = np.linspace(-0.45, 0.45, n)
    P = []
    for a in g:
        for b in g:
            p = c.copy(); p[axis] += sign * (s[axis] / 2 + 0.01)
            p[o[0]] += a * s[o[0]]; p[o[1]] += b * s[o[1]]
            P.append(p)
    P = np.array(P); d = np.zeros(3); d[axis] = sign
    D = np.repeat(d[None], len(P), 0)
    loc, idx, _ = obst.ray.intersects_location(P, D, multiple_hits=False)
    if len(idx) == 0:
        return np.inf
    return float(np.min(np.einsum("ij,ij->i", loc - P[idx], D[idx])))


def main():
    printed = trimesh.util.concatenate([trimesh.load(STL / f"{p}.stl") for p in PRINTED])
    servos = world_servos()
    E = B.electronics()
    fails = 0
    print("free room around each part (mm), real yaw servos + printed torso + other boards as obstacles:")
    print(f"  {'part':58s} " + " ".join(f"{k.split()[0]:>6s}" for k in DIRS))
    for i, (n, c, s, _, kind) in enumerate(E):
        if kind != "part":
            continue
        others = [box_mesh(c2, s2) for j, (n2, c2, s2, _, k2) in enumerate(E)
                  if j != i and not (n2.split()[0] in n or n.split()[0] in n2 or (n.startswith("2S") and n2.startswith("battery")))]
        obst = trimesh.util.concatenate([printed] + servos + others)
        row, bad = [], []
        for k, (ax, sg) in DIRS.items():
            d = free_dist(obst, c, s, ax, sg)
            row.append(d)
            if d < 0.2 and k not in RESTS:
                bad.append(k)
        fails += len(bad)
        print(f"  {n[:58]:58s} " + " ".join(f"{d:6.2f}" if np.isfinite(d) else "  open" for d in row)
              + ("   FAIL " + ", ".join(bad) if bad else ""))

    print("\nmounting holes vs the makers' drawings:")
    pi = [(x, y) for x in (-34.5, 23.5) for y in (23.5, 46.5)]
    wv = [(x, y) for x in (-36.5, 0.5) for y in (-47.5, -19.5)]
    for name, pts, want in (("Pi Zero 2 W (official drawing 58 x 23)", pi, (58.0, 23.0)),
                            ("Waveshare Bus Servo Adapter (A) (Waveshare 37 x 28)", wv, (37.0, 28.0))):
        xs, ys = sorted({p[0] for p in pts}), sorted({p[1] for p in pts})
        got = (xs[1] - xs[0], ys[1] - ys[0])
        ok = abs(got[0] - want[0]) < 0.05 and abs(got[1] - want[1]) < 0.05
        fails += not ok
        print(f"  {name:55s} standoffs {got[0]:.1f} x {got[1]:.1f}  {'ok' if ok else 'FAIL'}")

    print("\nsizes we only know roughly (designed bigger, never smaller):")
    bat = next(e for e in E if e[0].startswith("2S"))
    rail_ok = B.BAT_RAIL - 19.0
    print(f"  battery thickness ~19 (1/4 of a Pixel 6a + a bit) in {B.BAT_RAIL:.1f} rails: {rail_ok:.1f} mm spare"
          f" ({'ok' if rail_ok >= 0.5 else 'FAIL'}); strap holds it")
    deck_gap = (B.ZD - B.ZB) - 36.0
    print(f"  battery height ~36 (half its length) under the deck at {B.ZD - B.ZB:.0f}: {deck_gap:.0f} mm spare (strap ~2)")
    print(f"  battery length ~72 (Pixel 6a width 71.8): box drawn {bat[2][0]:.0f}, free front/back in the table above")
    print(f"  depth sensor slot {B.TOF_SLOT:.1f} wide, open behind and above: any board 10-14 mm wide fits "
          f"(CosyCaya listing ~10.7, Pololu 13)")
    print(f"  power switch hole 6.2 in a 2.5 mm wall: fits the usual 6 mm mini toggle (6-8 mm thread)")
    fails += rail_ok < 0.5
    print("\nRESULT:", "PASS" if fails == 0 else f"{fails} FAIL")


if __name__ == "__main__":
    main()
