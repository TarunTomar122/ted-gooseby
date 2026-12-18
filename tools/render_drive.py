"""Film policies side by side while the same keys are pressed: forward, a tap, back, left, right. On one imperfect Ted.

    train/.venv/bin/python tools/render_drive.py OUT.mp4 "Title=POLICY.npz[:opts]" ... [ted=3] [ground=tiles] [fric=.35] [like=1] [bend=1]"""
import json, sys
from pathlib import Path
import imageio.v2 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robust_exam import spec
from robust_sim import model, ted, walk

A = dict(a.split("=", 1) for a in sys.argv[2:]); i = int(A.pop("ted", 3)); ground = A.pop("ground", None); fric = A.pop("fric", None); like = A.pop("like", None); bend = A.pop("bend", None)
PL = [("stand", (0, 0, 0), 1), ("FORWARD", (.08, 0, 0), 4), ("", (0, 0, 0), 1), ("tap", (.08, 0, 0), .4), ("", (0, 0, 0), 1.2), ("BACK", (-.06, 0, 0), 3), ("", (0, 0, 0), 1), ("LEFT", (0, 0, .5), 2.5), ("", (0, 0, 0), 1), ("RIGHT", (0, 0, -.5), 2.5), ("", (0, 0, 0), 1)]
C = np.concatenate([np.tile(c, (round(s / .02), 1)) for _, c, s in PL]).astype(float); L = sum([[n] * round(s / .02) for n, _, s in PL], [])
t = ted(np.random.default_rng(50000 + i), 1.0)
if like:
    k0 = json.loads((Path(__file__).parent.parent / "sim/real_like_teds.json").read_text())[i % 60]; t = {**{a: np.array(b) if isinstance(b, list) else b for a, b in k0.items() if a != "slow"}, "slow": {int(a): b for a, b in k0["slow"].items()}}
if bend:                                          # the Ted of calm_exam.py: his plastic gives
    from calm_exam import bendy; t = bendy(i)
t["kicks"] = []
if fric: t["fric"] = float(fric)
m = model(ground); d = mujoco.MjData(m); W, H = 560, 420; r = mujoco.Renderer(m, H, W); o = mujoco.MjvOption(); o.geomgroup[:] = [1, 1, 1, 0, 0, 0]
f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20); vids = []
for title, a in A.items():
    p, k = spec(a); k.pop("speed", 0); film = []; T = walk(p, C, **t, **k, film=film, ground=ground)[3]; fell = len(T) < len(C); out = []
    look = None
    for j in range(0, len(C), 2):
        q = min(j, len(film) - 1); d.qpos[:] = film[q]; mujoco.mj_forward(m, d); cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = .75, -14, 140; look = d.qpos[:2].copy() if look is None else look + .06 * (d.qpos[:2] - look); cam.lookat[:] = [*look, .09]
        r.update_scene(d, cam, o); im = Image.fromarray(r.render()); g = ImageDraw.Draw(im); g.rectangle([0, 0, W, 30], fill=(28, 28, 30)); g.text((10, 4), title + ("   FELL" if fell and j >= len(film) else ""), font=f, fill="white")
        if L[j]: g.rectangle([0, H - 30, 150, H], fill=(30, 100, 60)); g.text((10, H - 27), L[j], font=f, fill="white")
        out.append(np.array(im))
    vids.append(out); print(title, "fell" if fell else "stayed up")
c = 2 if len(vids) in (2, 4) else min(3, len(vids)); vids += [[np.full((H, W, 3), 245, np.uint8)] * len(vids[0])] * (-len(vids) % c)
fr = [np.vstack([np.hstack([v[k] for v in vids[a:a + c]]) for a in range(0, len(vids), c)]) for k in range(len(vids[0]))]
iio.mimwrite(sys.argv[1], fr, fps=25, quality=8, macro_block_size=2); n = len(fr)
iio.imwrite(sys.argv[1].replace(".mp4", "_sheet.png"), np.vstack([fr[int(n * x)][::2, ::2] for x in (.12, .28, .5, .7, .93)])); print("wrote", sys.argv[1], n)
