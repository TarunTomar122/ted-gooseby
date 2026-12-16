"""Film walking styles side by side in the twin, with Ted-like motors, from low down so the feet are easy to see.

    train/.venv/bin/python tools/render_styles.py out.mp4 "Title=policies/x/policy.npz" ... [cmd=.08,0] [secs=8]"""
import sys
import imageio.v2 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gait_check import XML, run
from r5_eval import CASES

A = dict(a.split("=", 1) for a in sys.argv[2:]); cmd = [float(x) for x in A.pop("cmd", ".08,0").split(",")]; secs = float(A.pop("secs", 8)); case = A.pop("case", "fixed")
m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m); W, H = 560, 420
r = mujoco.Renderer(m, H, W); o = mujoco.MjvOption(); o.geomgroup[:] = [1, 1, 1, 0, 0, 0]; f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
vids = []
for t, p in A.items():
    film = []; res = run(p, (cmd[0], 0, cmd[1]), secs=secs, seed=1, film=film, **CASES[case])
    sub = f"lifts {np.mean(res['lift']):.0f} mm, {1000 * res['vx']:.0f} mm/s" if res["fell"] is None else "fell"
    cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = .62, -7, 140; out = []
    for k in range(0, int((secs + 1) / .02), 2):
        d.qpos[:] = film[min(k, len(film) - 1)]; mujoco.mj_forward(m, d); cam.lookat[:] = [d.qpos[0], d.qpos[1], .11]
        r.update_scene(d, cam, o); im = Image.fromarray(r.render()); g = ImageDraw.Draw(im); g.rectangle([0, 0, W, 34], fill=(30, 30, 32)); g.text((10, 5), f"{t}: {sub}", font=f, fill="white"); out.append(np.array(im))
    vids.append(out)
c = 2 if len(vids) in (2, 4) else min(3, len(vids)); vids += [[np.full((H, W, 3), 245, np.uint8)] * len(vids[0])] * (-len(vids) % c)
fr = [np.vstack([np.hstack([v[k] for v in vids[i:i + c]]) for i in range(0, len(vids), c)]) for k in range(len(vids[0]))]
iio.mimwrite(sys.argv[1], fr, fps=25, quality=8, macro_block_size=2)
n = len(fr); t0 = n // 2; iio.imwrite(sys.argv[1].replace(".mp4", "_sheet.png"), np.vstack([np.hstack([fr[t0 + 2 * (i * 3 + j)] for j in range(3)]) for i in range(2)])[::2, ::2])
print("wrote", sys.argv[1], n, "frames")
