"""Render the cover images of Ted standing (home pose) from the MuJoCo twin.

    ../.venv/bin/python render_hero.py      -> ../docs/images/ted_hero.png, ted_turnaround.png
"""
import mujoco
import numpy as np
from pathlib import Path
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parent / "docs" / "images"
m = mujoco.MjModel.from_xml_path(str(HERE / "biped.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
d.ctrl[:] = d.qpos[7:7 + m.nu]
while d.time < 1.0:                          # let it settle on its feet, held by the servos
    mujoco.mj_step(m, d)


def shot(az, el, w, h, dist=0.62):
    r = mujoco.Renderer(m, h, w)
    c = mujoco.MjvCamera()
    c.lookat[:] = [d.qpos[0], d.qpos[1], 0.13]
    c.distance, c.azimuth, c.elevation = dist, az, el
    r.update_scene(d, c)
    return r.render()


OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(shot(150, -12, 1200, 900, 0.55)).save(OUT / "ted_hero.png")
tiles = [shot(az, -8, 500, 600) for az in (180, 135, 90, 0)]
Image.fromarray(np.hstack(tiles)).save(OUT / "ted_turnaround.png")
print("saved", OUT)
