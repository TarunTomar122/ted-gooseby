"""Film any V2 policy in the CPU twin, front view + side view: python film.py policy.npz out.mp4 "f 4,b 4,l 4,r 4,s 2" [seed] [T]   (f/b/l/r/s = forward, back, left, right, stand; seconds)"""
import sys, exam as X, numpy as np, mujoco as mj, imageio.v2 as io
from PIL import Image, ImageDraw, ImageFont
F = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 18); W = H = 480
C = dict(f=((.07, 0, 0), "forward"), b=((-.045, 0, 0), "back"), l=((0, 0, .6), "left"), r=((0, 0, -.6), "right"), s=((0, 0, 0), "stand"), m=((.001, 0, 0), "on the spot"))
def film(path, out, plan, seed=1, T=None, sheet=None):
    P = X.load_policy(path)
    if T: P.T = P.period = T
    tw = X.make(P, seed); P.reset(P.default); fr = []; tw2 = tw.m; tw2.vis.global_.offwidth = W; tw2.vis.global_.offheight = H; R = mj.Renderer(tw2, H, W); k = 0; st = []
    opt = mj.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[0] = opt.geomgroup[2] = 1; look = np.r_[tw.xy(), .12]; yaw = tw.yaw()
    for s in plan.split(","):
        c, t = s.split(); cmd, name = C[c]
        for _ in range(int(float(t) * 50)):
            o = tw.observe(); tw.step(P.step(o["gyro"], o["grav"], cmd, o["q"], o["qd"])); look[:2] += .06 * (tw.xy() - look[:2]); k += 1
            if k % 2: continue
            y = np.degrees(yaw); ims = []
            for az, nm in ((y + 180, "front"), (y + 90, "side")):
                cam = mj.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, -10, .75; cam.lookat[:] = look; R.update_scene(tw.d, cam, opt); im = Image.fromarray(R.render()); ImageDraw.Draw(im).text((10, 8), f"{name}  ({nm})", fill="#111", font=F); ims.append(np.array(im))
            fr.append(np.concatenate(ims, 1))
            if not tw.upright(): break
    io.mimsave(out, fr, fps=25, macro_block_size=4, quality=8); return fr
if __name__ == "__main__":
    a = sys.argv; fr = film(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 1, float(a[5]) if len(a) > 5 else None); n = len(fr); idx = np.linspace(0, n - 1, 12).astype(int)
    Image.fromarray(np.concatenate([np.concatenate([fr[i][::2, ::2] for i in idx[j:j + 4]], 1) for j in (0, 4, 8)], 0)).save(a[2].replace(".mp4", ".jpg")); print(n, "frames")
