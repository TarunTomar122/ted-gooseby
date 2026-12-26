"""One stride, frame by frame: python strip.py policy.npz out.jpg cmd [seed] [T]"""
import sys, film as F, exam as X, numpy as np, mujoco as mj
from PIL import Image
P = X.load_policy(sys.argv[1]); T = float(sys.argv[5]) if len(sys.argv) > 5 else .5; P.T = T; tw = X.make(P, int(sys.argv[4]) if len(sys.argv) > 4 else 1); P.reset(P.default); cmd = F.C[sys.argv[3]][0]; m = tw.m; m.vis.global_.offwidth = m.vis.global_.offheight = 400; R = mj.Renderer(m, 400, 400); o_ = mj.MjvOption(); o_.geomgroup[:] = 0; o_.geomgroup[0] = o_.geomgroup[2] = 1; out = []
for k in range(200 + int(T * 50)):
    o = tw.observe(); tw.step(P.step(o["gyro"], o["grav"], cmd, o["q"], o["qd"]))
    if k >= 200 and (k - 200) % 3 == 0:
        c = []
        for az in (180, 90): cam = mj.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = np.degrees(tw.yaw()) + az, -6, .52; cam.lookat[:] = np.r_[tw.xy(), .11]; R.update_scene(tw.d, cam, o_); c.append(R.render())
        out.append(np.concatenate(c, 0))
Image.fromarray(np.concatenate(out[:8], 1)).resize((1600, 400)).save(sys.argv[2])
