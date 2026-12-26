"""Get-up exam in the CPU simulator with the real printed outlines (every part's convex shape touches the floor), 2 ms steps, random bodies.
python getup_exam.py policy.npz [n]  -> how often he is up within 7 s and still up at the end, per lying side; worst torque.  film: python getup_exam.py policy.npz film out.mp4 seed,seed"""
import os, sys, json; os.environ.setdefault("OMP_NUM_THREADS", "1")
R = str(__import__("pathlib").Path(__file__).resolve().parents[2]); sys.path[:0] = [R + "/tools/getup"]
import numpy as np, mujoco as mj, multiprocessing as mp, getup_v2 as G
SIM = R + "/cad/ted_v2/microduck_v2_closed/sim/biped.xml"; _M = {}
def model():
    if "m" not in _M:
        s = mj.MjSpec.from_file(SIM); s.option.iterations = 10; s.option.ls_iterations = 20
        for g in s.geoms:
            if g.name in ("floor",): continue
            if g.name.endswith("_foot_col"): g.contype, g.conaffinity, g.condim = 1, 0, 4
            elif g.name.endswith("_col"): g.contype = g.conaffinity = 0
            else: g.contype, g.conaffinity, g.friction = 1, 0, [.4, .005, .0001]
        _M["m"] = s.compile(); m = _M["m"]
        for i in range(m.ngeom):          # left and right leg really bump into each other
            n = m.body(m.geom_bodyid[i]).name
            if m.geom_contype[i] and not m.geom(i).name.endswith("_col") and n[:2] in ("l_", "r_") and "yaw" not in n: m.geom_contype[i], m.geom_conaffinity[i] = (3, 4) if n[0] == "l" else (5, 2)
    return _M["m"]
LOST = None
DE = np.array([0, 0, -.45, .9, -.45] * 2)
def run(a, film=None):
    path, seed = a; g = np.random.default_rng(seed); import copy; m0 = model(); m = copy.copy(m0); d = mj.MjData(m); P = G.GetUp(path); lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    kp = 27.2 * g.uniform(1., 1.5); f = 2.28 * g.uniform(.8, 1.08); m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp; m.actuator_forcerange[:] = [-f, f]
    m.opt.gravity[2] = -9.81 * float(os.environ.get("GRAV", 1)); m.dof_damping[6:] = m0.dof_damping[6:] * g.uniform(.8, 1.15); m.dof_frictionloss[6:] = m0.dof_frictionloss[6:] * 1.4 * g.uniform(.8, 1.2); m.dof_armature[6:] = m0.dof_armature[6:] * .29
    m.body_ipos[1] = m0.body_ipos[1] + g.uniform([-.009, -.004, -.035], [.009, .004, .002]); m.body_mass[:] = m0.body_mass * g.uniform(.97, 1.08); mu = g.uniform(.3, .7); m.geom_friction[:, 0] = mu * g.uniform(.6, 1.); m.geom_friction[m.geom("floor").id, 0] = .01
    for n in ("l_foot_col", "r_foot_col"): m.geom_friction[m.geom(n).id] = [mu, .003, .0001]
    TG = json.loads(os.environ.get('TOUGH', '{}')); m.actuator_forcerange[:] *= TG.get('force', 1); m.actuator_gainprm[:, 0] *= TG.get('kp', 1); m.actuator_biasprm[:, 1] *= TG.get('kp', 1); m.geom_friction[:, 0] *= TG.get('grip', 1); m.geom_friction[m.geom('floor').id, 0] = .01; m.body_ipos[1] += np.array(TG.get('com', [0, 0, 0])); m.opt.gravity[2] *= TG.get('grav', 1)
    m.geom_solref[:, 0] = g.uniform(.01, .04); acc, vmax, lag = g.uniform(38, 47), g.uniform(4.1, 4.9), int(g.integers(2, 15)) + TG.get('lag', 0); zero = np.radians(g.uniform(-2, 2, 10)); th = np.radians(g.uniform([-1.5, -3], [1.5, 1])); S = np.array([[1, 0, th[1]], [0, 1, -th[0]], [-th[1], th[0], 1]])
    want = ("front", "back", "left", "right")[seed % 4]; qi = np.clip(DE + g.uniform(0, .8) * (g.uniform(lo, hi) - DE), lo + .03, hi - .03)
    ax = dict(front=(0, 1, 0), back=(0, -1, 0), left=(-1, 0, 0), right=(1, 0, 0))[want]; w = np.zeros(4); mj.mju_axisAngle2Quat(w, np.array(ax, float), np.pi / 2 + g.normal(0, .15)); d.qpos[:] = 0; d.qpos[3:7] = w; d.qpos[7:] = qi; d.qpos[2] = .13; d.ctrl[:] = qi
    for _ in range(1000): mj.mj_step(m, d)
    sp, sv = qi.copy(), np.zeros(10); imu = m.site("imu").id; adr = m.sensor_adr[m.sensor("gyro").id]; q3 = [qi.copy()] * 3; up_t = None; T = []; low = 1; nup = 0; start = d.xmat[1].reshape(3, 3)[2].copy(); tr = []
    for k in range(int(P.max_time * 50)):
        R_ = d.site_xmat[imu].reshape(3, 3); up = S @ R_[2] + g.normal(0, .004, 3); gy = S @ d.sensordata[adr:adr + 3] + g.normal(0, .03, 3); q = d.qpos[7:] + zero + g.normal(0, .001, 10); qd = d.qvel[6:] + g.normal(0, .1, 10)
        if k == 0: P.start(want, q)
        t = P.step(up, gy, q, qd); q3 = [t - zero] + q3[:2]; tr.append(t)
        for l in range(10):
            b = min(max(-(-(lag - l) // 10), 0), 2); e = q3[b] - sp; v = np.sign(e) * np.minimum(np.minimum(np.sqrt(2 * acc * abs(e)), vmax), abs(e) / .002); sv = np.clip(v, sv - acc * .002, sv + acc * .002); sp = sp + sv * .002; d.ctrl[:] = sp; mj.mj_step(m, d)
        if getattr(P, 'ways', False) and LOST is not None and P.t > 0 and seed not in LOST and ((d.xmat[1].reshape(3, 3)[2] - P.ru[P.s, min(P.t, P.T - 1)]) ** 2).sum() > .6: LOST[seed] = (P.s, P.t)
        T.append(np.abs(d.actuator_force) / f); ok = d.xmat[1].reshape(3, 3)[2, 2] > .966 and d.qpos[2] > .15; nup = nup + 1 if ok and getattr(P, 'may_finish', True) else 0
        if nup >= 50 and up_t is None: up_t = k * .02
        if film is not None: film.append(d.qpos.copy())
        if not np.isfinite(d.qpos).all(): break
        if nup >= 110: break          # up and still there 2 s later
    T = np.array(T); hot = max(np.convolve((T[:, j] > .8).astype(float), np.ones(75), "valid").max() for j in range(10)) / 75; tr = np.array(tr); feet = [d.site(n).xpos for n in ("l_foot_site", "r_foot_site")]
    return want, up_t, bool(nup > 100), float(hot), float(np.abs(np.diff(tr[-60:], 2, axis=0)).mean() * 1000) if len(tr) > 260 else 9., float(np.linalg.norm(feet[0][:2] - feet[1][:2]))
if __name__ == "__main__":
    p = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "film":
        import imageio.v2 as io; from PIL import Image; fr = []
        for s in sys.argv[4].split(","):
            f = []; print(s, run((p, int(s)), f)); m = model(); m.vis.global_.offwidth = m.vis.global_.offheight = 480; d = mj.MjData(m); R_ = mj.Renderer(m, 480, 480); o = mj.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[0] = o.geomgroup[2] = 1; look = np.r_[f[0][:2], .09]
            for q in f[::2]:
                d.qpos[:] = q; mj.mj_forward(m, d); look[:2] += .1 * (q[:2] - look[:2]); im = []
                for az in (180, 125): c = mj.MjvCamera(); c.azimuth, c.elevation, c.distance = az, -15, .8; c.lookat[:] = look; R_.update_scene(d, c, o); im.append(R_.render())
                fr.append(np.concatenate(im, 1))
        io.mimsave(sys.argv[3], fr, fps=25, macro_block_size=4, quality=8); idx = np.linspace(0, len(fr) - 1, 16).astype(int); Image.fromarray(np.concatenate([np.concatenate([fr[i][::2, ::2] for i in idx[j:j + 4]], 1) for j in (0, 4, 8, 12)], 0)).save(sys.argv[3].replace(".mp4", ".jpg")); sys.exit()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    with mp.get_context("spawn").Pool(10) as pool: r = pool.map(run, [(p, s) for s in range(n)], chunksize=2)
    for w in ("front", "back", "left", "right"):
        x = [y for y in r if y[0] == w]; t = [y[1] for y in x if y[1] is not None]; print(f"{w:6s} up {len(t)}/{len(x)}, still up at the end {sum(y[2] for y in x)}/{len(x)}, median {np.median(t) if t else float('nan'):.1f} s, slowest {max(t) if t else float('nan'):.1f} s, worst motor strain share {np.median([y[3] for y in x]):.2f}, stand jitter {np.median([y[4] for y in x]):.1f}, feet apart {1000*np.median([y[5] for y in x]):.0f} mm")
