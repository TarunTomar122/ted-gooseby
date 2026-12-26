"""Search an open-loop get-up (key poses + times) for V2 in the CPU simulator with the real part outlines. python gsearch.py front|back|left|right [seed] [minutes]
Saves runs/gs_<side>_<seed>.npz (best key poses). Symmetric legs for front/back, separate legs for the sides."""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, mujoco as mj, multiprocessing as mp, time, getup_exam as GE
DE = GE.DE; LO = np.radians([-20, -22, -100, -10, -55] * 2); HI = np.radians([20, 22, 15, 85, 57.5] * 2); K = 6; SG = np.array([-1, -1, 1, 1, 1])
def decode(x, side):
    n = 3 if side in ("front", "back") else 10; X = 1 / (1 + np.exp(-x.reshape(K, n + 1))); Q = []
    for r in X:
        if n == 3: q = np.zeros(10); q[[2, 3, 4]] = q[[7, 8, 9]] = LO[2:5] + r[:3] * (HI - LO)[2:5]
        else: q = LO + r[:10] * (HI - LO)
        Q.append(q)
    return np.array(Q), .12 + 1.1 * X[:, -1] ** 1.5
def nominal():
    m = GE.model(); import copy; m = copy.copy(m); m.opt.timestep = .004; m.opt.iterations = 6; m.opt.ls_iterations = 8
    kp = 27.2 * 1.25; m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp; m.actuator_forcerange[:] = [-2.1, 2.1]; m.dof_frictionloss[6:] *= 1.4; m.dof_armature[6:] *= .29; m.geom_friction[:, 0] = .4; m.geom_friction[m.geom("floor").id, 0] = .01; m.opt.gravity[2] = -9.81 * float(os.environ.get("GR", 1)); return m
AX = dict(front=(0, 1, 0), back=(0, -1, 0), left=(-1, 0, 0), right=(1, 0, 0)); _C = {}
def lying(side, var=0):
    if (side, var) not in _C:
        m = _C.setdefault("m", nominal()); d = mj.MjData(m); g = np.random.default_rng(100 + var); w = np.zeros(4); mj.mju_axisAngle2Quat(w, np.array(AX[side], float), np.pi / 2 + (g.normal(0, .1) if var else 0)); q = DE.copy()
        if var: q = np.clip(DE + .25 * (g.uniform(LO, HI) - DE), LO + .03, HI - .03)
        d.qpos[:] = 0; d.qpos[3:7] = w; d.qpos[2] = .12; d.qpos[7:] = q; d.ctrl[:] = q
        for _ in range(400): mj.mj_step(m, d)
        _C[side, var] = (d.qpos.copy(), q)
    return _C[side, var]
def play(Q, D, side, var=0, rec=None, com=None, mu=None, tail=2.2):
    m = _C.setdefault("m", nominal()); q0, h0 = lying(side, var); d = mj.MjData(m); d.qpos[:] = q0; sp, sv = h0.copy(), np.zeros(10); ip = m.body_ipos[1].copy()
    if com is not None: m.body_ipos[1] = ip + com
    keys = np.vstack([h0, Q, DE]); T = np.r_[0, np.cumsum(np.r_[D, .8])]; n = int((T[-1] + tail) / .02); best = 0; L = []; f1 = m.site("l_foot_site").id; f2 = m.site("r_foot_site").id; tr = h0.copy()
    for k in range(n):
        t = np.array([np.interp(k * .02, T, keys[:, j]) for j in range(10)]); tr = np.clip(t, tr - .104, tr + .104)
        for _ in range(5):
            e = tr - sp; v = np.sign(e) * np.minimum(np.minimum(np.sqrt(88 * abs(e)), 4.5), abs(e) / .004); sv = np.clip(v, sv - 44 * .004, sv + 44 * .004); sp = sp + sv * .004; d.ctrl[:] = sp; mj.mj_step(m, d)
        up = d.xmat[1].reshape(3, 3)[2, 2]; z = d.qpos[2]; fz = max(d.site_xpos[f1, 2], d.site_xpos[f2, 2]); fl = min(d.site_xmat[f1].reshape(3, 3)[2, 2], d.site_xmat[f2].reshape(3, 3)[2, 2]); c = d.subtree_com[1][:2]; ft = .5 * (d.site_xpos[f1, :2] + d.site_xpos[f2, :2])
        feet = np.clip(fl, 0, 1) * np.exp(-max(fz, 0) / .02); near = np.clip(1 - np.linalg.norm(c - ft) / .16, 0, 1); L.append([up, z, feet, near, np.abs(d.actuator_force).max() / 2.1])
        if rec is not None: rec.append((d.qpos.copy(), d.qvel.copy(), tr.copy()))
    m.body_ipos[1] = ip; L = np.array(L); e = L[-50:]; stand = ((e[:, 0] > .95) & (e[:, 1] > .15)).mean(); hr = np.clip((L[:, 1] - .04) / .13, 0, 1)
    phi = .5 * L[:, 2] + L[:, 2] * L[:, 3] ** 2 * (1 + 2 * hr) + L[:, 2] * L[:, 3] * hr * np.clip(L[:, 0], 0, 1) * 2; return float(3 * stand + 1.0 * phi[-50:].mean() + 1.2 * np.sort(phi)[-15:].mean() + .3 * L[-50:, 0].mean() - .1 * (L[:, 4] > .95).mean()), float(stand)
def f(a):
    x, side, nv = a; Q, D = decode(x, side); r = [play(Q, D, side, v) for v in range(nv)]; return np.mean([s[0] for s in r]) + .5 * min(s[0] for s in r), np.mean([s[1] for s in r])
if __name__ == "__main__":
    side, seed, mins = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0, float(sys.argv[3]) if len(sys.argv) > 3 else 3; n = K * (4 if side in ("front", "back") else 11); g = np.random.default_rng(seed); t0 = time.time(); best = (-9, None, 0); NP = int(os.environ.get("NP", 10))
    with mp.get_context("spawn").Pool(NP) as pool:
        while time.time() - t0 < mins * 60:                     # restarts of CMA-ES from random points
            X0 = g.normal(0, 1.6, (400, n)); r = pool.map(f, [(x, side, 1) for x in X0], chunksize=4); m_ = X0[np.argmax([a[0] for a in r])]; s = .8; lam, mu = 60, 20; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w ** 2).sum(); cs = (me + 2) / (n + me + 5); ds = 1 + cs; cc = 4 / (n + 4); c1 = 2 / ((n + 1.3) ** 2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me)); ps = np.zeros(n); pc = np.zeros(n); C = np.eye(n); chi = np.sqrt(n); hist = []; nv = 1; loc = (-9, None, 0)
            for it in range(260):
                ev, B = np.linalg.eigh(C); D_ = np.sqrt(np.maximum(ev, 1e-10)); Z = g.normal(size=(lam, n)); Y = (Z * D_) @ B.T; X = np.clip(m_ + s * Y, -5, 5); r = pool.map(f, [(x, side, nv) for x in X], chunksize=2); v = np.array([a[0] for a in r]); o = np.argsort(-v)[:mu]
                if v[o[0]] / (nv and 1.5) > loc[0] and nv == (loc[3] if len(loc) > 3 else nv) or loc[1] is None or nv != (loc[3] if len(loc) > 3 else nv): loc = (v[o[0]] / 1.5, X[o[0]].copy(), r[o[0]][1], nv)
                yw = w @ Y[o]; m_ = m_ + s * yw; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / D_)); pc = (1 - cc) * pc + np.sqrt(cc * (2 - cc) * me) * yw; C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (Y[o].T * w) @ Y[o]; s *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1)); s = min(s, 1.5); hist.append(v[o[0]])
                if loc[2] >= .99 and nv < 6: nv = 6
                if time.time() - t0 > mins * 60 or s < .02 or (it > 70 and hist[-1] - hist[-50] < .01): break
            score = loc[0] + 5 * (loc[3] > 1); print(f"{side} {seed} {time.time()-t0:4.0f}s it {it} score {loc[0]:.2f} stands {loc[2]:.2f} on {loc[3]} starts", flush=True)
            if score > best[0]: best = (score, loc[1], loc[2]); Q, D = decode(best[1], side); np.savez(f"runs/gs_{side}_{seed}.npz", Q=Q, D=D, score=score, stand=best[2])
            if loc[3] > 1 and loc[2] > .8: break
