"""Can V2 tip from the three-point pose (feet flat + head or back on the floor) onto his feet at all? python tip.py front|back gravity minutes"""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, mujoco as mj, multiprocessing as mp, time, gsearch as G
P = dict(front=(130, -100, -5, -25), back=(-97, 10, 85, 2)); K = 4
def start(side, gr):
    m = G._C.setdefault("m", G.nominal()); m.opt.gravity[2] = -9.81 * gr; key = ("s", side)
    if key not in G._C:
        t, h, k, a = np.radians(P[side]); d = mj.MjData(m); d.qpos[:] = 0; d.qpos[3] = np.cos(t / 2); d.qpos[5] = np.sin(t / 2); q = np.clip(np.tile([0, 0, h, k, a], 2), G.LO, G.HI); d.qpos[7:] = q; d.qpos[2] = .3; mj.mj_forward(m, d); d.qpos[2] -= min(d.site("l_foot_site").xpos[2], .3) - .001; d.ctrl[:] = q
        for _ in range(150): mj.mj_step(m, d)
        G._C[key] = (d.qpos.copy(), q); G._C[side, 0] = G._C[key]
    return G._C[key]
def f(a):
    x, side, gr = a; start(side, gr); X = 1 / (1 + np.exp(-x.reshape(K, 4))); Q = []
    for r in X: q = np.zeros(10); q[[2, 3, 4]] = q[[7, 8, 9]] = G.LO[2:5] + r[:3] * (G.HI - G.LO)[2:5]; Q.append(q)
    D = .04 + .7 * X[:, 3] ** 2; s = G.play(np.array(Q), D, side, 0, tail=1.4); return s
if __name__ == "__main__":
    side, gr, mins = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); n = K * 4; g = np.random.default_rng(0); t0 = time.time(); q0, _ = start(side, gr); print("start torso z %.3f"%q0[2], "up", 1-2*(q0[4]**2+q0[5]**2)); best = (-9, None, 0)
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 10))) as pool:
        while time.time() - t0 < mins * 60 and best[2] < .99:
            X0 = g.normal(0, 1.8, (400, n)); r = pool.map(f, [(x, side, gr) for x in X0], chunksize=8); o = np.argsort([-a[0] for a in r])[:40]; mu = X0[o].mean(0); sd = X0[o].std(0) * .9; mu = X0[o[0]]
            for it in range(45):
                X = mu + sd * g.normal(size=(100, n)); X[0] = mu; r = pool.map(f, [(x, side, gr) for x in X], chunksize=4); v = np.array([a[0] for a in r]); o = np.argsort(-v)[:15]
                if v[o[0]] > best[0]: best = (v[o[0]], X[o[0]].copy(), r[o[0]][1])
                mu = .3 * mu + .7 * X[o].mean(0); sd = np.maximum(.3 * sd + .7 * X[o].std(0), .03)
                if best[2] >= .99 or sd.max() < .08 or time.time() - t0 > mins * 60: break
            print(f"{side} g x{gr} {time.time()-t0:.0f}s best {best[0]:.2f} stand {best[2]:.2f}", flush=True)
    np.savez(f"runs/tip_{side}_{gr}.npz", x=best[1])
