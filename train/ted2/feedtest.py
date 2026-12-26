import exam as X, numpy as np, json, sys, multiprocessing as mp, itertools, v2_walk
def go(a):
    kw, s = a; P = X.load_policy(str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/policies/v2_second/policy.npz"); p = dict(P.p, **{k: v for k, v in kw.items() if not k.startswith("x_")})
    for k, v in kw.items():
        if k.startswith("x_"): p[k[2:]] = P.p[k[2:]] * v
    P.p = p; still = dict(p, roll_a=0., roll_h3=0., fold=0., push=0., step0=0., swr=0., toe=0.); P.default = v2_walk.targets(still, 0.).astype(np.float32); P.period = p["T"]; P.K = 1.5
    tw = X.make(P, s); P.reset(P.default); L = []
    for k in range(400):
        o = tw.observe(); tw.step(P.step(o["gyro"], o["grav"], (.05 if k > 10 else 0, 0, 0), o["q"], o["qd"])); L.append(tw.clearance() * 1000)
        if not tw.upright(): return [1, 0, 0, 0]
    L = np.array(L)[100:]; u = tw.d.xmat[tw.torso].reshape(3, 3)[2]; return [0, *[np.median([L[i:i + 25, j].max() for i in range(0, 300, 25)]) for j in (0, 1)], np.degrees(np.arcsin(-u[0]))]
if __name__ == "__main__":
    G = [dict(lean=l, T=T, x_swr=sw, x_roll_h3=h, x_fold=f, step0=0. ) for l in (-.36, 0.) for T in (.457, .52) for sw in (1., 1.4) for h in (1., 1.5) for f in (1., 2.)]
    with mp.get_context("spawn").Pool(10) as P: R = np.array(P.map(go, [(g, s) for g in G for s in range(12)], chunksize=4)).reshape(len(G), 12, 4)
    for g, r in zip(G, R): ok = r[r[:, 0] == 0]; print(g, "falls", int(r[:, 0].sum()), np.round(np.median(ok[:, 1:], 0), 1) if len(ok) else "")
