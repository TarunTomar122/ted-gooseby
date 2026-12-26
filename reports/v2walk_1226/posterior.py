"""Bodies that reproduce BOTH real V2 walks of 26 Dec (v2_first 10-20 s, v2_second 7.6-16.8 s). Random search over 11 unknowns, keep the best 64
as the family the RL trains on. Features per walk: complex first harmonic (gait phase) of hip rolls, knees, ankles, torso roll, torso lean, yaw rate; mean lean."""
import os, sys
os.environ["TW_HOLDI"] = "0.5"; os.environ.setdefault("OMP_NUM_THREADS", "1")
R = str(__import__("pathlib").Path(__file__).resolve().parents[2]); os.chdir(R); sys.path.insert(0, R + "/tools")
from rl_forward import load_policy
sys.modules.pop("policy"); sys.path.insert(0, R + "/reports/v2walk_1219")
import json, time, numpy as np, multiprocessing as mp, twin as TW, variants as VA, v2_walk
VA.register(); D = np.degrees; H = R + "/reports/v2walk_1226/"
W = [("policies/v2_first/policy.npz", H + "real/run-20261226-112741.npy", 10.5, 19.6), ("policies/v2_second/policy.npz", H + "real/run-20261226-114649.npy", 8.0, 16.6)]
GA = []
for z, *_ in W:
    p = json.loads(str(np.load(z)["gait"])); GA.append(np.array([v2_walk.targets(p, k / 200, .05, 0) for k in range(200)])[:, [1, 2, 3, 4, 6, 7, 8, 9]])
NAMES = ["hipL", "hipR", "kneeL", "kneeR", "ankL", "roll", "lean", "yawrate"]
def feat(i, q, up, gy, tg):
    ph = np.array([np.argmin(((GA[i] - t[[1, 2, 3, 4, 6, 7, 8, 9]]) ** 2).sum(1)) for t in tg]) / 200
    h = lambda v: 2 * ((v - v.mean()) * np.exp(-2j * np.pi * ph)).mean()
    X = [D(q[:, 1]), D(q[:, 6]), D(q[:, 3]), D(q[:, 8]), D(q[:, 4]), D(np.arcsin(up[:, 1])), D(np.arcsin(-up[:, 0])), D((gy * up).sum(1)) / 15]
    return np.r_[[h(x) for x in X], D(np.arcsin(-up[:, 0])).mean()]
def real():
    o = []
    for i, (z, f, a, b) in enumerate(W):
        L = np.load(f); s = (L[:, 0] > a) & (L[:, 0] < b); o.append(feat(i, L[s, 10:20], L[s, 4:7], L[s, 1:4], L[s, 30:40]))
    return o
WT = np.array([1, 1, 1.5, 1.5, 1, 1.5, 1, .7, .5])
RANGE = dict(lag_ms=(0, 30), damp=(.5, 1.5), acc=(34, 60), kp=(.6, 1.5), fric=(.23, .65), comx=(-15, 15), comz=(-50, 15), grav=(.45, 1.), soft=(.01, .06), tors=(.5, 6), back=(0, 3.), imu=(-3, 3), force=(.8, 1.15))
def make(c):
    b = TW.nominal(); b.update(lag_ms=c["lag_ms"], damp=c["damp"], acc=np.full(10, c["acc"]), kp=np.full(2, c["kp"]), fric=c["fric"], com=np.array([c["comx"], 0, c["comz"]]),
                               backlash=max(c["back"], .02), imu=np.array([0., c["imu"]]), force=np.full(2, c["force"])); return b
def setup(tw, c):
    m = tw.m; m.opt.gravity[2] = -9.81 * c["grav"]; m.geom_solref[:, 0] = c["soft"]; m.geom_friction[tw.feet, 1] *= c["tors"]
def sim(c, i, n=330, seed=0):
    P = load_policy(W[i][0]); tw = TW.Twin("v2_foot100", "backlash"); tw.reset(make(c), seed=seed, q0=P.default); setup(tw, c); P.reset(P.default); o_ = []; clr = []
    for k in range(n):
        o = tw.observe(); a = P.step(o["gyro"], o["grav"], (.05 if k > 10 else 0, 0, 0), o["q"], o["qd"]); tw.step(a); clr.append(tw.clearance())
        o_.append(np.r_[o["q"], -o["grav"], o["gyro"], a])
        if not tw.upright(): return None
    X = np.array(o_)[90:]; return feat(i, X[:, :10], X[:, 10:13], X[:, 13:16], X[:, 16:26]), np.percentile(np.array(clr)[90:] * 1000, 95, axis=0)
def job(c):
    e = 0; F = []
    for i in (0, 1):
        r = sim(c, i)
        if r is None: return 999., c, None
        F.append(r); e += float(np.sum(WT * np.abs(r[0] - RL[i])))
    return e, c, [f[1].round(1).tolist() for f in F]
RL = real()
if __name__ == "__main__":
    rng = np.random.default_rng(3); draw = lambda: {k: float(rng.uniform(*v)) for k, v in RANGE.items()}; t = time.time()
    for i in (0, 1): print("real walk", i, dict(zip(NAMES, [f"{abs(z):.1f}/{D(np.angle(z)):.0f}" for z in RL[i][:-1]])), "lean %.1f" % RL[i][-1].real, flush=True)
    with mp.get_context("spawn").Pool(10) as P:
        S = P.map(job, [draw() for _ in range(2500)], chunksize=5); S.sort(key=lambda r: r[0]); print("random best", [round(s[0], 1) for s in S[:5]], f"{time.time()-t:.0f}s", flush=True)
        for g in range(5):                               # narrow in: resample around the best 60, keep all
            top = [s[1] for s in S[:60]]; X = np.array([[c[k] for k in RANGE] for c in top]); sd = X.std(0) * .8; N = []
            for _ in range(500):
                a = X[rng.integers(60)] + rng.normal(0, sd); N.append({k: float(np.clip(v, *RANGE[k])) for k, v in zip(RANGE, a)})
            S += P.map(job, N, chunksize=5); S.sort(key=lambda r: r[0]); print("gen", g, [round(s[0], 1) for s in S[:3]], round(S[63][0], 1), f"{time.time()-t:.0f}s", flush=True)
            json.dump(S[:64], open(H + "posterior.json", "w"))
    X = np.array([[s[1][k] for k in RANGE] for s in S[:64]])
    for j, k in enumerate(RANGE): print("%-7s median %.2f  [%.2f .. %.2f] of %s" % (k, np.median(X[:, j]), *np.percentile(X[:, j], [10, 90]), RANGE[k]))
    print("lift L,R in the twin, walk 1 / 2:", np.median([s[2] for s in S[:64]], 0).round(1).tolist())
    c = S[0][1]
    for i in (0, 1): r = sim(c, i); print("best body, walk", i, dict(zip(NAMES, [f"{abs(z):.1f}/{D(np.angle(z)):.0f}" for z in r[0][:-1]])), "lean %.1f" % r[0][-1].real)
