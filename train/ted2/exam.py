"""Second-simulator exam of a walk (.npz) in the CPU servo twin with backlash, on bodies that fit the two real V2 walks.
python exam.py policy.npz [bodies] [T]   Prints one line per command: falls, speed, heading error, lift, lean, sway, knee torque."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
R = str(__import__("pathlib").Path(__file__).resolve().parents[2]); HERE = R + "/train/ted2"; sys.path.insert(0, R + "/tools")
from rl_forward import load_policy
sys.modules.pop("policy", None); sys.path.insert(0, R + "/reports/v2walk_1219")
import json, numpy as np, multiprocessing as mp, twin as TW, variants as VA
VA.register(); D = np.degrees; POST = json.load(open(R + "/reports/v2walk_1226/posterior.json"))
CMDS = dict(forward=(.07, 0, 0), back=(-.045, 0, 0), left=(0, 0, .6), right=(0, 0, -.6), arc=(.06, 0, .4), stand=(0, 0, 0), taps=(.0005, 0, 0), fast=(.11, 0, 0), spin=(0, 0, .9), slow=(.03, 0, 0))

def body(seed):
    g = np.random.default_rng(seed); c = dict(POST[seed % len(POST)][1]); b = TW.nominal()
    c["comz"] = g.uniform(-42, 0); c["grav"] = 1.0 if seed % 4 else c["grav"]; b["mass"] = g.uniform(.97, 1.08); b["ratio"] = float(np.exp(g.uniform(-.3, .3)))
    b.update(lag_ms=c["lag_ms"] + g.uniform(0, 10), damp=c["damp"], acc=np.full(10, c["acc"]), kp=np.full(2, c["kp"]) * (1 + g.uniform(-.06, .06, 2)), fric=float(np.clip(c["fric"] * g.uniform(1, 1.4), .25, .8)), com=np.array([g.uniform(-9, 9), g.uniform(-4, 4), c["comz"]]),
             backlash=max(c["back"], .02), imu=np.array([g.uniform(-1.5, 1.5), c["imu"]]), force=np.full(2, c["force"]), zero=g.uniform(-2, 2, 10), cant=g.uniform(-2, 2, 2), gyro_bias=g.normal(0, .004, 3), obs_lag=int(g.integers(0, 2)))
    return b, c

def make(P, seed, tough={}):
    b, c = body(seed); b.update({k: (v(b[k]) if callable(v) else v) for k, v in {k: tough[k] for k in tough if k not in ('twist', 'grav', 'qdlag', 'imulag', 'skip')}.items()}); tw = TW.Twin("v2_foot100", "backlash"); tw.reset(b, seed=seed, q0=np.asarray(P.default, float)); m = tw.m; tw.twist = tough.get('twist', 0.0); c['grav'] = tough.get('grav', c['grav'])
    m.opt.gravity[2] = -9.81 * c["grav"]; m.geom_solref[:, 0] = c["soft"]; m.geom_friction[tw.feet, 1] *= c["tors"]; return tw

def run(a):
    path, name, seed, T, push = a[:5]; tough = a[5] if len(a) > 5 else {}; P = load_policy(path); cmd = np.array(CMDS[name], float)
    if T: P.T = P.period = T
    tw = make(P, seed, tough); P.reset(P.default); g = np.random.default_rng(seed + 999); L = []; H = []; n = 500; y0 = tw.yaw(); goal = 0.; yaw = y0; acc = 0.; xy = tw.xy(); trav = 0.
    for k in range(n):
        if push and k % 100 == 60: tw.set_push(g.normal(0, 1, 2) * push * tw.mass * .7)
        c = cmd if k > 25 else cmd * 0; o = tw.observe(); H.append(o); a, b = H[max(0, len(H) - 1 - tough.get('imulag', 0))], H[max(0, len(H) - 1 - tough.get('qdlag', 1))]
        if not (tough.get('skip') and k and g.random() < tough['skip']): t = P.step(a["gyro"], a["grav"], c, o["q"], b["qd"])
        out = tw.step(t)
        dy = (tw.yaw() - yaw + np.pi) % (2 * np.pi) - np.pi; yaw = tw.yaw(); acc += dy; goal += c[2] * .02; p = tw.xy(); trav += (p - xy) @ [np.cos(yaw), np.sin(yaw)]; xy = p
        s = P.R; ux = tw.d.xmat[tw.torso].reshape(3, 3)[2]
        L.append(np.r_[tw.clearance() * 1000, acc, D(np.arcsin(-ux[0])), D(np.arcsin(np.clip(ux[1], -1, 1))), out[:10], out[12:14], t])
        if not tw.upright(): return dict(fall=1, t=k * .02)
    L = np.array(L)[100:]; sec = len(L) * .02; h = L[:, 0]
    pk = [np.median([L[i:i + 28, j].max() for i in range(0, len(L) - 28, 28)]) for j in (0, 1)]
    return dict(fall=0, v=trav / (.02 * (n - 25)), turn=D(acc) / (.02 * (n - 25)), herr=abs(D(acc - goal)), liftL=pk[0], liftR=pk[1], lean=L[:, 3].mean(), leansd=L[:, 3].std(), roll=np.percentile(abs(L[:, 4] - L[:, 4].mean()), 95), knee=np.percentile(L[:, [8, 13]], 95), slip=L[:, 15:17].mean() * 100,
                jerk=np.abs(np.diff(L[:, 17:27], 2, axis=0)).mean() * 1000)

def table(path, n=32, T=None, push=0., names=None, pool=None, tough={}):
    J = [(path, c, s, T, push, tough) for c in (names or CMDS) for s in range(n)]; R_ = pool.map(run, J, chunksize=4); out = {}
    for i, c in enumerate(names or CMDS):
        r = R_[i * n:(i + 1) * n]; ok = [x for x in r if not x["fall"]]; out[c] = dict(falls=n - len(ok), **{k: round(float(np.median([x[k] for x in ok])), 3) for k in (ok[0] if ok else {}) if k != "fall"})
        if ok: out[c]["herr90"] = round(float(np.percentile([x["herr"] for x in ok], 90)), 1)
        print(f"{c:8s}", out[c], flush=True)
    return out

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(10) as pool:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 32; T = float(sys.argv[3]) if len(sys.argv) > 3 else None
        table(sys.argv[1], n, T, 0., sys.argv[4].split(',') if len(sys.argv) > 4 else ['forward', 'back', 'left', 'right', 'arc', 'stand'], pool); len(sys.argv) > 4 and sys.exit(); print("with shoves .2 m/s"); table(sys.argv[1], n, T, .2, ["forward", "stand"], pool)
