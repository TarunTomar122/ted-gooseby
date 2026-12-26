"""Remember-and-build-on search (Go-Explore) for a get-up, both legs free, full servo model and real part outlines.
python explore.py front seed minutes  -> runs/ex_<side>_<seed>.pkl : archive of poses reached + the key-pose path to each; prints how close to standing."""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, mujoco as mj, multiprocessing as mp, time, pickle, gsearch as G
LO, HI, DE = G.LO, G.HI, G.DE; C = {}; GOAL = int(os.environ.get('GOAL', 0)); MIR = np.r_[5:10, 0:5]; SG = np.tile([-1, -1, 1, 1, 1], 2)
def setup():
    if "m" not in C: m = C["m"] = G.nominal(); m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_ENERGY); m.opt.iterations = 10; C["d"] = mj.MjData(m); C["f"] = [m.site(n).id for n in ("l_foot_site", "r_foot_site")]
    return C["m"], C["d"]
def roll(s, targets):            # s = (qpos,qvel,tr,sp,sv), one target pose per 20 ms
    m, d = setup(); d.qpos[:], d.qvel[:] = s[0], s[1]; d.qacc_warmstart[:] = 0; tr, sp, sv = s[2].copy(), s[3].copy(), s[4].copy(); e0 = None
    for t in targets:
        work = 0.
        tr = np.clip(t, tr - .104, tr + .104)
        for _ in range(5):
            e = tr - sp; v = np.sign(e) * np.minimum(np.minimum(np.sqrt(88 * abs(e)), 4.5), abs(e) / .004); sv = np.clip(v, sv - .176, sv + .176); sp = sp + sv * .004; d.ctrl[:] = sp; mj.mj_step(m, d); work += max(0., float(d.actuator_force @ d.qvel[6:])) * .004; en = float(d.energy.sum()); gain = 0. if e0 is None else en - e0 - max(0., float(d.actuator_force @ d.qvel[6:])) * .004; e0 = en; C['bad'] = C.get('bad', 0) if gain < .004 else 1
        yield d, (d.qpos.copy(), d.qvel.copy(), tr, sp, sv)
def feat(d):
    u = d.xmat[1].reshape(3, 3)[2]; z = d.qpos[2]; com = d.subtree_com[1][:2]; fl = []; xy = []
    for f in C["f"]: fl.append(d.site_xmat[f].reshape(3, 3)[2, 2] > .94 and d.site_xpos[f, 2] < .008); xy.append(d.site_xpos[f, :2].copy())
    if fl[0] and fl[1]: v = xy[1] - xy[0]; t = np.clip((com - xy[0]) @ v / max(v @ v, 1e-6), 0, 1); off = np.linalg.norm(com - xy[0] - t * v)
    elif fl[0] or fl[1]: off = np.linalg.norm(com - xy[0 if fl[0] else 1])
    else: off = .15
    n = fl[0] + fl[1]; phi = u[2] + min((z - .04) / .13, 1.) + .35 * n - 8 * min(off, .15); th = np.round(d.qpos[7:] / 1.0).astype(int)
    return (*np.round(u / .3).astype(int), int(z / .015), n, int(min(off, .15) / .02), *th[[2, 3, 7, 8]]), phi, u[2], z, n, off
GS = None
def goal(d):                       # closeness to the nearest stable half-kneel (either side)
    global GS
    if GS is None:
        L = pickle.load(open("runs/lunge.pkl", "rb")); X = []
        for q, h in L:
            R = np.zeros(9); mj.mju_quat2Mat(R, q[3:7]); u = R.reshape(3, 3)[2]; X.append(np.r_[u * 1.5, q[2] / .04, .6 * q[7:]]); X.append(np.r_[u * [1.5, -1.5, 1.5], q[2] / .04, .6 * (q[7:][MIR] * SG)])
        GS = np.array(X)
    x = np.r_[d.xmat[1].reshape(3, 3)[2] * 1.5, d.qpos[2] / .04, .6 * d.qpos[7:]]; return -float(np.linalg.norm(GS - x, axis=1).min())
def finish(st, n=150, rec=None):   # the learned walk takes over: small steps on the spot, then stand. True if he ends up standing.
    m, d = setup()
    if "P" not in C: sys.path.insert(0, G.GE.R + "/tools"); from rl_forward import load_policy; C["P"] = load_policy(G.GE.R + "/policies/v2_walk/policy.npz"); C["imu"] = m.site("imu").id; C["gy"] = m.sensor_adr[m.sensor("gyro").id]
    P = C["P"]; mj.mj_forward(m, d); P.reset(st[2]); ok = 0; qd1 = d.qvel[6:].copy()
    for k in range(n):
        R = d.site_xmat[C["imu"]].reshape(3, 3); q = d.qpos[7:].copy(); qd = d.qvel[6:].copy(); t = P.step(d.sensordata[C["gy"]:C["gy"] + 3].copy(), -R[2], np.array([.0005 if k < 70 else 0., 0, 0]), q, qd1); qd1 = qd
        for d, st in roll(st, [np.asarray(t, float)]): pass
        u = d.xmat[1].reshape(3, 3)[2, 2]; ok = ok + 1 if u > .97 and d.qpos[2] > .16 else 0
        if rec is not None: rec.append((st[0].copy(), st[1].copy(), np.asarray(t, float).copy(), st[2].copy()))
        if u < .6: return False
    return ok > 40
def expand(a):
    jobs, seed = a; g = np.random.default_rng(seed); out = []
    for i, s, dep in jobs:
        q0 = s[2]; r = g.random()
        t = LO + g.random(10) * (HI - LO); t[[0, 5]] *= g.random(); t[[1, 6]] *= g.random() ** .5
        if r < .35: t[5:] = t[:5] * SG[:5]                                     # both legs the same
        elif r < .6: t = np.where(np.arange(10) < 5, t, q0) if g.random() < .5 else np.where(np.arange(10) < 5, q0, t)
        elif r < .85: t = np.where(g.random(10) < .3, t, q0)
        if g.random() < .3: t = np.clip(q0 + g.normal(0, .25, 10), LO, HI)
        n = int(5 + 40 * g.random() ** 1.5); C['bad'] = 0
        for k, (d, st) in enumerate(roll(s, [t] * n)):
            if C['bad']: break
            if k == n - 1 or k % 8 == 7:
                if C['bad'] or not np.isfinite(st[0]).all() or np.abs(st[1][:3]).max() > 1.2 or np.abs(st[1][3:]).max() > 14 or st[0][2] > .2 or (d.ncon and d.contact.dist[:d.ncon].min() < -.006): break
                c, phi, uz, z, nf, off = feat(d); phi = goal(d) if GOAL else phi; out.append((i, c, phi, tuple(x.copy() for x in st), t, k + 1, 0))
                if uz > .85 and z > .14 and np.abs(st[1][3:6]).max() < 3:
                    s2 = tuple(x.copy() for x in st)
                    if finish(s2): out.append((i, c, 99., s2, t, k + 1, 1))
                    break
    return out
if __name__ == "__main__":
    side, seed, mins = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); g = np.random.default_rng(seed); setup(); NP = int(os.environ.get("NP", 10)); A = []; idx = {}; won = []
    st0 = [G.lying(side, v) for v in range(12)] if side in G.AX else pickle.load(open(f"runs/{side}.pkl", "rb"))
    for q, h in st0:
        if isinstance(h, tuple): s = h; c, phi = feat([x for x in roll(s, [s[2]])][-1][0])[:2]; idx[(c, len(A))] = len(A); A.append([s, phi, 1, -1, s[2], 0, 0]); continue
        s = (q, np.zeros(16), h, h.copy(), np.zeros(10)); d = [(None, x[1]) + feat(x[0])[:2] for x in roll(s, [h] * 5)][-1]; c, phi = d[2:]; idx[c] = len(A); A.append([d[1], phi, 1, -1, h, 5, 0])      # state, phi, visits, parent, target, ticks, total
    t0 = time.time(); it = 0; tl = 0
    with mp.get_context("spawn").Pool(NP) as pool:
        while time.time() - t0 < mins * 60:
            phi = np.array([a[1] for a in A]); n = np.array([a[2] for a in A]); w = 1 / np.sqrt(n); w1 = w / w.sum(); w2 = w * np.exp((phi - phi.max()) / .25); w2 /= w2.sum(); w3 = w * np.exp((phi - phi.max()) / .8); w3 /= w3.sum()
            pick = g.choice(len(A), 800, p=.3 * w1 + .3 * w2 + .4 * w3); js = [(int(i), A[i][0], 0) for i in pick]
            for i in pick: A[i][2] += 1
            for r in pool.imap_unordered(expand, [(js[j:j + 20], int(g.integers(1 << 31))) for j in range(0, 800, 20)]):
                for i, c, ph, st, t, k, w_ in r:
                    tot = A[i][6] + k
                    if w_: won.append((i, t, k, st)); A.append([st, -9., 1e9, i, t, k, tot]); continue
                    if c not in idx: idx[c] = len(A); A.append([st, ph, 1, i, t, k, tot])
                    elif ph > A[idx[c]][1] + .05 or (ph > A[idx[c]][1] - .02 and tot < A[idx[c]][6] - 10): idx[c] = len(A); A.append([st, ph, max(1, 0), i, t, k, tot])
            it += 1
            if time.time() - tl > 30:
                tl = time.time(); b = max(range(len(A)), key=lambda i: A[i][1]); q = A[b][0][0]; print(f"{tl-t0:5.0f}s {it*800} tries, {len(idx)} poses, best {A[b][1]:.2f} z {q[2]*1000:.0f} up {1-2*(q[4]**2+q[5]**2):.2f} t {A[b][6]*.02:.1f}s, stands {len(won)}", flush=True)
                if len(won) > int(os.environ.get("WINS", 60)): break
    pickle.dump((A, won), open(f"runs/ex{'g' if GOAL else ''}_{side}_{seed}.pkl", "wb"))
