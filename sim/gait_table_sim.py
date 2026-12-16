"""Turn the searched walks (gait_search.py) into the gait table the training reads, recorded from physics.

    ../.venv/bin/python gait_table_sim.py DIR PREFIX out.npz      # reads DIR/PREFIX_{step,fwd,back,turn,ft,bt}.npz

Every cell is a walk that was really simulated with honest motors, so the example the policy copies is one Ted can do.
Right turns are the left turns mirrored. Extra field `low`: height of each foot's lowest corner (mm), the lift target."""
import sys
from pathlib import Path

import numpy as np
from gait_search import NAMES, sim

D, PRE, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
N, VX, WZ = 64, np.array([-.08, 0, .06, .11]), np.array([-.5, 0, .5])
F = {k: np.load(D / f"{PRE}_{k}.npz") for k in ("step", "fwd", "back", "turn", "ft", "bt")}
x0, T, acc = F["step"]["x"], float(F["step"]["T"]), float(F["step"]["acc"])
KW = dict(acc=acc, force=2.0, kp=.95, loss=1.5, floor=.6)
MIRROR, SGN = np.r_[5:10, 0:5], np.array([-1, -1, 1, 1, 1] * 2)        # left <-> right


def record(x):
    r = sim(x, T, **KW, secs=12, rec=True)
    if r is None: return None
    X = r["rec"]; t = X[:, 0]; K = int(round(T / .01)); ph = (t / T) % 1; b = np.round(ph * K).astype(int) % K; n = np.bincount(b, minlength=K)

    def avg(y):                                                             # mean stride on the recorded phases, then 64 samples
        z = np.stack([np.bincount(b, w, K) / n for w in y.T], 1); p = np.arange(K + 1) / K
        return np.stack([np.interp(np.arange(N) / N, p, np.r_[c, c[:1]]) for c in z.T], 1)
    q = X[:, 4:8]; yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)); yu = np.unwrap(yaw)
    base = np.polyval(np.polyfit(t, yu, 1), t)                              # steady heading; what is left is wobble
    ca, sa = np.cos(-base / 2), np.sin(-base / 2)
    qh = np.stack([ca * q[:, 0] - sa * q[:, 3], ca * q[:, 1] - sa * q[:, 2], ca * q[:, 2] + sa * q[:, 1], ca * q[:, 3] + sa * q[:, 0]], 1); qh *= np.sign(qh[:, :1])
    v = X[:, 8:11]; c, s = np.cos(base), np.sin(base); vh = np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)
    Q = avg(qh); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return r, dict(joint_pos=avg(X[:, 14:24]), joint_vel=avg(X[:, 24:34]), base_pose=np.c_[np.zeros((N, 2)), avg(X[:, 3:4]), Q], base_linvel_heading=avg(vh), base_angvel=avg(X[:, 11:14]),
                   contacts=(avg(X[:, 34:36]) < .5).astype(float), low=avg(X[:, 36:38]))


def mirror(g):
    """The same walk seen in a mirror: legs swapped, sideways things negated, half a stride later."""
    r = lambda y: np.roll(y, N // 2, 0)
    q = r(g["base_pose"]).copy(); q[:, [1, 4, 6]] *= -1
    return dict(joint_pos=r(g["joint_pos"])[:, MIRROR] * SGN, joint_vel=r(g["joint_vel"])[:, MIRROR] * SGN, base_pose=q,
                base_linvel_heading=r(g["base_linvel_heading"]) * [1, -1, 1], base_angvel=r(g["base_angvel"]) * [-1, 1, -1],
                contacts=r(g["contacts"])[:, ::-1], low=r(g["low"])[:, ::-1])


def cell(vx, wz):
    """The recorded walk nearest the wanted speeds on the line from stepping in place to the searched walk."""
    k = {(0, 0): "step", (1, 0): "fwd", (-1, 0): "back", (0, 1): "turn", (1, 1): "ft", (-1, 1): "bt"}[(int(np.sign(vx)), int(wz > 0))]
    best = None
    for s in ([1.] if k == "step" else np.arange(.5, 1.55, .1)):
        o = record(x0 + s * (F[k]["x"] - x0))
        if o is None: continue
        r = o[0]; cost = abs(r["vx"] - vx) / .05 + abs(r["wz"] - wz) / .4 + max(0, 8 - r["lift"].min()) / 4
        if best is None or cost < best[0]: best = (cost, o)
    return best[1]


sh = (len(VX), 1, len(WZ)); lab, got = np.zeros(sh + (3,)), np.zeros(sh + (3,)); R = None
for i, vx in enumerate(VX):
    for j, wz in enumerate(WZ):
        r, g = cell(vx, abs(wz)); g = mirror(g) if wz < 0 else g; sg = -1 if wz < 0 else 1
        if R is None: R = {n: np.zeros(sh + y.shape) for n, y in g.items()}
        for n, y in g.items(): R[n][i, 0, j] = y
        lab[i, 0, j], got[i, 0, j] = [vx, 0, wz], [r["vx"], sg * r["vy"], sg * r["wz"]]
        print(f"vx {vx:+.2f} wz {wz:+.2f} -> {r['vx']:+.3f} {sg * r['wz']:+.2f} | lift {r['lift'].round(1)} air {100 * r['air']:.0f}% rock {r['rock']:.1f}", flush=True)
np.savez(OUT, label_vel=lab, replay_vel=got, keep=np.ones(sh, bool), period=T, ds=1 / 3, acc=acc, **R)
print("wrote", OUT)
