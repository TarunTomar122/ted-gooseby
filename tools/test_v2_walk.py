"""V2Walk (what Ted runs) against reports/v2walk_1219's Teacher (what the simulation tests used): same targets, tick by tick,
closed loop in the V2 twin. Then: does V2Walk itself stay up over random bodies?  .venv/bin/python tools/test_v2_walk.py"""
import os, sys
os.environ["TW_HOLDI"] = "0.5"
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/tools"); os.chdir(R)
import numpy as np
from rl_forward import load_policy           # first: reports/v2walk_1219 has its own policy.py
sys.modules.pop("policy"); sys.path.insert(0, R + "/reports/v2walk_1219")
import cpg, walk as W, twin as TW, variants as VA
VA.register()
L = cpg.CPGLib.load("reports/v2walk_1219/lib/cpg_v2_foot100_knee.npz")
print("hold", W.HOLD_K, W.HOLD_W, W.HOLD_Q, W.HOLD_I, "model", L.model)

def go(body, seed, cmds, variant="plain", check=False):
    tw = TW.Twin(L.model, variant); P = load_policy("policies/v2_first/policy.npz")
    tw.reset(body, seed=seed, q0=L.stand); P.reset(L.stand)
    T = W.Teacher(L, hold="switch", lo=tw.lo, hi=tw.hi); worst = 0; yaw = []; xy = [tw.xy().copy()]
    for k, c in enumerate(cmds):
        o = tw.observe(); g = o["grav"] / np.linalg.norm(o["grav"])
        a = P.step(o["gyro"], g, (c[0], 0, c[1]), o["q"], o["qd"])
        if check: worst = max(worst, float(np.abs(a - T.act(o, c)).max()))
        tw.step(a); yaw.append(tw.yaw()); xy.append(tw.xy().copy())
        if not tw.upright(): return dict(fell=k * .02, worst=worst)
    xy = np.array(xy); n = len(cmds)
    return dict(fell=None, worst=worst, yaw=np.degrees(yaw[-1] - yaw[0]), dist=float(np.linalg.norm(xy[-1] - xy[0])))

if __name__ == "__main__":
    c = np.zeros((600, 2)); c[1:] = (.05, 0); c[0] = (.05, 0)
    t = c.copy(); t[200:400, 1] = .3
    print("same maths, straight:", go(TW.nominal(), 0, c, check=True)); print("same maths, turn:", go(TW.nominal(), 0, t, check=True))
    sg = np.zeros((900, 2)); sg[50:300] = (.05, 0); sg[400:600] = (.05, .3); sg[600:800] = (0, -.3)
    for v in ("plain", "backlash"):
        for name, cm in (("forward 12 s", c), ("stand/go/turn/turn on spot/stop", sg)):
            r = [go(TW.nominal() if i == 0 else TW.body(np.random.default_rng(7000 + i), 1.0), i, cm, v) for i in range(16)]
            print(v, name, "falls", sum(x["fell"] is not None for x in r), "/16", [x["fell"] for x in r if x["fell"] is not None],
                  "median distance %.2f m" % np.median([x["dist"] for x in r if x["fell"] is None]))
