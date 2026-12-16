"""The same key presses on every kind of floor and with every kind of fault, one at a time.

    train/.venv/bin/python tools/surface_exam.py [--n 24] POLICY.npz[:opts] ...

Each cell: how often he stayed up / how often he did what was asked (%)."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from robust_exam import CMDS, row, spec, job as _job
import robust_exam
from robust_sim import ted

W = {  # name: what is changed on an otherwise ordinary random Ted (grip 0.7, level floor, healthy motors)
    "hard floor": {}, "polished (grip .35)": dict(fric=.35), "very slippery (.22)": dict(fric=.22), "rubber mat (1.1)": dict(fric=1.1),
    "carpet": dict(ground="carpet", fric=.9), "uneven tiles": dict(ground="tiles"), "3 mm edges": dict(ground="edge"), "slope 3 deg": "slope",
    "one slow motor": "slow", "weak battery": dict(force=1.4, vmax=3.9, kp=.8), "zeros off 4 deg": "zero", "bumped hard": "kick"}


def one(a):
    p, w, i = a; r = np.random.default_rng(90000 + i); t = ted(r, .5); t.update(fric=.7, slow={}, force=1.9, slope=np.zeros(2), kicks=[])
    c = W[w]; th = r.uniform(0, 2 * np.pi)
    if c == "slope": c = dict(slope=3 * np.array([np.cos(th), np.sin(th)]))
    elif c == "slow": c = dict(slow={int(i % 10): (3., 1.5)})
    elif c == "zero": c = dict(zero=r.choice([-4, 4], 10) * r.uniform(.5, 1, 10))
    elif c == "kick": c = dict(kicks=[(float(x), float(r.uniform(0, 6.28)), 4., .15) for x in r.uniform(1, 25, 4)])
    t.update(c); robust_exam.ted = lambda *_: t          # job() asks for a Ted: give it this one
    return p, w, _job((p, i, 1.0))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("p", nargs="+"); a.add_argument("--n", type=int, default=24); a.add_argument("--workers", type=int, default=8); a = a.parse_args()
    R = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for p, w, o in ex.map(one, [(p, w, i) for p in a.p for w in W for i in range(a.n)], chunksize=4): R.setdefault((p, w), []).append(o)
    name = lambda p: p.replace("/policy.npz", "").split("/")[-1][-22:]
    print(f"{'stays up / obeys (%)':22s}" + "".join(f"{name(p):>24s}" for p in a.p)); tot = {p: [] for p in a.p}
    for w in W:
        line = f"{w:22s}"
        for p in a.p: k = row(p, R[p, w]); tot[p].append((100 * (1 - k["fall"]), 100 * k["obey"])); line += f"{tot[p][-1][0]:17.0f} / {tot[p][-1][1]:3.0f} "
        print(line)
    print(f"{'ALL':22s}" + "".join("{:17.0f} / {:3.0f} ".format(*np.mean(tot[p], 0)) for p in a.p))
