"""Final exam for walking styles: the same 40 random Teds for each one, not used while training or choosing.

Every Ted gets his own motor strength, stiffness, gear friction, speed ramp, delay, floor grip, joint zeros (up to 4 degrees
off), tilted sensor and a shove, and is asked to walk forward, back, turn both ways or stand.

    train/.venv/bin/python tools/style_test.py policies/*/policy.npz"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from gait_check import run

CMDS = [(.08, 0, 0)] * 3 + [(-.06, 0, 0), (0, 0, .6), (0, 0, -.6), (0, 0, 0), (.05, 0, .3)]


def ted(i):
    r = np.random.default_rng(9000 + i); u = r.uniform
    return dict(seed=9000 + i, force=u(1.4, 2.4), kp=u(.85, 1.2), loss=u(1, 4), acc=u(25, 60), vmax=u(4.4, 5.2), delay=int(r.integers(0, 3)),
                fric=u(.45, .9), zero=u(0, 4), imu=u(0, 3), push=u(0, .4))


def job(a):
    p, i = a; c = CMDS[i % len(CMDS)]
    return p, c, run(p, c, secs=8, **ted(i))


if __name__ == "__main__":
    P = sys.argv[1:]; n = 40; D = {p: [] for p in P}
    with ProcessPoolExecutor(8) as ex:
        for p, c, r in ex.map(job, [(p, i) for p in P for i in range(n)], chunksize=2): D[p].append((c, r))
    rows = []
    for p, R in D.items():
        ok = [(c, r) for c, r in R if r["fell"] is None]; mv = [(c, r) for c, r in ok if any(c)]
        f = [r for c, r in ok if c == (.08, 0, 0)]; st = [r for c, r in ok if not any(c)]; t = [r["wz"] / c[2] for c, r in ok if c[0] == 0 and c[2]]
        name = Path(p).parent.name if Path(p).name == "policy.npz" else Path(p).stem
        rows.append((len(R) - len(ok), -np.mean([min(r["lift"]) for c, r in mv]), f"{name:16s} falls {len(R) - len(ok):2d}/{n} | lift {np.mean([np.mean(r['lift']) for c, r in mv]):4.1f} mm, weaker foot {np.mean([min(r['lift']) for c, r in mv]):4.1f}, over 5 mm {100 * np.mean([min(r['lift']) > 5 for c, r in mv]):3.0f}% | "
              f"forward {1000 * np.mean([r['vx'] for r in f]):3.0f} of 80 mm/s | turn {100 * np.mean(t):3.0f}% of asked | rock ±{np.mean([r['rock'] for c, r in mv]):4.1f}° | standing feet move {np.mean([np.mean(r['hi']) for r in st]) if st else np.nan:4.1f} mm, rock ±{np.mean([r['rock'] for r in st]) if st else np.nan:.1f}°"))
    for _, _, s in sorted(rows): print(s)
