"""The exam a policy must pass before the real Ted sees it: the user's own kind of key presses, on many wrong Teds.

    train/.venv/bin/python tools/robust_exam.py [--n 120] [--hard] POLICY.npz[:sym][:head=2] ...

Every press (forward 3 s, short taps, back, turn left, turn right, forward 4 s) is judged by what a person sees: did he tip
over, did he go the way he was told, did he drift sideways or turn away?"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from robust_sim import ted, walk

P = [((0, 0, 0), 1.5), ((.08, 0, 0), 3), ((0, 0, 0), 1.2), ((.08, 0, 0), .4), ((0, 0, 0), .6), ((.08, 0, 0), .4), ((0, 0, 0), 1), ((-.06, 0, 0), 3),
     ((0, 0, 0), 1.2), ((0, 0, .5), 2), ((0, 0, 0), 1), ((0, 0, -.5), 2), ((0, 0, 0), 1.2), ((.08, 0, 0), 4), ((0, 0, 0), 2)]
NAME = ["", "fwd", "", "tap", "", "tap", "", "back", "", "left", "", "right", "", "fwd", ""]
CMDS = np.concatenate([np.tile(c, (int(round(s / .02)), 1)) for c, s in P]); END = np.cumsum([int(round(s / .02)) for _, s in P])

SEED = int(os.environ.get("EXAM_SEED", 50000))          # other numbers = Teds nobody has been picked on


def spec(a):
    f, *o = a.split(":"); k = {}
    for x in o:
        if x == "sym": k["sym"] = True
        elif x.startswith("head="): k["heading"] = float(x[5:])
        elif x == "tap": k["tap"] = .9
        elif x.startswith("speed="): k["speed"] = float(x[6:])
    return f, k


def job(a):
    p, i, s = a; f, k = spec(p); sp = k.pop("speed", 1.); t = ted(np.random.default_rng(SEED + i), abs(s))
    if s < 0:                                  # --like: a Ted that behaved like the real one on 15 Dec (both recordings), with fresh pushes and grip
        k0 = json.loads((Path(__file__).parent.parent / "sim/real_like_teds.json").read_text())[i % 60]
        t = {**t, **{a: np.array(b) if isinstance(b, list) else b for a, b in k0.items() if a not in ("kicks", "seed")}, "slow": {int(a): b for a, b in k0["slow"].items()}}
    Q, U, Y, T, F = walk(f, CMDS * [sp, 1, 1], **t, **k); n = len(T); out = dict(p=p, i=i, fell=None if n == len(CMDS) else n * .02, seg=[], t={k: v for k, v in t.items() if k in ("fric", "slow")})
    for (c, sec), name, b in zip(P, NAME, END):
        a0 = b - int(round(sec / .02)); e = min(b + (30 if name == "tap" else 15), len(CMDS))          # + 0.3 s: the step he is in
        if a0 >= n - 5: break
        if n < e: out["seg"].append((name or "stand", None)); break
        d = (T[e - 1] - T[a0]) * 1000; y = Y[a0]; turn = np.degrees(Y[e - 1] - Y[a0]); up = U[a0:e]
        fw, le = np.cos(y) * d[0] + np.sin(y) * d[1], -np.sin(y) * d[0] + np.cos(y) * d[1]
        out["seg"].append((name or "stand", (fw, le, turn, np.degrees(np.arctan2(up[:, 1], up[:, 2])).std(), np.percentile(F[a0:e], 90, axis=0).min())))
    return out


def good(name, r):
    """Would a person say 'he did what I asked'?"""
    if r is None: return False
    fw, le, turn = r[:3]
    if name in ("fwd", "back"): g = fw if name == "fwd" else -fw; return g > 40 and abs(le) < .5 * g and abs(turn) < 15
    if name in ("left", "right"): t = turn if name == "left" else -turn; return t > 20 and np.hypot(fw, le) < 60
    if name == "stand": return np.hypot(fw, le) < 25 and abs(turn) < 8
    if name == "tap": return 8 < fw < 100 and abs(le) < max(15, .5 * fw) and abs(turn) < 8          # 0.08 m/s for 0.9 s is 72 mm
    return True


def exam(paths, n, s, workers=8):
    R = {p: [] for p in paths}
    with ProcessPoolExecutor(workers) as ex:
        for o in ex.map(job, [(p, i, s) for p in paths for i in range(n)], chunksize=2): R[o["p"]].append(o)
    return R


def row(p, R):
    f = np.mean([o["fell"] is not None for o in R]); k = {}
    for name in ("fwd", "tap", "back", "left", "right", "stand"):
        # a press he never reached because he fell earlier counts as not done
        want = NAME.count(name) if name != "stand" else NAME.count("")
        k[name] = np.mean([sum(good(a, r) for a, r in o["seg"] if a == name) / want for o in R])
    v = np.array([r for o in R for a, r in o["seg"] if a == "fwd" and r is not None])
    obey = np.mean([k["fwd"], k["fwd"], k["tap"], k["back"], k["left"], k["right"]]); m = np.median(np.abs(v), 0) if len(v) else np.full(5, np.nan)
    return dict(name=p, fall=f, obey=obey, **k, fwd_mm=np.median(v[:, 0]) if len(v) else np.nan, side_mm=m[1], turn_deg=m[2], rock=m[3], lift=np.median(v[:, 4]) if len(v) else np.nan,
                score=100 * (obey * .7 + k["stand"] * .1 + (1 - f) * .2))


def show(D):
    print(f"{'policy':44s} score  tips  obeys |  fwd  tap back left right stand | fwd press: mm ahead, |side|, |turn|, rock, lift")
    for r in sorted(D, key=lambda r: -r["score"]):
        n = r["name"].replace("/policy.npz", "").split("/")[-1] if "/" in r["name"] else r["name"]; n += "".join(":" + x for x in r["name"].split(":")[1:]) if ":" in r["name"] and ":" not in n else ""
        print(f"{n[-44:]:44s} {r['score']:5.1f} {100 * r['fall']:4.0f}% {100 * r['obey']:5.0f}% | " + " ".join(f"{100 * r[k]:4.0f}" for k in ("fwd", "tap", "back", "left", "right", "stand"))
              + f" | {r['fwd_mm']:5.0f} {r['side_mm']:5.0f} {r['turn_deg']:5.1f} {r['rock']:5.1f} {r['lift']:5.1f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("p", nargs="+"); a.add_argument("--n", type=int, default=120); a.add_argument("--hard", action="store_true"); a.add_argument("--like", action="store_true"); a.add_argument("--out"); a.add_argument("--workers", type=int, default=8)
    a = a.parse_args(); R = exam(a.p, a.n, -1.0 if a.like else 1.6 if a.hard else 1.0, a.workers); D = [row(p, r) for p, r in R.items()]; show(D)
    if a.out: Path(a.out).write_text(json.dumps(D, indent=1, default=float))
