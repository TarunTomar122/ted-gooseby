"""Fetch the round 5 training snapshots from the cluster and rank them in the twin (one line per snapshot).

    train/.venv/bin/python tools/r5_eval.py OUT_DIR [--all]      # newest snapshot of each run, or all of them"""
import json, re, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gait_check import ROOT, summary

# Ted after the motor fix / Ted if the motors stay on their gentle ramp. Both: 1.8 N m, sagging battery, zeros and sensor a bit off.
REAL = dict(force=1.8, kp=.9, loss=2, delay=1, zero=2.5, imu=2, vmax=4.8)
CASES = {"fixed": dict(REAL, acc=39), "slow": dict(REAL, acc=7.7)}


def job(a):
    npz, cmd, case, seeds = a
    txt, lift, R = summary(npz, "normal", cmd, seeds=seeds, **CASES[case])
    return a, txt, lift, sum(r["fell"] is None for r in R) / len(R)


if __name__ == "__main__":
    OUT = Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
    subprocess.run(["rsync", "-az", "--include=*/", "--include=params_*.pkl", "--include=config.json", "--include=progress.jsonl", "--exclude=*",
                    "mlp:biped/train/Open_Duck_Playground/runs/r5b/", str(OUT / "runs/")], check=True)
    npzs = []
    for run in sorted((OUT / "runs").iterdir()):
        ck = [c for c in sorted(run.glob("params_*.pkl")) if int(c.stem[7:]) > 0]
        for c in (ck if "--all" in sys.argv else ck[-1:]):
            o = OUT / f"{run.name}@{int(c.stem[7:]) // 10**6}.npz"
            if not o.exists():
                subprocess.run([sys.executable, str(ROOT / "tools/export_policy.py"), str(c), str(run / "config.json"), str(o)], check=True, stdout=subprocess.DEVNULL)
            npzs.append(str(o))
    pat = next((a.split("=")[1] for a in sys.argv if a.startswith("only=")), "")
    npzs = [n for n in npzs if re.search(pat, n)]
    cmds = [(.08, 0, 0)] if "--quick" in sys.argv else [(.08, 0, 0), (-.06, 0, 0), (0, 0, .6), (0, 0, 0)]
    cases = ["slow"] if "--slow" in sys.argv else ["fixed"] if "--fixed" in sys.argv else list(CASES)
    with ProcessPoolExecutor(6) as ex:
        for (n, c, k, _), txt, lift, ok in ex.map(job, [(n, c, k, 5) for n in npzs for k in cases for c in cmds]):
            print(f"{Path(n).stem:16s} {k:5s} {c[0]:+.2f} {c[2]:+.1f} | {txt}", flush=True)
