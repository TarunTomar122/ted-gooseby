"""Grade every snapshot of every run on both exams (standard and real-like) and list the best.  scan_snapshots.py DIR... [--n 40]"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from robust_exam import exam, row
if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40; P = []
    for d in [a for a in sys.argv[1:] if Path(a).is_dir()]:
        for f in sorted(Path(d).glob("params_*.pkl")):
            o = f.with_name(f"{Path(d).name}_{int(f.stem[7:]) // 1000000}M.npz")
            if not o.exists(): subprocess.run([sys.executable, "tools/export_policy.py", f, f.parent / "config.json", o], check=True, stdout=subprocess.DEVNULL)
            if int(f.stem[7:]) > 5e6 and "120000000" not in f.stem: P.append(f"{o}:head=1:tap")
    D = {}
    for s in (1.0, -1.0):
        for p, r in exam(P, n, s).items(): D.setdefault(p, []).append(row(p, r))
    L = sorted(D.items(), key=lambda x: -np.mean([r["score"] for r in x[1]]))
    for p, r in L[:30]: print(f"{Path(p.split(':')[0]).stem:16s} mean {np.mean([x['score'] for x in r]):5.1f} | " + " | ".join(f"{x['score']:5.1f} tips {100*x['fall']:3.0f}% obeys {100*x['obey']:3.0f}% {x['fwd_mm']:4.0f} mm lift {x['lift']:4.1f}" for x in r))
    json.dump({p: r for p, r in L}, open("train/fetched/scan_%s.json" % "_".join(sorted({Path(p).parts[-3] for p in P})), "w"), default=float)
