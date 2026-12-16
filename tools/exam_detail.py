"""Where a policy loses marks: the middle and spread of every kind of press.  exam_detail.py [--like] POLICY.npz[:opts] ..."""
import sys
import numpy as np
from robust_exam import exam, good
like = "--like" in sys.argv
if __name__ == "__main__":
    for p, R in exam([a for a in sys.argv[1:] if a[0] != "-"], 60, -1.0 if like else 1.0).items():
        print(p.split("/")[-1])
        for n in ("fwd", "tap", "back", "left", "right", "stand"):
            v = np.array([r[:3] for o in R for a, r in o["seg"] if a == n and r is not None]); none = sum(r is None for o in R for a, r in o["seg"] if a == n)
            q = np.percentile(v, [15, 50, 85], 0).round().astype(int)
            print(f"  {n:6s} good {np.mean([good(n, r) for r in v]):.2f} fell {none:2d} | ahead {q[:,0]} left {q[:,1]} turn {q[:,2]}")
