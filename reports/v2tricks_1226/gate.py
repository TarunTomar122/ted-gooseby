"""Tricks on 48 randomised V2 bodies (train/ted2/exam.py body(): fitted to the real walks). python gate.py a.npz b.npz ...   Falls plain / with shoves, slip, sole lift, how much of the move really happens."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/train/ted2")
import exam as X, numpy as np, multiprocessing as mp
def one(a):
    path, seed, push = a; P = X.load_policy(path); tw = X.make(P, seed); P.reset(P.default); g = np.random.default_rng(seed + 5); L = []; xy0 = tw.xy(); y0 = tw.yaw(); n = min(len(P.table) + 100, 900)
    for k in range(n):
        if push and k % 100 == 80:
            th = g.uniform(0, 6.28); tw.set_push(push * np.array([np.cos(th), np.sin(th)]))
        o = tw.observe(); i = min(P.i, len(P.table) - 1); t = P.step(o["gyro"], o["grav"], (0, 0, 0), o["q"], o["qd"]); out = tw.step(t); up = tw.d.xmat[tw.torso].reshape(3, 3)[2]
        L.append(np.r_[np.degrees(up[:2]), np.degrees(P.plan_up[i][:2]), tw.clearance() * 1000, np.abs(out[:10]).max(), out[12:14] * 100])
        if not tw.upright(): return [1, k * .02] + [np.nan] * 7
    L = np.array(L); e = L[60:, :2] - L[60:, 2:4]; e -= e.mean(0)
    return [0, 0, np.abs(e[:, 0]).max(), np.abs(e[:, 1]).max(), np.percentile(L[60:, 4:6], 98), np.percentile(L[:, 6], 99), np.linalg.norm(tw.xy() - xy0) * 1000, abs(np.degrees(tw.yaw() - y0)), np.percentile(L[:, 7:9], 98)]
if __name__ == "__main__":
    with mp.get_context("spawn").Pool(10) as p:
        for f in sys.argv[1:]:
            for push in (0., .25, .4):
                r = np.array(p.map(one, [(f, s, push) for s in range(48)], chunksize=3), float); ok = r[r[:, 0] == 0]
                print(f"{f.split('/')[-1]:14s} shove {push:.2f} Ns: falls {int(r[:,0].sum())}/48 | tilt error fwd/side {np.median(ok[:,2]):.1f}/{np.median(ok[:,3]):.1f} deg, sole lift {np.median(ok[:,4]):.1f} (worst {ok[:,4].max():.1f}) mm, torque {np.median(ok[:,5]):.2f}, moved {np.median(ok[:,6]):.0f} (worst {ok[:,6].max():.0f}) mm, turned {np.median(ok[:,7]):.1f} deg", flush=True)
