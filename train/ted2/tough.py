"""Stress exam: python tough.py policy.npz [T] [n].  Forward walking on Teds that are worse than the fitted ones."""
import sys, exam as X, numpy as np, multiprocessing as mp
CASES = {"twist +.04 Nm": dict(twist=.04), "twist +.08 Nm": dict(twist=.08), "slippery .22": dict(fric=.22), "grippy .8": dict(fric=.8), "weak motors x.75": dict(force=np.full(2, .78), kp=np.full(2, .85)), "slow reply +15 ms": dict(lag_ms=28.), "uneven grip 1:2": dict(ratio=2.), "heavy head +20 mm": dict(com=np.array([0., 0, 12.])), "weight 12 mm forward": dict(com=np.array([12., 0, -20.])), "weight 12 mm back": dict(com=np.array([-12., 0, -20.])),
         "one hip roll 4 deg off": dict(zero=np.array([0, 4., 0, 0, 0, 0, 0, 0, 0, 0])), "one hip yaw 4 deg off": dict(zero=np.array([4., 0, 0, 0, 0, 0, 0, 0, 0, 0])), "speed reading 2 ticks late": dict(qdlag=2), "tilt sensor 40 ms late": dict(imulag=2), "misses 1 tick in 12": dict(skip=.08), "half carried by the string": dict(grav=.5)}
if __name__ == "__main__":
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16; T = float(sys.argv[2]) if len(sys.argv) > 2 and float(sys.argv[2]) > 0 else None
    with mp.get_context("spawn").Pool(10) as pool:
        for k, t in CASES.items():
            J = [(sys.argv[1], "forward", s, T, 0., t) for s in range(n)]; r = pool.map(X.run, J, chunksize=2); ok = [x for x in r if not x["fall"]]
            print(f"{k:28s} falls {n-len(ok):2d}/{n}" + ("" if not ok else f"  speed {100*np.median([x['v'] for x in ok]):4.1f} cm/s, heading off {np.median([x['herr'] for x in ok]):5.1f} (90%: {np.percentile([x['herr'] for x in ok],90):.0f}) deg, lift {np.median([x['liftL'] for x in ok]):.0f}/{np.median([x['liftR'] for x in ok]):.0f} mm, lean {np.median([x['lean'] for x in ok]):.1f}, knee {np.median([x['knee'] for x in ok]):.2f}"), flush=True)
