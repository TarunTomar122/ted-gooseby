"""params .pkl -> policy.npz for tools/v2_rl.py. python export.py p_0100000k.pkl out.npz [T]"""
import pickle, sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
D = dict(A0=.45)
def export(src, dst, T=.55, scale=.5):
    import json, env
    n, p, *_ = pickle.load(open(src, "rb")); L = p["params"]; k = sorted(L, key=lambda s: int(s.split("_")[1])); out = {}
    for i, h in enumerate(k): out[f"w{i}"] = np.asarray(L[h]["kernel"], np.float32); out[f"b{i}"] = np.asarray(L[h]["bias"], np.float32)
    LO = np.radians([-20, -22, -100, -10, -55] * 2); HI = np.radians([20, 22, 15, 85, 57.5] * 2)
    np.savez(dst, kind="v2_rl_v1", layers=len(k), mean=np.asarray(n.mean["state"], np.float32), std=np.asarray(n.std["state"], np.float32), default=np.array([0, 0, -.45, .9, -.45] * 2), scale=scale * np.array([.3, .36, .6, .9, .6] * 2), gait=json.dumps(env.GAIT),
             lo=LO, hi=HI, dt=.02, slew=5.2 * .02, T=T, **out)
def export_getup(src, dst, slew=5.2, duration=7.):
    n, p, *_ = pickle.load(open(src, "rb")); L = p["params"]; k = sorted(L, key=lambda s: int(s.split("_")[1])); out = {}
    for i, h in enumerate(k): out[f"w{i}"] = np.asarray(L[h]["kernel"], np.float32); out[f"b{i}"] = np.asarray(L[h]["bias"], np.float32)
    LO = np.radians([-20, -22, -100, -10, -55] * 2); HI = np.radians([20, 22, 15, 85, 57.5] * 2)
    np.savez(dst, kind="v2_getup_v1", layers=len(k), mean=np.asarray(n.mean["state"], np.float32), std=np.asarray(n.std["state"], np.float32), default=np.array([0, 0, -.45, .9, -.45] * 2), scale=np.array([.35, .39, 1.3, 1.07, 1.45] * 2), lo=LO, hi=HI, slew=slew * .02, duration=duration, **out)
def export_track(src, dst, slew=5.2):
    import getup_track as K
    e = K.Track(); n, p, *_ = pickle.load(open(src, "rb")); L = p["params"]; k = sorted(L, key=lambda s: int(s.split("_")[1])); out = {}
    for i, h in enumerate(k): out[f"w{i}"] = np.asarray(L[h]["kernel"], np.float32); out[f"b{i}"] = np.asarray(L[h]["bias"], np.float32)
    np.savez(dst, kind="v2_getup_v2", layers=len(k), mean=np.asarray(n.mean["state"], np.float32), std=np.asarray(n.std["state"], np.float32), default=np.array([0, 0, -.45, .9, -.45] * 2), scale=np.array([.2, .25, .4, .4, .4] * 2), lo=np.radians([-20, -22, -100, -10, -55] * 2), hi=np.radians([20, 22, 15, 85, 57.5] * 2), slew=slew * .02,
             duration=(K.LEAD + e.T) * .02, rt=np.asarray(e.rt), ru=np.asarray(e.ru), rn=np.asarray(e.rn), first=np.asarray(e.first), lead=K.LEAD, look=K.LOOK, **out)
if __name__ == "__main__": export(sys.argv[1], sys.argv[2], *(float(x) for x in sys.argv[3:4]))
