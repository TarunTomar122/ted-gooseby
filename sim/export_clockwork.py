"""Save the searched steps (gait_search.py) as walking styles that need no network: policies/clock_*/policy.npz.

    ../.venv/bin/python export_clockwork.py DIR PREFIX"""
import json, sys
from pathlib import Path
import mujoco
import numpy as np
from gait_search import J, NAMES, XML, targets

D, PRE = Path(sys.argv[1]), sys.argv[2]
X = {k: np.load(D / f"{PRE}_{k}.npz") for k in ("step", "fwd", "back", "turn")}
m = mujoco.MjModel.from_xml_path(str(XML)); jid = [m.joint(n).id for n in J]; lo, hi = m.jnt_range[jid].T * .95
ph = np.arange(64) / 64; tab = {k: targets(v["x"], ph) for k, v in X.items()}
xr = X["turn"]["x"].copy(); xr[NAMES.index("yaw")] *= -1; tab["right"] = targets(xr, ph)
sys.path.insert(0, str(XML.parent.parent / "tools"))
for name, cells, info in (("clock_march", ("step",) * 4, dict(title="Clockwork march", note="No AI and no balancing: the same step over and over, on the spot. The simplest test of foot lifting.", vx=.08, back=-.06, wz=.6)),
                          ("clock_walk", ("fwd", "back", "turn", "right"), dict(title="Clockwork walk", note="No AI and no balancing: a fixed walk found by trial in simulation.", vx=.08, back=-.06, wz=.6))):
    o = XML.parent.parent / "policies" / name; o.mkdir(exist_ok=True)
    np.savez(o / "policy.npz", clock=np.stack([tab[c] for c in cells]).astype(np.float32), default=m.keyframe("home").qpos[m.jnt_qposadr[jid]].astype(np.float32),
             lo=lo.astype(np.float32), hi=hi.astype(np.float32), dt=np.float32(.02), period=np.float32(X["step"]["T"]), vmax=np.float32(5.2))
    (o / "info.json").write_text(json.dumps({"order": 80, **info}, indent=1)); print("wrote", o)
