"""Turn the trained walking policy into a small .npz the Pi can run with numpy alone.

    train/.venv/bin/python tools/export_policy.py                      # policies/walk_r4b/params.pkl -> policy.npz beside it
    train/.venv/bin/python tools/export_policy.py params.pkl config.json out.npz
"""
import json
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "policies" / "walk_r4b"
SRC, CFG, OUT = map(Path, sys.argv[1:4]) if len(sys.argv) > 3 else (D / "params.pkl", D / "config.json", D / "policy.npz")
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]

norm, actor, _ = pickle.load(open(SRC, "rb"))
full = json.loads(CFG.read_text())
cfg = full["env"]
m = mujoco.MjModel.from_xml_path(str(ROOT / "sim" / "biped_backlash.xml"))
jid = [m.joint(n).id for n in J]
lo, hi = m.jnt_range[jid].T
c, r = (lo + hi) / 2, (hi - lo) * cfg["soft_joint_pos_limit_factor"] / 2
out = {"mean": np.asarray(norm.mean["state"]), "std": np.asarray(norm.std["state"]),
       "default": m.keyframe("home").qpos[m.jnt_qposadr[jid]], "lo": c - r, "hi": c + r, "scale": np.array(cfg["action_scale"]),
       "dt": cfg["ctrl_dt"], "vmax": cfg["max_motor_velocity"], "vel_scale": cfg["dof_vel_scale"],
       "period": float(np.load(ROOT / "sim" / Path(cfg["gait_table"] or "gait_grid.npz").name)["period"])}
if full.get("symmetric"):
    out["sym"] = 1
if cfg.get("hist"):
    out["hist"], out["hist_every"] = cfg["hist"], cfg["hist_every"]
if cfg.get("feed"):
    g = np.load(ROOT / "sim" / Path(cfg["gait_table"]).name)
    out["feed"], out["feed_targets"], out["feed_vx"], out["feed_wz"] = cfg["feed"], g["targets"][:, 0], g["label_vel"][:, 0, 0, 0], g["label_vel"][0, 0, :, 2]
    if "gains" in g.files: out["feed_gains"] = g["gains"][:, 0]
if len(sys.argv) > 4:                      # heading hold: gain (1/s), see policy.Heading
    out["heading"] = float(sys.argv[4])
    out["tap"] = 0.9                       # a short key press is walked out to two steps
for k in range(4):
    h = actor["params"][f"hidden_{k}"]
    out[f"w{k}"], out[f"b{k}"] = np.asarray(h["kernel"]), np.asarray(h["bias"])
np.savez(OUT, **{k: np.asarray(v, np.float32) for k, v in out.items()})
print("wrote", OUT, OUT.stat().st_size // 1024, "kB")
