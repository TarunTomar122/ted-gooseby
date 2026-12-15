"""Turn the trained walking policy into a small .npz the Pi can run with numpy alone.

    train/.venv/bin/python tools/export_policy.py      # policies/walk_r4b/params.pkl -> policies/walk_r4b/policy.npz
"""
import json
import pickle
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "policies" / "walk_r4b"
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]

norm, actor, _ = pickle.load(open(D / "params.pkl", "rb"))
cfg = json.loads((D / "config.json").read_text())["env"]
m = mujoco.MjModel.from_xml_path(str(ROOT / "sim" / "biped_backlash.xml"))
jid = [m.joint(n).id for n in J]
lo, hi = m.jnt_range[jid].T
c, r = (lo + hi) / 2, (hi - lo) * cfg["soft_joint_pos_limit_factor"] / 2
out = {"mean": np.asarray(norm.mean["state"]), "std": np.asarray(norm.std["state"]),
       "default": m.keyframe("home").qpos[m.jnt_qposadr[jid]], "lo": c - r, "hi": c + r, "scale": np.array(cfg["action_scale"]),
       "dt": cfg["ctrl_dt"], "vmax": cfg["max_motor_velocity"], "vel_scale": cfg["dof_vel_scale"],
       "period": float(np.load(ROOT / cfg["gait_table"])["period"])}
for k in range(4):
    h = actor["params"][f"hidden_{k}"]
    out[f"w{k}"], out[f"b{k}"] = np.asarray(h["kernel"]), np.asarray(h["bias"])
np.savez(D / "policy.npz", **{k: np.asarray(v, np.float32) for k, v in out.items()})
print("wrote", D / "policy.npz", (D / "policy.npz").stat().st_size // 1024, "kB")
