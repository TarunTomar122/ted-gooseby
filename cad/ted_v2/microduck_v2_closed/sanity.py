"""Short sanity check of the V2 twin next to the current twin (sim/biped.xml). No training.
Each model: home keyframe, servos held at the home angles, 5 s of simulation. Reports whether it stays up, drift and
tilt, mass, CoM height, stance width, sole sizes, the support polygon (convex hull of both soles) and how far the CoM
projection sits inside it. Writes sanity.json.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = {"current": REPO / "sim" / "biped.xml", "current_backlash": REPO / "sim" / "biped_backlash.xml",
          "v2_open": HERE.parent / "microduck_v2" / "sim" / "biped.xml",
          "v2_closed": HERE / "sim" / "biped.xml", "v2_closed_backlash": HERE / "sim" / "biped_backlash.xml"}


def sole_points(m, d, side, flat_only=False):
    """Plan-view points of the sole collision shapes. flat_only: only shapes whose bottom is within 0.5 mm of the
    lowest one (on a rocker sole the lifted toe and heel do not touch flat ground)."""
    pts, low = [], []
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name != f"{side}_foot" or m.geom_contype[g] != 3:
            continue
        R, p, sz = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    pts.append(p + R @ np.array([sx * sz[0], sy * sz[1], -sz[2]]))
                    low.append(pts[-1][2])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ax = R[:, 2] * sz[1]
            for e in (p - ax, p + ax):
                for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    pts.append(e + sz[0] * np.array([np.cos(t), np.sin(t), 0]))
                    low.append(e[2] - sz[0])
    pts, low = np.array(pts), np.array(low)
    if flat_only:
        pts = pts[low < low.min() + 0.5e-3]
    return pts[:, :2]


def margin(hull_pts, c):
    h = ConvexHull(hull_pts)
    # signed distance of c to each edge line (positive inside)
    eq = h.equations  # a x + b y + c <= 0 inside
    return float(-(eq[:, :2] @ c + eq[:, 2]).max()), h


def run(name, path):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    q0 = d.qpos.copy()
    jq = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in range(m.nu)]
    d.ctrl[:] = q0[jq]
    com0 = d.subtree_com[1].copy()
    L, R = sole_points(m, d, "l"), sole_points(m, d, "r")
    both = np.vstack([L, R])
    mg, hull = margin(both, com0[:2])
    mg_flat, hull_flat = margin(np.vstack([sole_points(m, d, "l", True), sole_points(m, d, "r", True)]), com0[:2])
    stance = abs(d.site("l_foot_site").xpos[1] - d.site("r_foot_site").xpos[1])
    inner = L[:, 1].min() - R[:, 1].max()
    lat_margin = min(L[:, 1].max() - com0[1], com0[1] - R[:, 1].min())
    fa = (min(both[:, 0].max(), 1) - com0[0], com0[0] - both[:, 0].min())
    zs, tilt = [], []
    for _ in range(int(5.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    up = d.xmat[1].reshape(3, 3)[:, 2]
    out = dict(
        mass_kg=round(float(m.body_subtreemass[1]), 4),
        com_home_mm=(com0 * 1000).round(1).tolist(),
        com_height_mm=round(com0[2] * 1000, 1),
        stance_width_mm=round(stance * 1000, 1),
        sole_length_mm=round(float(L[:, 0].max() - L[:, 0].min()) * 1000, 1),
        sole_width_mm=round(float(L[:, 1].max() - L[:, 1].min()) * 1000, 1),
        inner_sole_gap_mm=round(float(inner) * 1000, 1),
        support_polygon_area_cm2=round(hull.volume * 1e4, 1),
        support_polygon_width_mm=round(float(both[:, 1].max() - both[:, 1].min()) * 1000, 1),
        com_margin_to_polygon_edge_mm=round(mg * 1000, 1),
        flat_contact_area_cm2=round(hull_flat.volume * 1e4, 1), com_margin_flat_contact_mm=round(mg_flat * 1000, 1),
        com_lateral_margin_mm=round(lat_margin * 1000, 1),
        com_ahead_of_heel_mm=round(fa[1] * 1000, 1), com_behind_toe_mm=round(float(both[:, 0].max() - com0[0]) * 1000, 1),
        sole_centre_ahead_of_com_mm=round(float((L[:, 0].max() + L[:, 0].min()) / 2 - com0[0]) * 1000, 1),
        hip_pitch_height_home_mm=round(float(d.xanchor[m.joint("l_hip_pitch").id][2]) * 1000, 1) if False else None,
        stood_5s=bool(up[2] > 0.95 and d.qpos[2] > 0.5 * q0[2]),
        torso_drop_mm=round((q0[2] - d.qpos[2]) * 1000, 2),
        torso_drift_xy_mm=round(float(np.linalg.norm(d.qpos[:2] - q0[:2])) * 1000, 2),
        torso_tilt_deg=round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 2),
    )
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    out["hip_pitch_height_home_mm"] = round(float(d.xanchor[m.joint("l_hip_pitch").id][2]) * 1000, 1)
    out["hip_yaw_spacing_mm"] = round(float(abs(d.xanchor[m.joint("l_hip_yaw").id][1] - d.xanchor[m.joint("r_hip_yaw").id][1])) * 1000, 1)
    out["leg_mass_g_each"] = round(sum(m.body_subtreemass[m.body("l_hip_yaw_link").id] for _ in [0]) * 1000, 1)
    out["foot_mass_g_each"] = round(float(m.body_mass[m.body("l_foot").id]) * 1000, 1)
    out["shin_mass_g_each"] = round(float(m.body_mass[m.body("l_shin").id]) * 1000, 1)
    return out


if __name__ == "__main__":
    res = {k: run(k, p) for k, p in MODELS.items()}
    for k, v in res.items():
        print(k, json.dumps(v))
    (HERE / "sanity.json").write_text(json.dumps(res, indent=1) + "\n")
