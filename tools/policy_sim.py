"""Run the numpy policy in the twin, as a check before the real Ted, with the kinds of error the real robot has.

    train/.venv/bin/python tools/policy_sim.py"""
import sys
from pathlib import Path

import mujoco
import numpy as np

from policy import Policy

ROOT = Path(__file__).resolve().parent.parent
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]


def run(cmds, seed=0, zero_err=0.0, imu_tilt=0.0, kp=1.0, force=None, delay=0, hz_drop=0.0, vnoise=0.0, quant=True, from_crouch=True, gyro_flip=None):
    """cmds: list of (seconds, (vx, 0, wz)). zero_err, imu_tilt in degrees (random direction). Returns (fell at s or None, info)."""
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(ROOT / "sim" / "biped_backlash.xml")); d = mujoco.MjData(m)
    m.opt.timestep = 0.002
    if kp != 1.0:
        m.actuator_gainprm[:, 0] *= kp; m.actuator_biasprm[:, 1] *= kp
    if force:
        m.actuator_forcerange[:] = [-force, force]
    P = Policy(ROOT / "policies" / "walk_r4b" / "policy.npz")
    mujoco.mj_resetDataKeyframe(m, d, 0)
    jid = [m.joint(n).id for n in J]; qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    bl = m.jnt_qposadr[[m.joint(n + "_backlash").id for n in J]]
    off = np.radians(zero_err) * rng.choice([-1, 1], 10) * rng.uniform(.5, 1, 10)
    th = rng.uniform(0, 2 * np.pi); tilt = np.radians(imu_tilt) * np.array([np.cos(th), np.sin(th)])
    d.ctrl[:] = P.default - off
    for _ in range(250):
        mujoco.mj_step(m, d)
    q_old = None; hist = []; t = 0.0; path = []; tmax = 0.0
    sens = lambda n: d.sensordata[m.sensor_adr[m.sensor(n).id]:][:3].copy()
    for secs, cmd in cmds:
        start = None
        for _ in range(int(secs / P.dt)):
            q = d.qpos[qa] + d.qpos[bl] + off
            if quant:
                q = np.round(q * 4096 / (2 * np.pi)) * 2 * np.pi / 4096
            qd = d.qvel[va] + rng.normal(0, 1, 10) * vnoise
            g = d.site("imu").xmat.reshape(3, 3).T @ [0, 0, -1.0]; g = g + [tilt[0], tilt[1], 0]
            if rng.random() >= hz_drop or q_old is None:
                tgt = P.step(sens("gyro"), g, np.array(cmd), q, qd).copy()
            hist = [tgt] + hist[:delay]; d.ctrl[:] = hist[-1] - off; q_old = q
            for _ in range(10):
                mujoco.mj_step(m, d)
            t += P.dt
            R = d.body("torso").xmat.reshape(3, 3); tmax = max(tmax, np.degrees(np.arccos(R[2, 2])))
            yaw = np.arctan2(R[1, 0], R[0, 0])
            if start is None:
                start = (d.qpos[:2].copy(), yaw, t); yl, ya = yaw, 0.0
            ya += (yaw - yl + np.pi) % (2 * np.pi) - np.pi; yl = yaw
            if R[2, 2] < np.cos(np.radians(45)) or d.qpos[2] < 0.10:
                return t, f"fell at {t:.1f}s"
        dt = t - start[2]
        path.append(f"dist {np.linalg.norm(d.qpos[:2] - start[0]) / dt:.3f} m/s turn {ya / dt:+.2f}")
    return None, f"max tilt {tmax:.0f} | " + " | ".join(path)


if __name__ == "__main__":
    ROUTE = [(1, (0, 0, 0)), (4, (.10, 0, 0)), (3, (0, 0, .8)), (3, (-.08, 0, 0)), (2, (0, 0, 0))]
    print("clean route:", run(ROUTE)[1])
    STAND, WALK = [(8, (0, 0, 0))], [(2, (0, 0, 0)), (8, (.08, 0, 0))]
    tests = [("clean", {}), ("zeros off by 3 deg", dict(zero_err=3)), ("zeros off by 6 deg", dict(zero_err=6)), ("zeros off by 10 deg", dict(zero_err=10)),
             ("IMU tilted 3 deg", dict(imu_tilt=3)), ("IMU tilted 6 deg", dict(imu_tilt=6)), ("motors 1.5 N m", dict(force=1.5)), ("motors 0.8 N m", dict(force=.8)),
             ("softer servos x0.6", dict(kp=.6)), ("40 ms delay", dict(delay=2)), ("60 ms delay", dict(delay=3)),
             ("like Ted: zeros 4, IMU 3, 1.5 N m, 20 ms, noise", dict(zero_err=4, imu_tilt=3, force=1.5, delay=1, vnoise=.5, kp=.8))]
    n = 10
    for name, kw in tests:
        r = [sum(run(c, s, **kw)[0] is None for s in range(n)) for c in (STAND, WALK)]
        print(f"{name:52s} stands {r[0]}/{n}   walks {r[1]}/{n}", flush=True)
