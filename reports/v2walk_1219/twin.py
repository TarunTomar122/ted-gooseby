"""Ted twin for V1 and closed V2, the same for both (v2walk_1219). Simulation only.

    tw = Twin("v2", "backlash"); tw.reset(body(rng, 1.0), seed)
    o = tw.observe()                 # what the robot senses: gyro, gravity, q, qd (with its body's errors)
    info = tw.step(targets10)        # one 20 ms control tick through the servo model
    tw.clearance(), tw.yaw(), tw.xy(), tw.upright()

Model files: V2 = cad/ted_v2/microduck_v2_closed/sim/biped(_backlash).xml (one box per sole since 19 Dec),
V1 = sim/biped(_backlash).xml. Variants: plain, backlash, weak (= backlash + strength x0.8 + 50 ms lag + accel x0.8).

Solver: 10 iterations / 10 line-search iterations, forced here for both bodies so the comparison is fair. The report asked
for 4:8, but at 4:8 randomised bodies (joint zeros +-3 deg make the legs fight through the floor) crept up to 44 mm in
10 s standing; from 6 iterations up the worst of 40 bodies is 2.1 mm, at the same cost (creep.py, creep.json).

Servo: servo.c (grain.cc's profile: a target that accelerates at `acc` rad/s^2 up to `vmax`, behind a `lag`), MuJoCo
position actuator behind it. Nominal values are the fit2 fit to the real Ted's STS3215 C001 servos at 7.4 V
(night_1218 fit2 profiles 0-3: kp x1.6 of the XML's 17, force 2.28 N*m, armature x0.29, frictionloss x~1.4, accel
40.5-40.8 rad/s^2, vmax 4.5 rad/s, lag ~30 ms + 1 tick sensor lag; docs/build-log.md: "about 36 ms late, about
41 rad/s^2"). The servos are unchanged on V2, so the same values carry over (a reasoned guess, not a measurement).
"""
import copy
import ctypes as ct
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIRS = {"v2": ROOT / "cad/ted_v2/microduck_v2_closed/sim", "v1": ROOT / "sim"}
JOINTS = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
MIRROR_IDX = np.array([5, 6, 7, 8, 9, 0, 1, 2, 3, 4])
MIRROR_SGN = np.array([-1, -1, 1, 1, 1] * 2, float)        # yaw and roll flip sign under the left/right mirror
DT, NSUB = 0.02, 10
KP_XML = 17.0
SERVO = dict(kp=1.6, force=2.28, arm=0.29, floss=1.4, damp=1.0, acc=41.0, vmax=4.5, lag_ms=36.0)   # fit2 (V1 real Ted)
import os as _os
if _os.environ.get("TW_FORCE"):                     # design-cause experiment only: other servo torque limits
    SERVO["force"] = float(_os.environ["TW_FORCE"])
if _os.environ.get("TW_ACC"):                       # design-cause experiment only: servo acceleration ramp x this (Acc register lever)
    SERVO["acc"] = 41.0 * float(_os.environ["TW_ACC"])
# 19 Dec round 2: V2 has zero pins on all joints, so calibration error is about +-1 deg (ZERO_DEG = 1 main case, 3 = stress).
ZERO_DEG = float(_os.environ.get("TW_ZERO", "1.0"))
# V2 soles are TPU. Sliding grip: printed TPU 95A dry sliding mu 0.50 +- 0.01 (MDPI Technologies 14:536, 2026) to a vendor's
# 0.70-0.80 on hard floors (QIDI print-lab note): V2 nominal 0.65, range 0.45-0.85 (1.3x the V1-fitted 0.3-0.65 grip).
# Torsional grip on (condim 4): mu_t = 2/3 * mu * r for a 5 mm contact patch per contact point. V1 keeps its fitted grip.
SOLE = _os.environ.get("TW_SOLE", "tpu")
# Real Ted calibrates the gyro at boot (tools/duck_heading.py; BNO085 calibrated gyro). Model: a 2 s still average at 50 Hz with
# 0.03 rad/s noise leaves a bias of N(0, 0.03/sqrt(100)) = N(0, 0.003) rad/s. TW_GYROCAL=0 gives the raw +-0.01 rad/s bias (stress).
GYROCAL = _os.environ.get("TW_GYROCAL", "1") == "1"
_LIB = ct.CDLL(str(HERE / "servo.dylib"))
_LIB.tick.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 6
_LIB.tick.restype = None
_CACHE = {}


def mirror_q(q):
    """Left/right mirror of a 10-joint vector (targets, angles, offsets)."""
    return np.asarray(q)[..., MIRROR_IDX] * MIRROR_SGN


def nominal():
    return dict(fric=0.5, ratio=1.0, kp=np.ones(2), force=np.ones(2), strength=1.0, damp=1.0, arm=1.0, floss=1.0,
                lag_ms=SERVO["lag_ms"], obs_lag=1, acc=np.full(10, SERVO["acc"]), vmax=SERVO["vmax"], zero=np.zeros(10),
                imu=np.zeros(2), gyro_bias=np.zeros(3), backlash=1.0, com=np.zeros(3), cant=np.zeros(2), mass=1.0, noise=1.0)


def body(rng, s=1.0):
    """A random Ted, ranges from 'Ted V2 walking before printing.md' (randomisation table). s scales the spread (0 = nominal)."""
    u = rng.uniform
    b = nominal()
    lu = lambda lo, hi: float(np.exp(u(np.log(lo), np.log(hi))))
    b["fric"] = float(np.clip(0.5 + s * (lu(0.3, 0.65) - 0.5), 0.3, 0.8))
    b["ratio"] = float(np.exp(s * u(np.log(0.6), np.log(1.67))))
    b["kp"] = 1 + s * u(-0.1, 0.1, 2); b["force"] = 1 + s * u(-0.1, 0.1, 2)
    b["strength"] = float(1 - s * u(0, 0.2))
    b["damp"], b["arm"], b["floss"] = (float(1 + s * u(-0.2, 0.2)) for _ in range(3))
    b["lag_ms"] = float(np.clip(SERVO["lag_ms"] + s * u(-15, 15), 16, 60))
    b["obs_lag"] = int(rng.integers(0, 2)) if s > 0 else 1
    if rng.random() < 0.25 * s:                     # about 1 episode in 4: uneven servo accelerations
        b["acc"] = SERVO["acc"] * u(0.6, 1.2, 10)
    b["vmax"] = float(SERVO["vmax"] + s * u(-0.3, 0.7))
    b["zero"] = s * u(-ZERO_DEG, ZERO_DEG, 10)
    b["imu"] = s * u(-1.5, 1.5, 2)
    b["gyro_bias"] = s * u(-0.01, 0.01, 3)
    b["backlash"] = float(1 + s * u(-0.5, 1.0)) if s > 0 else 1.0      # x the XML's +-0.5 deg: 0.25..1 deg
    b["com"] = s * np.array([u(-15, 15), u(-8, 8), u(-5, 5)])
    shared = u(-4, 4)
    b["cant"] = s * (shared + u(-2, 2, 2))
    b["mass"] = float(1 + s * u(-0.05, 0.1))
    return b


def mirror_body(b):
    """The same Ted seen in a mirror: every one-sided error moves to the other side."""
    m = dict(b)
    m["ratio"] = 1.0 / b["ratio"]
    m["kp"] = np.asarray(b["kp"])[::-1].copy(); m["force"] = np.asarray(b["force"])[::-1].copy()
    m["acc"] = np.asarray(b["acc"])[MIRROR_IDX].copy()
    m["zero"] = mirror_q(b["zero"])
    m["imu"] = np.array([-b["imu"][0], b["imu"][1]])            # roll bias flips, pitch bias stays
    m["gyro_bias"] = np.array([-b["gyro_bias"][0], b["gyro_bias"][1], -b["gyro_bias"][2]])
    m["com"] = np.array([b["com"][0], -b["com"][1], b["com"][2]])
    m["cant"] = -np.asarray(b["cant"])[::-1]
    return m


def weak(b):
    """The weak-servo twin: strength x0.8, 50 ms lag, acceleration x0.8 (battery sag / warm servo)."""
    w = dict(b); w["strength"] = b["strength"] * 0.8; w["lag_ms"] = max(b["lag_ms"], 50.0); w["acc"] = np.asarray(b["acc"]) * 0.8
    return w


def _rot(rx, ry):
    cx, sx, cy, sy = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    return np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


def base_model(model, xml):
    key = (model, xml)
    if key not in _CACHE:
        m = mj.MjModel.from_xml_path(str(DIRS[model] / xml))
        m.opt.iterations, m.opt.ls_iterations = 10, 10
        assert m.nu == 10 and abs(m.opt.timestep - 0.002) < 1e-9
        _CACHE[key] = m
    return _CACHE[key]


class Twin:
    def __init__(self, model="v2", variant="plain"):
        self.model_name, self.variant = model, variant
        self.xml = "biped.xml" if variant == "plain" else "biped_backlash.xml"
        m0 = base_model(model, self.xml)
        self.act_j = np.array([m0.actuator_trnid[i, 0] for i in range(m0.nu)])
        assert [m0.joint(j).name for j in self.act_j] == JOINTS
        self.qa, self.va = m0.jnt_qposadr[self.act_j], m0.jnt_dofadr[self.act_j]
        self.bl = None
        if variant != "plain":
            bj = [m0.joint(n + "_backlash").id for n in JOINTS]
            self.bl_j = np.array(bj); self.bl = m0.jnt_qposadr[bj]
        self.feet = np.array([m0.geom("l_foot_col").id, m0.geom("r_foot_col").id])
        self.floor = m0.geom("floor").id
        self.torso = m0.body("torso").id
        self.imu = m0.site("imu").id
        self.gyro_adr = m0.sensor_adr[m0.sensor("gyro").id]
        self.lo, self.hi = m0.jnt_range[self.act_j, 0].copy(), m0.jnt_range[self.act_j, 1].copy()
        mh = mj.MjData(m0); mj.mj_resetDataKeyframe(m0, mh, 0)
        self.home = mh.qpos[self.qa].copy()
        self.mass = float(m0.body_subtreemass[1])
        self.out = np.zeros(26)
        self.gids = np.array([self.feet[0], self.feet[1], self.floor], np.int32)

    # ------------------------------------------------------------------ episode set-up
    def reset(self, b=None, seed=0, settle=0.3, q0=None):
        b = nominal() if b is None else b
        if self.variant == "weak":
            b = weak(b)
        self.b = b
        m0 = base_model(self.model_name, self.xml)
        m = self.m = copy.copy(m0)
        va = self.va
        kp = KP_XML * SERVO["kp"] * np.repeat(b["kp"], 5) * (1 + 0.5 * (b["strength"] - 1))
        m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp
        f = SERVO["force"] * np.repeat(b["force"], 5) * b["strength"]
        m.actuator_forcerange[:] = np.c_[-f, f]
        m.dof_armature[va] = m0.dof_armature[va] * SERVO["arm"] * b["arm"]
        m.dof_damping[va] = m0.dof_damping[va] * SERVO["damp"] * b["damp"]
        m.dof_frictionloss[va] = m0.dof_frictionloss[va] * SERVO["floss"] * b["floss"]
        if self.bl is not None:
            m.jnt_range[self.bl_j] = m0.jnt_range[self.bl_j] * b["backlash"]
        m.geom_friction[self.floor, 0] = 0.01                           # MuJoCo takes the larger of the pair
        r = b["ratio"]
        fr = b["fric"]
        if SOLE == "tpu" and self.model_name.startswith("v2"):
            fr = float(np.clip(1.3 * fr, 0.45, 0.85))
            m.geom_condim[self.feet] = 4
        m.geom_friction[self.feet[0], 0] = fr * 2 / (1 + r)              # mean grip = fric, left/right ratio r
        m.geom_friction[self.feet[1], 0] = fr * 2 * r / (1 + r)
        if SOLE == "tpu" and self.model_name.startswith("v2"):
            m.geom_friction[self.feet, 1] = 2 / 3 * m.geom_friction[self.feet, 0] * 0.005
            m.geom_friction[self.floor, 1] = 0.0
        m.body_mass[:] = m0.body_mass * b["mass"]; m.body_inertia[:] = m0.body_inertia * b["mass"]
        m.body_ipos[self.torso] = m0.body_ipos[self.torso] + np.asarray(b["com"]) / 1000
        for i, g in enumerate(self.feet):                               # sole tilt about the walking direction (x)
            a = np.radians(b["cant"][i])
            if a:
                qr = np.array([np.cos(a / 2), np.sin(a / 2), 0, 0]); qn = np.zeros(4)
                mj.mju_mulQuat(qn, qr, m0.geom_quat[g]); m.geom_quat[g] = qn
                v = np.zeros(3); mj.mju_rotVecQuat(v, m0.geom_pos[g], qr); m.geom_pos[g] = v
        self.d = d = mj.MjData(m)
        self.S = _rot(*np.radians(b["imu"]))
        self.zero = np.radians(b["zero"])
        self.rng = np.random.default_rng(seed)
        self.gcal = (self.b["gyro_bias"] + self.b["noise"] * self.rng.normal(0, 0.003, 3)) if GYROCAL else np.zeros(3)
        mj.mj_resetDataKeyframe(m, d, 0)
        q0 = self.home if q0 is None else np.asarray(q0, float)
        d.qpos[self.qa] = q0
        mj.mj_forward(m, d)
        # turn the whole robot so the left sole is level (a pose with torso lean must not start on its heels or toes)
        Rf = d.geom_xmat[self.feet[0]].reshape(3, 3); z = Rf[:, 2]
        ax = np.cross(z, [0, 0, 1.0]); s_ = np.linalg.norm(ax)
        if s_ > 1e-9:
            ang = np.arctan2(s_, z[2]); qr = np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax / s_]; qn = np.zeros(4)
            mj.mju_mulQuat(qn, qr, d.qpos[3:7].copy()); d.qpos[3:7] = qn / np.linalg.norm(qn)
            mj.mj_forward(m, d)
        lift = min(self.clearance())                                     # rest the lowest sole on the floor
        d.qpos[2] -= lift - 0.0002
        hold = q0 - self.zero                                            # the servo holds what it believes is q0
        d.ctrl[:] = hold
        for _ in range(int(settle / m.opt.timestep)):
            mj.mj_step(m, d)
        self.sp = np.ascontiguousarray(hold, np.float64); self.sv = np.zeros(10)
        self.acc = np.ascontiguousarray(b["acc"], np.float64)
        self.vmax = np.ascontiguousarray(np.full(10, b["vmax"]), np.float64)
        n = int(round(b["lag_ms"] / 2)); self.lag_ticks, self.offset = divmod(n, NSUB)
        self.queue = [hold.copy()] * (self.lag_ticks + 1)
        self.prev = hold.copy()
        self.push = None
        self.senses = []
        self.k = 0
        return self

    # ------------------------------------------------------------------ sensing
    def _sense(self):
        d = self.d
        R = d.site_xmat[self.imu].reshape(3, 3)
        nz = self.b["noise"]
        grav = self.S @ (R.T @ np.array([0, 0, -1.0])) + nz * self.rng.normal(0, 0.004, 3)
        gyro = self.S @ d.sensordata[self.gyro_adr:self.gyro_adr + 3] + self.b["gyro_bias"] - self.gcal + nz * self.rng.normal(0, 0.03, 3)
        q = d.qpos[self.qa] + self.zero
        if self.bl is not None:
            q = q + d.qpos[self.bl]
        qd = d.qvel[self.va] + nz * self.rng.normal(0, 0.05, 10)
        return dict(gyro=gyro, grav=grav, q=q, qd=qd)

    def observe(self):
        s = self._sense(); self.senses.append(s)
        lag = self.b["obs_lag"]
        imu = self.senses[max(0, len(self.senses) - 1 - lag)]
        if len(self.senses) > 4:
            self.senses.pop(0)
        return dict(gyro=imu["gyro"], grav=imu["grav"], q=s["q"], qd=s["qd"])

    # ------------------------------------------------------------------ acting
    def set_push(self, impulse_xy, dur=0.1):
        """Push the torso: an impulse (N*s, world xy) spread over dur seconds from now."""
        self.push = (np.asarray(impulse_xy, float) / dur, int(round(dur / DT)))

    def step(self, target):
        """One control tick. target = the 10 joint angles the policy asks for (what it believes, i.e. with its zero error)."""
        goal = np.clip(np.asarray(target, float), self.lo, self.hi) - self.zero
        self.queue.append(goal); goal = self.queue.pop(0)
        goal = np.ascontiguousarray(goal, np.float64)
        d = self.d
        d.xfrc_applied[self.torso, :] = 0
        d.xfrc_applied[self.torso, 5] = getattr(self, "twist", 0.0)         # steady yaw torque (N m), 26 Dec: a side load that turns him
        if self.push is not None:
            F, n = self.push
            d.xfrc_applied[self.torso, :2] = F
            self.push = (F, n - 1) if n > 1 else None
        _LIB.tick(self.m._address, d._address, self.prev.ctypes.data, goal.ctypes.data, self.offset, NSUB,
                  self.sp.ctypes.data, self.sv.ctypes.data, self.acc.ctypes.data, self.vmax.ctypes.data,
                  self.gids.ctypes.data, self.out.ctypes.data)
        self.prev = goal
        self.k += 1
        return self.out.copy()

    # ------------------------------------------------------------------ truth (rewards, metrics)
    def clearance(self):
        """Lowest point of each sole above the floor (m). Works for box and mesh soles."""
        m, d, out = self.m, self.d, []
        for g in self.feet:
            R = d.geom_xmat[g].reshape(3, 3); p = d.geom_xpos[g]
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
                sz = m.geom_size[g]
                out.append(p[2] - np.abs(R[2]) @ sz)
            else:
                mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                out.append(p[2] + (v @ R[2]).min())
        return np.array(out)

    def yaw(self):
        R = self.d.xmat[self.torso].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def xy(self):
        return self.d.qpos[:2].copy()

    def up(self):
        return float(self.d.xmat[self.torso][8])

    def upright(self):
        return self.up() > 0.75 and np.isfinite(self.d.qpos).all() and self.d.qpos[2] > 0.08

    def body_vel(self):
        """Torso linear velocity in the heading frame (forward, left), m/s."""
        th = self.yaw(); v = self.d.qvel[:2]
        return np.array([np.cos(th) * v[0] + np.sin(th) * v[1], -np.sin(th) * v[0] + np.cos(th) * v[1]])

    def joint_q(self):
        return self.d.qpos[self.qa].copy()
