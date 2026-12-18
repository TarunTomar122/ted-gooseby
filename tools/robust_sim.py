"""One Ted in the twin with everything that can be wrong with the real one, driven by a list of commands.

    Q, U, Y, T, F = walk(policy_path, cmds, **ted(rng, 1.0))

Q seen joint angles, U seen 'up', Y true heading, T true position, F foot heights; shorter than cmds if he fell."""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import Policy

ROOT = Path(__file__).resolve().parent.parent
XML = str(ROOT / "sim" / "biped_backlash.xml")
J = [f"{s}_{j}" for s in "lr" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
_cache = {}


def model(ground=None):
    """ground: None (flat), 'tiles' (60 mm tiles, up to 2.5 mm high or low), 'edge' (3 mm strips across the way), 'carpet' (soft)."""
    if ground not in _cache:
        sp = mujoco.MjSpec.from_file(XML); w = sp.worldbody; B = dict(type=mujoco.mjtGeom.mjGEOM_BOX)
        if ground == "tiles":
            r = np.random.default_rng(7)
            for i in range(-10, 11):
                for j in range(-10, 11):
                    h = 0. if abs(i) + abs(j) < 2 else r.uniform(0, .0025)
                    if h: w.add_geom(size=[.03, .03, .005], pos=[i * .06, j * .06, h - .005], name=f"gr{i}_{j}", **B)
        if ground == "edge":
            for i, x in enumerate((.11, .24, .40, -.12, -.25)): w.add_geom(size=[.012, .6, .003], pos=[x, 0, 0], name=f"gr{i}", **B)
        m = sp.compile()
        for g in range(m.ngeom):
            if m.geom(g).name.startswith("gr"):
                f = m.geom("floor").id
                for a in ("geom_contype", "geom_conaffinity", "geom_condim", "geom_solref", "geom_solimp"): getattr(m, a)[g] = getattr(m, a)[f]
                m.geom_friction[g] = [.01, *m.geom_friction[f, 1:]]; m.geom_group[g] = 0; m.geom_rgba[g] = [.55, .5, .42, 1]
        if ground == "carpet":
            for n in ("floor", "l_foot_col", "r_foot_col"): m.geom(n).solref[:] = [.04, 1.]; m.geom(n).solimp[:3] = [.3, .9, .004]
        # The file's 2 solver rounds (fast, for training) blow him over on a grip below ~0.4 even while he just stands. 20 is exact.
        m.opt.iterations, m.opt.ls_iterations = 20, 20
        _cache[ground] = m
    import copy
    return copy.copy(_cache[ground])


def rot(v):                                  # small rotation vector -> matrix
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def ted(r, s=1.0):
    """A random Ted. s = how wrong he may be: 1 = what we believe about the real one, 1.6 = hard."""
    u = r.uniform
    slow = {}
    if r.random() < .25 * s:                  # one motor that accelerates slowly, sometimes two
        for j in r.choice(10, 1 + (r.random() < .3), replace=False):
            slow[int(j)] = (float(np.exp(u(np.log(4), np.log(16)))), float(u(1.2, 4)))
    th = u(0, 2 * np.pi)
    lo = {1.0: .3, 1.6: .2}.get(s, .3)
    return dict(zero=u(-3, 3, 10) * s, imu=np.degrees(0) + u(0, 2.5) * s * np.array([np.cos(th), np.sin(th)]),
                fric=float(np.exp(u(np.log(lo), np.log(1.1)))), fric_lr=float(u(.8, 1.25)), slope=u(-1, 1, 2) * s,
                force=float(u(1.5, 2.6)), jf=u(.9, 1.1, 10), kp=float(u(.8, 1.2)), loss=u(.8, 4, 10), delay=int(r.integers(0, 3)),
                acc=float(np.exp(u(np.log(25), np.log(60)))), vmax=float(u(4.2, 5.2)), slow=slow, com=u(-8, 8, 3) * s * [1, 1, .5],
                mass=float(u(.9, 1.15)), bias=u(-.1, .1, 10) * s, backlash=float(u(.6, 2.0)),
                kicks=[(float(u(2, 26)), float(u(0, 2 * np.pi)), float(u(.5, 2.5) * s), float(u(.08, .25))) for _ in range(2)], seed=int(r.integers(1 << 30)))


def walk(path, cmds, zero=None, imu=(0, 0), fric=.7, fric_lr=1., slope=(0, 0), force=1.9, jf=1., kp=1., loss=1., delay=1, acc=39., vmax=5.2,
         slow=None, com=(0, 0, 0), mass=1., bias=0., backlash=1., kicks=(), seed=0, film=None, heading=None, sym=None, noise=1., tap=None, ground=None, flex=None, sat=None):      # sat: a list that gets, per control step, the share of time each hip roll motor is at its limit
    m = model(ground); m.opt.timestep = .002; d = mujoco.MjData(m)
    P = path if isinstance(path, Policy) else Policy(path)
    if sym is not None: P.sym = sym
    if tap is not None: P.tap = tap
    if heading is not None:
        from policy import Heading
        P.head = Heading(heading) if heading else None
    P.reset()
    jid = [m.joint(n).id for n in J]; qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]; bj = [m.joint(n + "_backlash").id for n in J]
    bl = m.jnt_qposadr[bj]; m.jnt_range[bj] *= backlash
    seen = np.ones(10)
    if flex:                                 # {joint number: (N·m/rad, N·m·s/rad)}: plastic that bends after the motor, where the joint sensor can't see it
        for j, (ks, cs) in flex.items(): m.jnt_range[bj[j]] = [-.15, .15]; m.jnt_stiffness[bj[j]], m.dof_damping[m.jnt_dofadr[bj[j]]], m.dof_armature[m.jnt_dofadr[bj[j]]], seen[j] = ks, cs, .0005, 0
    feet = [m.geom(n).id for n in ("l_foot_col", "r_foot_col")]; tor = m.body("torso").id
    m.actuator_gainprm[:, 0] *= kp * jf; m.actuator_biasprm[:, 1] *= kp * jf
    f = np.broadcast_to(force * np.asarray(jf), 10); m.actuator_forcerange[:] = np.c_[-f, f]
    m.dof_frictionloss[va] *= loss
    m.geom_friction[m.geom("floor").id, 0] = .01                         # MuJoCo takes the larger of the two
    for g, k in zip(feet, (1., fric_lr)): m.geom_friction[g, 0] = fric * k
    m.opt.gravity[:] = 9.81 * np.array([np.sin(np.radians(slope[0])), np.sin(np.radians(slope[1])), -1])
    m.body_mass[:] *= mass; m.body_inertia[:] *= mass; m.body_ipos[tor] += np.asarray(com) / 1000
    z = np.zeros(10) if zero is None else np.radians(zero)
    S = rot(np.radians([imu[0], imu[1], 0]))                             # the sensor's own frame, tilted on its shelf
    A, V = np.full(10, float(acc)), np.full(10, float(vmax))
    for j, (a, v) in (slow or {}).items(): A[j], V[j] = min(a, acc), min(v, vmax)
    r = np.random.default_rng(seed)
    mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:] = P.default - z; d.qfrc_applied[va] = bias
    for _ in range(300): mujoco.mj_step(m, d)
    g0 = m.sensor_adr[m.sensor("gyro").id]; sp, sv = P.default - z, np.zeros(10); h = []
    C = np.array([[i, j, -1] for i in (-1, 1) for j in (-1, 1)]) * m.geom_size[feet[0]]
    Q, U, Y, T, F = [], [], [], [], []
    for k, c in enumerate(cmds):
        R = d.site("imu").xmat.reshape(3, 3); u = S @ R.T @ (-m.opt.gravity / np.linalg.norm(m.opt.gravity)) + noise * r.normal(0, .004, 3); g = S @ d.sensordata[g0:g0 + 3] + noise * r.normal(0, .03, 3)
        q = d.qpos[qa] + seen * d.qpos[bl] + z
        Q.append(q.copy()); U.append(u); Y.append(np.arctan2(R[1, 0], R[0, 0])); T.append(d.qpos[:2].copy())
        F.append([(d.geom_xpos[f] + C @ d.geom_xmat[f].reshape(3, 3).T)[:, 2].min() * 1000 for f in feet])
        if film is not None: film.append(d.qpos.copy())
        t = P.step(g, -u, np.asarray(c, float), q, d.qvel[va]).copy(); h = [t] + h[:delay]; goal = h[-1] - z
        d.xfrc_applied[tor, :2] = 0
        for at, th, n, dur in kicks:
            if at <= k * .02 < at + dur: d.xfrc_applied[tor, :2] = n * np.array([np.cos(th), np.sin(th)])
        hot = np.zeros(2)
        for _ in range(10):
            e = goal - sp; v = np.clip(np.sign(e) * np.minimum(np.sqrt(2 * A * np.abs(e)), np.abs(e) / .002), -V, V)
            sv = np.clip(v, sv - A * .002, sv + A * .002); sp = sp + sv * .002; d.ctrl[:] = sp; mujoco.mj_step(m, d)
            if sat is not None: hot += np.abs(d.actuator_force[[1, 6]]) > .97 * f[[1, 6]]
        if sat is not None: sat.append(hot / 10)
        if d.xmat[tor][8] < .75 or not np.isfinite(d.qpos).all(): break
    return np.array(Q), np.array(U), np.unwrap(Y), np.array(T), np.array(F)
