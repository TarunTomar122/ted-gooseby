"""Articulated interference + gap screen for Ted V2 (mm). Same method as ../clearance.py: printed meshes from the twin,
the REAL STS3215 mesh at every servo (horn faces trimmed 0.04 mm so bolted plates don't count), and the plug keep-out
boxes (shrunk 0.15 mm so their tangent cut-outs don't count). Kinematics from sim/biped.xml.

Every M3 horn screw head (5.5 x 2.5, 36 per leg) rides on its link, and same-body pairs are tested (covers, servos and plugs
against the other parts of their link), per the 19 Dec review. Pose sets: neutral/home; single-joint sweeps (other leg straight, and from home); opposing and same-way yaw grids with
roll; symmetric inward roll; deep crouch / sit; 4000 frames of Ted's logged real-robot walks (reports/runs_2026121*,
the joint angles the current policies command); 3000 random poses inside the policies' 0.5-99.5 % joint box.
Writes clearance.json. Run with PYTHONPATH=reports/night_1217/cad_deps (python-fcl).
"""
import glob
import json
import sys
from itertools import combinations, product
from pathlib import Path

import fcl
import mujoco as mj
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design as V  # noqa: E402
from design import B  # noqa: E402

sys.path.insert(0, str(V.CAD))
import check_servo_fit as fit  # noqa: E402

REPO = V.CAD.parent
JOINTS = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]
HOLDER = {"yaw": "torso", "roll": "hip_yaw_link", "pitch": "hip_roll_link", "knee": "thigh", "ankle": "shin"}
CHILD = {"yaw": "hip_yaw_link", "roll": "hip_roll_link", "pitch": "thigh", "knee": "shin", "ankle": "foot"}   # link on the horn
HOLDER_PART = {"roll": "yaw", "pitch": "roll", "knee": "pitch", "ankle": "knee"}     # part that clamps each servo's case
HEAD_D, HEAD_H, HEAD_LIFT = 5.5, 2.5, 0.05     # M3 horn screw head envelope, lifted 0.05 off the face it sits on


def horn_heads():
    """Left-leg M3 horn screw heads as (servo, index, mesh in world mm at zero pose). Roll, pitch, knee, ankle: 4 heads on
    each horn plate's outer face (output and idler side); yaw: 4 heads in the yaw plate's under-side pockets (head flush
    with the plate bottom)."""
    out = []
    W = B.HORN + B.TH
    for sv in ("roll", "pitch", "knee", "ankle"):
        mid, ax, lg = V.servo_pose(sv)
        Rm = B.frame(ax, lg)
        org = np.array(mid, float) + B.CASE_FACE * np.array(ax, float)
        k = 0
        for sg in (1, -1):
            for hx, hy in B.HORN_HOLES:
                c = trimesh.creation.cylinder(radius=HEAD_D / 2, height=HEAD_H - HEAD_LIFT, sections=32)
                zf = sg * W - B.CASE_FACE
                c.vertices += [hx, hy, zf + sg * (HEAD_LIFT + (HEAD_H - HEAD_LIFT) / 2)]
                out.append((sv, k, trimesh.Trimesh(c.vertices @ Rm.T + org, c.faces, process=False)))
                k += 1
    z0 = V.Z_YH - B.YAW_BOSS - B.TH
    for k, (a, b) in enumerate(B.HORN_HOLES):
        c = trimesh.creation.cylinder(radius=HEAD_D / 2, height=HEAD_H - HEAD_LIFT, sections=32)
        c.vertices += [a, V.Y + b, z0 + (HEAD_H - HEAD_LIFT) / 2]
        out.append(("yaw", k, c))
    return out


PARTS = {"yaw": "hip_yaw_link", "hip_cover": "hip_yaw_link", "roll": "hip_roll_link", "pitch": "thigh", "thigh_cover": "thigh", "knee": "shin", "ankle": "foot", "sole": "foot"}


def bvh(mesh):
    b = fcl.BVHModel()
    b.beginModel(len(mesh.faces), len(mesh.vertices))
    b.addSubModel(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    b.endModel()
    return fcl.CollisionObject(b)


class Assembly:
    def __init__(self, xml=HERE / "sim" / "biped.xml", heads=True):
        self.m = mj.MjModel.from_xml_path(str(xml))
        self.d = mj.MjData(self.m)
        meshdir = Path(xml).parent / "meshes"
        self.obj, self.body, self.meshes, self.side = {}, {}, {}, {}

        def add(name, body, mesh, side=""):
            self.obj[name] = bvh(mesh)
            self.body[name] = self.m.body(body).id
            self.meshes[name] = mesh
            self.side[name] = side

        for nm in ("torso_base", "torso_shell"):
            if (meshdir / f"{nm}.stl").exists():
                add(nm, "torso", trimesh.load(meshdir / f"{nm}.stl"))
        S = fit.servo_local()
        for s, sg in (("l", 1), ("r", -1)):
            for k, body in PARTS.items():
                if (meshdir / f"{s}_{k}.stl").exists():      # covers exist only on the closed model
                    add(f"{s}_{k}", f"{s}_{body}", trimesh.load(meshdir / f"{s}_{k}.stl"), s)
            for sv, holder in HOLDER.items():
                mid, ax, lg = V.servo_pose(sv)
                R = B.frame(ax, lg)
                hb = "torso" if holder == "torso" else f"{s}_{holder}"
                ref = np.array([0, V.Y, V.Z_YH]) if holder == "torso" else self.origin(holder)
                off = np.array(mid) - ref
                v = S.vertices.copy()
                v[:, 2] += B.CASE_FACE
                rad = np.linalg.norm(v[:, :2], axis=1)
                v[rad < 11, 2] = v[rad < 11, 2].clip(-B.HORN + 0.04, B.HORN - 0.04)
                w = (v @ R.T + off)
                if holder == "torso":
                    w += [0, V.Y, 0]
                w = w * [1, sg, 1]
                add(f"{s}_{sv}_servo", hb, trimesh.Trimesh(w, S.faces, process=False), s)
                plug = trimesh.creation.box([B.PLUG_X[1] - B.PLUG_X[0] - 0.3, 2 * B.PLUG_Y - 0.3, B.PLUG_H - 0.3])
                plug.vertices += np.array([np.mean(B.PLUG_X), 0, -B.PAD - B.PLUG_H / 2 - 0.15])
                pw = plug.vertices @ R.T + off
                if holder == "torso":
                    pw += [0, V.Y, 0]
                add(f"{s}_{sv}_plug", hb, trimesh.Trimesh(pw * [1, sg, 1], plug.faces, process=False), s)
            if heads:
                for sv, k, mesh in horn_heads():
                    loc = (mesh.vertices - np.array(V.JOINT_PT[sv], float)) * [1, sg, 1]
                    add(f"{s}_{sv}_head{k}", f"{s}_{CHILD[sv]}", trimesh.Trimesh(loc, mesh.faces, process=False), s)
        self.names = list(self.obj)
        torso = self.m.body("torso").id
        pairs = []
        for a, b in combinations(self.names, 2):
            same = self.body[a] == self.body[b]
            ha, hb_ = "_head" in a, "_head" in b
            if ha or hb_:
                if same:      # a head and anything on its own link never move apart: check_fit tests them at zero
                    continue
            elif same:
                # same-body pairs (Fable review 19 Dec): covers, servos and plugs against the other parts of their link.
                # Left out: the torso (check_head), a servo against the part that clamps it (press fit, check_fit),
                # the sole glued to the foot, and a plug against its own servo.
                if self.body[a] == torso:
                    continue
                if any(x.endswith("_servo") and y == f"{x[:2]}{HOLDER_PART.get(x[2:-6], '?')}" for x, y in ((a, b), (b, a))):
                    continue
                if {a[2:], b[2:]} == {"ankle", "sole"} and a[:2] == b[:2]:
                    continue
            if any(x.endswith("_plug") and y == x[:-5] + "_servo" for x, y in ((a, b), (b, a))):
                continue
            pairs.append((a, b))
        self.pairs = pairs
        self.ia = np.array([self.names.index(a) for a, _ in pairs])
        self.ib = np.array([self.names.index(b) for _, b in pairs])
        self.corners = np.array([trimesh.bounds.corners(self.meshes[n].bounds) for n in self.names])
        self.bidx = np.array([self.body[n] for n in self.names])
        self.req = fcl.CollisionRequest()
        self.dreq = fcl.DistanceRequest()
        left = [n for n in self.names if self.side[n] == "l" and not n.startswith("l_yaw_") and "_head" not in n]
        right = [n for n in self.names if self.side[n] == "r" and not n.startswith("r_yaw_") and "_head" not in n]
        self.cross = [(a, b) for a in left for b in right]

    def origin(self, link):
        k = {"hip_yaw_link": "yaw", "hip_roll_link": "roll", "thigh": "pitch", "shin": "knee", "foot": "ankle"}[link]
        p = np.array(V.JOINT_PT[k], float)
        return p

    def place(self, q):
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1
        self.d.qpos[7:17] = q
        mj.mj_kinematics(self.m, self.d)
        rot = self.d.xmat.reshape(-1, 3, 3)
        pos = self.d.xpos * 1000
        vv = self.corners @ rot[self.bidx].transpose(0, 2, 1) + pos[self.bidx, None, :]
        self.lo, self.hi = vv.min(1), vv.max(1)
        for n in self.names:
            i = self.body[n]
            self.obj[n].setTransform(fcl.Transform(rot[i], pos[i]))

    def hits(self, q):
        self.place(q)
        ok = np.all((self.hi[self.ia] >= self.lo[self.ib]) & (self.hi[self.ib] >= self.lo[self.ia]), axis=1)
        out = []
        for i in np.where(ok)[0]:
            a, b = self.pairs[i]
            if fcl.collide(self.obj[a], self.obj[b], self.req, fcl.CollisionResult()):
                out.append(f"{a} / {b}")
        return out

    def gap(self, pairs):
        best = (np.inf, None)
        for a, b in pairs:
            r = fcl.DistanceResult()
            dist = fcl.distance(self.obj[a], self.obj[b], self.dreq, r)
            if dist < best[0]:
                best = (dist, f"{a} / {b}")
        return best


def deg(*v):
    return np.radians(np.array(v, float))


def mirror_q(l):
    """Right-leg angles that mirror the left leg's (yaw and roll flip sign)."""
    return np.array([-l[0], -l[1], l[2], l[3], l[4]])


HOME = np.array([0, 0, -31.5, 63, -31.5])


def pose(l, r=None):
    r = mirror_q(l) if r is None else r
    return np.radians(np.r_[l, r])


LOG_COLS = {"measured": slice(10, 20), "commanded": slice(30, 40)}   # tools/calib_server.py: q at 10-19, targets at 30-39


def logged(n=4000, seed=0):
    """Same 4000 sampled frames from every readable V1 log, as measured angles and as commanded targets."""
    M, T, bad = [], [], []
    for f in sorted(glob.glob(str(REPO / "reports" / "runs_2026121*" / "**" / "*.npy"), recursive=True)):
        try:
            a = np.load(f, allow_pickle=False)
        except Exception as ex:          # noqa: BLE001
            bad.append(f"{Path(f).name}: {type(ex).__name__}")
            continue
        if a.ndim == 2 and a.shape[1] >= 40 and len(a):
            M.append(a[:, LOG_COLS["measured"]])
            T.append(a[:, LOG_COLS["commanded"]])
        else:
            bad.append(f"{Path(f).name}: shape {a.shape}")
    M, T = np.concatenate(M), np.concatenate(T)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(M), size=min(n, len(M)), replace=False)
    return M[idx], T[idx], M, bad


def run(xml=HERE / "sim" / "biped.xml"):
    A = Assembly(xml)
    T = {"neutral": [pose(np.zeros(5))], "home": [pose(HOME)]}
    lim = V.LIMITS
    for i, j in enumerate(JOINTS):
        lo, hi = lim[j]
        for base_name, base in (("straight", np.zeros(5)), ("home", HOME)):
            qs = []
            for a in np.unique(np.r_[np.arange(lo, hi, 1.0), hi]):      # 1 deg steps, both limits included
                l = base.copy()
                l[i] = a
                qs.append(np.radians(np.r_[l, mirror_q(base)]))
            T[f"sweep_{j}_{base_name}"] = qs
    for name, sgn in (("opposing", 1), ("same_way", -1)):
        qs = []
        for yaw, roll, (bn, base) in product(range(-25, 26, 5), range(-10, 11, 2), (("straight", np.zeros(5)), ("home", HOME))):
            l = base.copy()
            l[0], l[1] = yaw, roll
            r = mirror_q(l)
            if sgn < 0:
                r[0] = l[0]      # same-way yaw: both turn the same direction (a turn on the spot)
            qs.append(pose(l, r))
        T[f"yaw_{name}"] = qs
    T["sit_and_crouch"] = [pose(np.array([0, r, p, k, a])) for p, k, a, r in
                           product((-100, -90, -75, -60), (85, 70, 60), (-55, -40, -20, 0), (-8, 0, 8))]
    # coupled roll x pitch (Astra: roll 22 with pitch -100), mirrored legs, knee 0/40/85, yaw -20/0/20
    T["coupled_roll_pitch"] = [pose(np.array([y, r, p, k, 0.0])) for y, r, p, k in
                               product((-20, 0, 20), np.arange(-22, 22.1, 2.0), np.arange(-100, 15.1, 5.0), (0, 40, 85))]
    qm, qc, Qall, unreadable = logged()
    T["logged_real_walks_measured"] = list(qm)
    T["logged_real_walks_commanded"] = list(qc)
    lo_, hi_ = np.percentile(Qall, 0.5, axis=0), np.percentile(Qall, 99.5, axis=0)
    rng = np.random.default_rng(1)
    T["random_policy_box"] = list(rng.uniform(lo_, hi_, size=(3000, 10)))
    res = {}
    for label, qs in T.items():
        first, n = {}, 0
        gmin = (np.inf, None)
        for k, q in enumerate(qs):
            h = A.hits(q)
            n += bool(h)
            for x in h:
                first.setdefault(x, np.degrees(q).round(1).tolist())
            if not h and (label in ("neutral", "home") or label.startswith("yaw") or label in ("sit_and_crouch",) or k % 10 == 0):
                g = A.gap(A.cross)
                if g[0] < gmin[0]:
                    gmin = (g[0], g[1], np.degrees(q).round(1).tolist())
        res[label] = dict(poses=len(qs), colliding=n, first=first,
                          min_leg_to_leg_mm=None if not np.isfinite(gmin[0]) else round(float(gmin[0]), 2),
                          min_leg_to_leg_pair=gmin[1] if len(gmin) > 1 else None,
                          at_deg=gmin[2] if len(gmin) > 2 else None)
        print(f"{label:26s} {n:4d}/{len(qs):4d} colliding  min leg-leg gap {res[label]['min_leg_to_leg_mm']} mm "
              f"{res[label]['min_leg_to_leg_pair']}  {list(first)[:4]}", flush=True)
    # coupling: symmetric inward roll until the two legs touch, straight and home, and with opposing yaw
    coup = {}
    for bn, base in (("straight", np.zeros(5)), ("home", HOME), ("deep_crouch", np.array([0, 0, -60, 85, -25]))):
        for yaw in (0, -10, 10):
            free = None
            for r in np.arange(0, 25.01, 0.5):
                l = base.copy()
                l[0], l[1] = yaw, -r
                if A.hits(pose(l)):
                    break
                free = r
            l = base.copy()
            l[0], l[1] = yaw, -(free or 0)
            A.place(pose(l))
            coup[f"{bn}_yaw{yaw:+d}"] = dict(max_symmetric_inward_roll_deg=free)
            print("inward roll", bn, "yaw", yaw, "free to", free, flush=True)
    res["inward_roll_coupling"] = coup
    # one-leg inward roll with the other leg straight down: how far the swing leg can tuck in
    one = {}
    for bn, base in (("straight", np.zeros(5)), ("home", HOME)):
        free = None
        for r in np.arange(0, 22.01, 0.5):
            l = base.copy()
            l[1] = -r
            if A.hits(np.radians(np.r_[l, mirror_q(base)])):
                break
            free = r
        one[bn] = free
    res["one_leg_inward_roll_free_deg"] = one
    res["unreadable_logs"] = unreadable
    print("one leg inward", one)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "clearance.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    # usage: clearance.py [xml] [out.json]. Exit 1 if any single-joint sweep, sit/crouch or neutral/home pose collides.
    xml = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sim" / "biped.xml"
    r = run(xml)
    hard = [k for k, v in r.items() if isinstance(v, dict) and "colliding" in v and v["colliding"]
            and (k.startswith("sweep_") or k in ("neutral", "home", "sit_and_crouch"))]
    print("HARD FAILS:", hard or "none")
    sys.exit(1 if hard else 0)
