"""Ted's servo server: the live 3D page (http://localhost:8771/twin) and the zero-tuning page (/).

Run it on the Pi (servo board jumper on A) or on a computer (jumper on B, USB). With no servo board,
or with TED_MOCK=1, it runs a pretend Ted so the pages can be tried without the robot.

Wiring: servo board jumper on B (USB), board powered, both leg chains plugged in. Hang Ted from the tether.

    python tools/calib_server.py

What it does (and nothing else):
  - shows every joint's angle from its zero, plus load, voltage and temperature;
  - "Store offsets" (once): writes each servo's homing offset so its recorded zero reads 2048, the
    middle of the encoder, and sets angle limits around it, so a small move can never wrap past
    0/4095 and spin the long way. Torque is off while writing;
  - "Hold" a joint (or all) where it is now: goal = present position, low torque (30 %), slow;
  - nudge a held joint by 0.2 or 1 degree;
  - "Set as zero": the joint's pose now becomes its zero (rewrites its offset);
  - "Relax all" (or Space): torque off everywhere.

Zero poses come from calibration_zero.json (written by a read-only scan with the legs straight).
"""
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import os
import signal
import sys

from servo_id import (ADDR_ACC, ADDR_GOAL, ADDR_LOCK, ADDR_MAX, ADDR_MIN, ADDR_OFS, ADDR_POS,
                      ADDR_SPEED, ADDR_TEMP, ADDR_TORQUE, ADDR_VOLT, TED_IDS, open_bus)

ROOT = Path(__file__).resolve().parent.parent
CAL = Path(os.environ.get("TED_CAL", ROOT / "calibration_zero.json"))
ADDR_TORQUE_LIMIT, ADDR_LOAD = 48, 60
MID, STEPS = 2048, 4096
TORQUE_LIMIT = 300          # of 1000
SPEED, ACC = 150, 10        # steps/s (~13 deg/s), gentle acceleration
# Sim joint ranges (rad, sim/biped.xml), made symmetric because servo direction may be flipped, + 5 deg margin.
SIM_RANGE = {"hip yaw": 0.4363, "hip roll": 0.6109, "hip pitch": 2.0071, "knee": 1.4835, "ankle": 1.0036}
IDS = list(range(1, 11))

class MockPH:
    """A pretend servo bus: 10 STS3215 control tables. Present = raw - offset; with torque on, raw walks to
    goal + offset at the set speed. Lets the pages run with no robot (TED_MOCK=1 or no board found)."""

    def __init__(self):
        self.t = {i: {ADDR_POS: 2048, ADDR_GOAL: 2048, ADDR_TORQUE: 0, ADDR_OFS: 0, ADDR_SPEED: 0, ADDR_VOLT: 74,
                      ADDR_TEMP: 25, ADDR_LOAD: 0, ADDR_MIN: 0, ADDR_MAX: 4095, "raw": 2048} for i in IDS}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        time.sleep(0.5)
        while True:
            time.sleep(0.02)
            for r in self.t.values():
                ofs = dec_ofs(r[ADDR_OFS])
                if r[ADDR_TORQUE]:
                    want = (r[ADDR_GOAL] + ofs) % STEPS
                    d = (want - r["raw"] + 2048) % STEPS - 2048
                    stepmax = max(1, (r[ADDR_SPEED] or 150) * 0.02)
                    r["raw"] = (r["raw"] + max(-stepmax, min(stepmax, d))) % STEPS
                r[ADDR_POS] = int(round(r["raw"] - ofs)) % STEPS

    def ping(self, port, i):
        return 0, (0 if i in self.t else -6), 0

    def read1ByteTxRx(self, port, i, a):
        return (self.t[i].get(a, 0), 0, 0) if i in self.t else (0, -6, 0)

    read2ByteTxRx = read1ByteTxRx

    def write1ByteTxRx(self, port, i, a, v):
        if i in self.t:
            self.t[i][a] = v
            if a == ADDR_OFS:
                self.t[i][ADDR_POS] = int(round(self.t[i]["raw"] - dec_ofs(v))) % STEPS
        return 0, 0

    write2ByteTxRx = write1ByteTxRx


MOCK = os.environ.get("TED_MOCK") == "1"
if not MOCK:
    try:
        port, ph, port_name = open_bus()
    except SystemExit as e:
        print(e, "-> running a pretend Ted (mock).")
        MOCK = True
if MOCK:
    port, ph, port_name = None, MockPH(), "mock"
    if "TED_CAL" not in os.environ:          # never touch the real calibration file from a pretend Ted
        import shutil
        import tempfile
        mock_cal = Path(tempfile.gettempdir()) / "ted_mock_calibration.json"
        shutil.copy(CAL, mock_cal)
        CAL = mock_cal
lock = threading.Lock()
goal = {}                   # id -> goal while held


def limit_steps(i):
    joint = TED_IDS[i].split(" ", 1)[1]
    return int((SIM_RANGE[joint] + math.radians(5)) * STEPS / (2 * math.pi))


def enc_ofs(v):             # sign-magnitude, sign in bit 11
    return (abs(v) & 0x7FF) | (0x800 if v < 0 else 0)


def dec_ofs(r):
    return -(r & 0x7FF) if r & 0x800 else (r & 0x7FF)


bus_map = {}               # joint number -> servo ID on the bus, where they differ (found with "Find motors")


def bus(i):
    return bus_map.get(i, i)


def load_map():
    bus_map.clear()
    bus_map.update({int(k): z["bus"] for k, z in load_cal()["raw_zero"].items() if z.get("bus", int(k)) != int(k)})


def wrap_ofs(v):            # the offset register holds -2047..2047; a full turn either way is the same pose
    v = (v + 2048) % STEPS - 2048
    return max(-2047, v)


def rd2(i, a, tries=4):
    for _ in range(tries):
        try:
            v, c, _ = ph.read2ByteTxRx(port, bus(i), a)
            if c == 0:
                return v
        except IndexError:                # short reply (e.g. right after an EEPROM write)
            pass
        time.sleep(0.03)
    return None


def wr1(i, a, v):
    ph.write1ByteTxRx(port, bus(i), a, v)


def wr2(i, a, v):
    ph.write2ByteTxRx(port, bus(i), a, v)


def load_cal():
    return json.loads(CAL.read_text())


def save_cal(cal):
    CAL.write_text(json.dumps(cal, indent=2))


def quiet_bus():
    """Throw away late replies. (The SDK's clearPort only empties the outgoing side, so one late reply would make every
    later answer read one step behind.)"""
    if not MOCK:
        port.ser.reset_input_buffer()


def steady(i, a):
    """A register value the servo gives twice in a row (a reply can be lost or late just after an EEPROM write)."""
    last = None
    for _ in range(30):
        quiet_bus()
        v = rd2(i, a, tries=1)
        if v is not None and v == last:
            return v
        last = v
        time.sleep(0.01)
    return None


def store(i, a, v, size=2):
    """Write one EEPROM setting and repeat until the servo confirms it. A servo goes silent for a moment while it
    stores a value, so a single write or read can fail (this made 'Save as true pose' fail on 15 Dec 2026)."""
    for _ in range(12):
        quiet_bus()
        try:
            (wr2 if size == 2 else wr1)(i, a, v)
        except IndexError:
            pass
        time.sleep(0.05)
        for _ in range(6):
            quiet_bus()
            try:
                got = (rd2(i, a, tries=1) if size == 2 else
                       (lambda r: r[0] if r[1] == 0 else None)(ph.read1ByteTxRx(port, bus(i), a)))
            except IndexError:
                got = None
            if got == v:
                return True
            if got is not None:
                break
            time.sleep(0.03)
    return False


def write_offset(i, ofs):
    """Torque must be off. Writes offset and the angle limits around the middle; True if the servo confirmed them all."""
    lim = limit_steps(i)
    ok = store(i, ADDR_LOCK, 0, 1)
    ok &= store(i, ADDR_OFS, enc_ofs(ofs)) & store(i, ADDR_MIN, MID - lim) & store(i, ADDR_MAX, MID + lim)
    return bool(ok & store(i, ADDR_LOCK, 1, 1))


def store_offsets():
    cal = load_cal()
    out = {}
    with lock:
        for i in IDS:
            wr1(i, ADDR_TORQUE, 0)
            goal.pop(i, None)
        for i in IDS:
            zero = cal["raw_zero"][str(i)]["raw"]
            old = dec_ofs(rd2(i, ADDR_OFS) or 0)
            raw_now = ((rd2(i, ADDR_POS) or 0) + old) % STEPS
            ofs = zero - MID                      # Feetech: present = raw - offset
            if ofs > 2047:
                ofs -= STEPS
            if ofs < -2047:
                ofs += STEPS
            write_offset(i, ofs)
            got = rd2(i, ADDR_POS)
            want = (raw_now - ofs) % STEPS
            if got is None or min(abs(got - want), STEPS - abs(got - want)) > 30:
                write_offset(i, -ofs)             # other sign convention
                got2 = rd2(i, ADDR_POS)
                out[i] = f"flipped sign, reads {got2}"
                ofs, conv = -ofs, -1
            else:
                out[i] = f"reads {got}"
                conv = 1
            cal["raw_zero"][str(i)]["offset"] = ofs
            cal["raw_zero"][str(i)]["conv"] = conv   # present = raw - conv * offset
        cal["offsets_stored"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_cal(cal)
    return out


def hold(i):
    p = rd2(i, ADDR_POS)
    if p is None:
        return
    wr2(i, ADDR_TORQUE_LIMIT, TORQUE_LIMIT)
    wr1(i, ADDR_ACC, ACC)
    wr2(i, ADDR_SPEED, SPEED)
    wr2(i, ADDR_GOAL, p)
    wr1(i, ADDR_TORQUE, 1)
    goal[i] = p


def relax(i):
    wr1(i, ADDR_TORQUE, 0)
    goal.pop(i, None)


def nudge(i, deg):
    if i not in goal:
        return
    lim = limit_steps(i)
    g = goal[i] + round(deg * STEPS / 360)
    g = max(MID - lim, min(MID + lim, g))
    wr2(i, ADDR_GOAL, g)
    goal[i] = g


def goto(i, deg):
    if i not in goal:
        hold(i)
    lim = limit_steps(i)
    g = MID + round(deg * STEPS / 360)
    g = max(MID - lim, min(MID + lim, g))
    wr2(i, ADDR_GOAL, g)
    goal[i] = g


def shift_zero(i, deg):
    """Move joint i's zero by deg (servo degrees): readings drop by deg. Torque off while writing.
    Returns None if the servo reads back as expected, else a message (and the old zero is put back)."""
    cal = load_cal()
    was_held = i in goal
    wr1(i, ADDR_TORQUE, 0)
    goal.pop(i, None)
    time.sleep(0.05)
    old_reg, before = steady(i, ADDR_OFS), steady(i, ADDR_POS)
    if old_reg is None or before is None:
        return f"{TED_IDS[i]} (ID {i}) did not answer; nothing changed"
    old = dec_ofs(old_reg)
    c = cal["raw_zero"][str(i)].get("conv", 1)
    new = wrap_ofs(old + c * round(deg * STEPS / 360))
    if not write_offset(i, new):              # every value is read back, so a "no" here is real
        back = write_offset(i, old)
        return (f"{TED_IDS[i]}: motor {bus(i)} did not confirm the new zero; "
                + ("its old zero is back" if back else "and its old zero could not be confirmed either, so do not move it"))
    cal["raw_zero"][str(i)]["offset"] = new
    cal["raw_zero"][str(i)]["raw"] = (MID + c * new) % STEPS
    save_cal(cal)
    if was_held:
        hold(i)


def backups():             # newest last; none from before the motors were last re-identified (they list other joints)
    since = load_cal().get("motors_found", "")
    return [b for b in sorted(CAL.parent.glob(CAL.stem + ".before-match-*.json")) if b.stem[-15:] > since]


def match(corr):
    """The model was turned by corr[i] sim degrees to look like the real Ted: make those the true readings."""
    if goal:
        return {"error": "Press Relax all first, then save."}
    corr = {i: d for i, d in corr.items() if abs(d) >= 0.05}
    if not corr:
        return {"error": "Nothing to save: the model was not changed."}
    CAL.with_name(f"{CAL.stem}.before-match-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(CAL.read_text())
    bad = [m for m in (shift_zero(i, -signs[i] * d) for i, d in corr.items()) if m]
    return {"error": "; ".join(bad)} if bad else {"ok": True, "saved": len(corr)}


def undo_match():
    """Put back the zeros from just before the last match."""
    if goal:
        return {"error": "Press Relax all first, then undo."}
    b = backups()
    if not b:
        return {"error": "Nothing to undo."}
    old, bad = json.loads(b[-1].read_text()), []
    for i in IDS:
        d = wrap_ofs(old["raw_zero"][str(i)]["offset"] - load_cal()["raw_zero"][str(i)]["offset"])
        if d:
            m = shift_zero(i, load_cal()["raw_zero"][str(i)].get("conv", 1) * d * 360 / STEPS)
            if m:
                bad.append(m)
    if bad:
        return {"error": "; ".join(bad)}
    b[-1].rename(b[-1].with_name(b[-1].name.replace("before-match", "undone")))
    return {"ok": True}


def set_motors(found):
    """found[joint number] = {"as": the joint number that moved on the page, "sign": +1 / -1}, from the user moving
    each joint by hand. Each servo keeps its own zero; only which joint it belongs to, and its direction, change."""
    if goal:
        return {"error": "Press Relax all first."}
    if sorted(found) != IDS or sorted(f["as"] for f in found.values()) != IDS:
        return {"error": "Every joint needs its own motor. Nothing changed."}
    cal = load_cal()
    now = time.strftime("%Y%m%d-%H%M%S")
    CAL.with_name(f"{CAL.stem}.before-motors-{now}.json").write_text(CAL.read_text())
    old, new, changed = cal["raw_zero"], {}, []
    for j in IDS:
        src = old[str(found[j]["as"])]
        new[str(j)] = {**src, "joint": TED_IDS[j], "bus": src.get("bus", found[j]["as"]), "sign": int(found[j]["sign"])}
        if found[j]["as"] != j or new[str(j)]["sign"] != src.get("sign"):
            changed.append(j)
    cal["raw_zero"], cal["motors_found"] = new, now
    save_cal(cal)
    load_map()
    load_signs()
    for j in changed:                      # the angle limits belong to the joint, so write this joint's limits
        wr1(j, ADDR_TORQUE, 0)
        write_offset(j, new[str(j)]["offset"])
    return {"ok": True, "changed": len(changed)}


TEST_DEG = 8


def test(i):
    """Move to +TEST_DEG, wait, come back to 0 and keep holding."""
    with lock:
        goto(i, TEST_DEG)
    time.sleep(2.5)
    with lock:
        goto(i, 0)


def set_zero(i):
    cal = load_cal()
    was_held = i in goal
    wr1(i, ADDR_TORQUE, 0)
    goal.pop(i, None)
    time.sleep(0.05)
    p = rd2(i, ADDR_POS)
    old = dec_ofs(rd2(i, ADDR_OFS) or 0)
    c = cal["raw_zero"][str(i)].get("conv", 1)
    new = wrap_ofs(old + c * (p - MID))
    write_offset(i, new)
    cal["raw_zero"][str(i)]["offset"] = new
    cal["raw_zero"][str(i)]["raw"] = (p + c * old) % STEPS
    save_cal(cal)
    if was_held:
        hold(i)


HINT = {"hip yaw": "toes turn towards Ted's left", "hip roll": "foot swings towards Ted's left side",
        "hip pitch": "foot swings backwards", "knee": "knee bends (foot goes back)", "ankle": "toes point down"}


def set_sign(i, sign):
    cal = load_cal()
    cal["raw_zero"][str(i)]["sign"] = int(sign)   # +1: servo + matches sim +, -1: flipped
    save_cal(cal)


def state():
    rows = []
    cal = load_cal()
    with lock:
        for i in IDS:
            p = rd2(i, ADDR_POS)
            load = rd2(i, ADDR_LOAD)
            try:
                v, _, _ = ph.read1ByteTxRx(port, bus(i), ADDR_VOLT)
                t, _, _ = ph.read1ByteTxRx(port, bus(i), ADDR_TEMP)
            except IndexError:
                v, t = 0, 0
            if load is not None:
                load = (-(load & 0x3FF) if load & 0x400 else (load & 0x3FF)) / 10
            rows.append({"id": i, "name": TED_IDS[i], "pos": p,
                         "lim": round(limit_steps(i) * 360 / STEPS),
                         "hint": HINT[TED_IDS[i].split(" ", 1)[1]],
                         "sign": cal["raw_zero"][str(i)].get("sign"),
                         "deg": None if p is None else round((p - MID) * 360 / STEPS, 1),
                         "held": i in goal, "load": load, "volt": v / 10, "temp": t})
    return {"rows": rows, "offsets_stored": cal.get("offsets_stored")}


# ---- live 3D page -------------------------------------------------------------------------------
SIM_JOINT = {1: "l_hip_yaw", 2: "l_hip_roll", 3: "l_hip_pitch", 4: "l_knee", 5: "l_ankle",
             6: "r_hip_yaw", 7: "r_hip_roll", 8: "r_hip_pitch", 9: "r_knee", 10: "r_ankle"}
TWIN = Path(__file__).parent / "twin"
SIM_LIMITS = {}                         # sim joint name -> (lo, hi) in degrees, from tools/twin/model.json
try:
    for b in json.loads((TWIN / "model.json").read_text())["bodies"]:
        if b["joint"]:
            SIM_LIMITS[b["joint"]["name"]] = tuple(math.degrees(x) for x in b["joint"]["range"])
except FileNotFoundError:
    pass
signs = {}
sync = None


def load_signs():
    cal = load_cal()
    for i in IDS:
        signs[i] = cal["raw_zero"][str(i)].get("sign") or 1


def positions():
    """Present positions of all servos in one bus transaction (sync read); None for a servo that didn't answer."""
    global sync
    if MOCK:
        return {i: ph.t[bus(i)][ADDR_POS] for i in IDS}
    from scservo_sdk import GroupSyncRead
    if sync is None:
        sync = GroupSyncRead(port, ph, ADDR_POS, 2)
        for i in IDS:
            sync.addParam(i)
    quiet_bus()
    try:
        sync.txRxPacket()
    except IndexError:
        pass
    return {i: (sync.getData(bus(i), ADDR_POS, 2) if sync.isAvailable(bus(i), ADDR_POS, 2) else None) for i in IDS}


def sim_deg(i, p):
    return None if p is None else round(signs[i] * (p - MID) * 360 / STEPS, 2)


def set_sim(i, deg):
    """Hold joint i at a sim angle (degrees), clamped to the sim joint range."""
    lo, hi = SIM_LIMITS.get(SIM_JOINT[i], (-90, 90))
    deg = max(lo, min(hi, deg))
    goto(i, signs[i] * deg)


ramp_gen = 0


def ramp(targets, seconds):
    """Move the given joints (id -> sim deg) together, smoothly, over `seconds`. A newer ramp cancels this one."""
    global ramp_gen
    ramp_gen += 1
    me = ramp_gen
    with lock:
        now = positions()
    start = {i: (sim_deg(i, now[i]) if now[i] is not None else 0.0) for i in targets}
    n = max(1, int(seconds / 0.05))
    for k in range(1, n + 1):
        if me != ramp_gen:
            return
        a = k / n
        a = a * a * (3 - 2 * a)          # smooth start and stop
        with lock:
            for i, t in targets.items():
                set_sim(i, start[i] + a * (t - start[i]))
        time.sleep(0.05)


def live():
    if run["on"] and len(run_live) == 10:
        p = dict(run_live)
    else:
        with lock:
            p = positions()
    g, up, age = body_imu()
    return {"t": time.time(), "mock": MOCK, "up": up if age < 0.5 else None, "gyro": g, "imu_yaw": mount_yaw, "imu_stats": imu and [imu.count, imu.errors, imu.restarts, imu.quiet, len(imu.rejects)], "imu_ready": mount_yaw is not None or MOCK,
            "run": {k: run.get(k) for k in ("on", "note", "hz", "volt", "cmd", "late")}, "can_undo": bool(backups()),
            "joints": [{"id": i, "bus": bus(i), "sign": signs[i], "joint": SIM_JOINT[i], "deg": sim_deg(i, p[i]), "held": i in goal,
                        "goal": sim_deg(i, goal[i]) if i in goal else None} for i in IDS]}


def stop_ramps():
    global ramp_gen
    ramp_gen += 1


# ---- balance sensor and walking policy -------------------------------------------------------------
imu = None
if not MOCK:
    try:
        from bno085 import BNO085
        imu = BNO085().start()
    except Exception as e:                         # no sensor: the page still works, the policy is refused
        print("No balance sensor:", e)
POLICY_FILE = Path(os.environ.get("TED_POLICY", ROOT / "policies" / "walk_r4b" / "policy.npz"))
ADDR_SYNC_POS, POLICY_TORQUE, MAX_TILT, MIN_VOLT = 56, int(os.environ.get("TED_TORQUE", 600)), 40.0, 6.0
mock_up = [0.0, 0.0, 1.0]
run = {"on": False, "limp": False, "cmd": (0.0, 0.0, 0.0), "note": "", "hz": 0.0}
run_live = {}                                      # joint number -> steps, kept fresh by the policy loop


def mount():
    """Heading of the sensor on its shelf (deg), found by tipping Ted forward. None until that is done."""
    return load_cal().get("imu_yaw")


mount_yaw = None


def body_imu():
    """(gyro rad/s, up unit vector, age s) in the torso frame: x forward, y left, z up."""
    if MOCK:
        return [0.0, 0.0, 0.0], list(mock_up), 0.0
    if imu is None or imu.up is None or imu.gyro is None:
        return None, None, 99.0
    a = math.radians(mount_yaw or 0.0)
    c, s = math.cos(a), math.sin(a)
    r = lambda v: [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]
    return r(imu.gyro), r(imu.up), time.time() - imu.t


def read_pos_speed():
    """Positions (rad) and speeds (rad/s) of all joints in sim signs, from one sync read. None if a servo is missing."""
    if MOCK:
        return [signs[i] * (ph.t[bus(i)][ADDR_POS] - MID) * 2 * math.pi / STEPS for i in IDS], [0.0] * 10
    from scservo_sdk import GroupSyncRead
    if run.get("sync") is None:
        run["sync"] = GroupSyncRead(port, ph, ADDR_SYNC_POS, 4)
        for i in IDS:
            run["sync"].addParam(i)
    g = run["sync"]
    quiet_bus()
    try:
        g.txRxPacket()
        if not all(g.isAvailable(i, ADDR_SYNC_POS, 4) for i in IDS):
            return None
        q, qd = [], []
        for i in IDS:
            p, v = g.getData(bus(i), 56, 2), g.getData(bus(i), 58, 2)
            run_live[i] = p
            v = -(v & 0x7FFF) if v & 0x8000 else v
            q.append(signs[i] * (p - MID) * 2 * math.pi / STEPS)
            qd.append(signs[i] * v * 2 * math.pi / STEPS)
        return q, qd
    except IndexError:
        return None


def send_targets(rad):
    """All 10 goals in one packet."""
    vals = {}
    for i, t in zip(IDS, rad):
        lim = limit_steps(i)
        vals[i] = max(MID - lim, min(MID + lim, MID + round(signs[i] * float(t) * STEPS / (2 * math.pi))))
    if MOCK:
        for i, v in vals.items():
            wr2(i, ADDR_GOAL, v)
    else:
        from scservo_sdk import GroupSyncWrite
        if run.get("sw") is None:
            run["sw"] = GroupSyncWrite(port, ph, ADDR_GOAL, 2)
        w = run["sw"]
        w.clearParam()
        for i, v in vals.items():
            w.addParam(bus(i), [v & 0xFF, v >> 8])
        w.txPacket()
    goal.update(vals)


def policy_ready():
    if run["on"]:
        return "The policy is already running."
    if not load_cal().get("offsets_stored"):
        return "Store offsets first."
    if mount_yaw is None and not MOCK:
        return "Set up the balance sensor first."
    g, up, age = body_imu()
    if age > 0.2:
        return "The balance sensor is not answering."
    if math.degrees(math.acos(max(-1, min(1, up[2])))) > 20:
        return "Hold Ted upright first."
    return None


def policy_loop(seconds):
    """Crouch, then run the policy at 50 Hz until stopped. Any trouble ends it: a fall or a lost motor makes Ted
    loose; a quiet sensor, low battery or the time limit makes him hold the crouch."""
    import numpy as np

    from policy import Policy
    log, why, fall = [], "stopped", False
    try:
        P = Policy(POLICY_FILE)
        run["note"] = "getting into the crouch"
        ramp({i: math.degrees(P.default[i - 1]) for i in IDS}, 2.5)
        t_end = time.time() + 6                     # wait for every joint to arrive
        while time.time() < t_end and run["on"]:
            with lock:
                rs = read_pos_speed()
            if rs and max(abs(a - b) for a, b in zip(rs[0], P.default)) < math.radians(6):
                break
            time.sleep(0.1)
        else:
            why = "Ted could not reach the crouch" if run["on"] else "stopped"
            return
        with lock:
            for i in IDS:
                wr2(i, ADDR_TORQUE_LIMIT, POLICY_TORQUE)
                wr1(i, ADDR_ACC, 0)
                wr2(i, ADDR_SPEED, 0)               # 0 = as fast as it can; the policy limits its own speed
        P.reset(rs[0])
        run["note"] = "running"
        t0 = nxt = time.perf_counter()
        k = miss = late = tipped = 0
        volt = 7.4
        while run["on"]:
            if seconds and time.perf_counter() - t0 > seconds:
                why = "time is up"
                break
            g, up, age = body_imu()
            if age > 0.25:
                why = "the balance sensor went quiet"
                break
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))
            tipped = tipped + 1 if tilt > MAX_TILT else 0
            if tipped >= 5:                         # a real fall lasts; one odd reading does not
                why, fall = f"Ted tipped over ({tilt:.0f} degrees)", True
                break
            with lock:
                if not run["on"]:
                    break
                rs = read_pos_speed()
                if rs is None:
                    miss += 1
                    if miss > 5:
                        why, fall = "a motor stopped answering", True
                        break
                else:
                    miss = 0
                    last = rs
                q, qd = last if rs is None else rs
                cmd = run["cmd"]
                tgt = P.step(np.array(g), -np.array(up), np.array(cmd), q, qd)
                send_targets(tgt)
                if k % 50 == 25 and not MOCK:
                    try:
                        v, c, _ = ph.read1ByteTxRx(port, bus(1 + (k // 50) % 10), ADDR_VOLT)
                        volt = v / 10 if c == 0 and v else volt
                    except IndexError:
                        pass
            log.append([time.perf_counter() - t0, *g, *up, *cmd, *q, *qd, *tgt, volt])
            if volt < MIN_VOLT:
                why = f"the battery is low ({volt:.1f} V)"
                break
            k += 1
            nxt += P.dt
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                late += 1
                nxt = time.perf_counter()
            if k % 25 == 0:
                run["hz"], run["volt"], run["tilt"] = k / (time.perf_counter() - t0), volt, tilt
        run["late"] = late
    except Exception as e:
        why, fall = f"error: {e!r}", True
    finally:
        with lock:
            if fall:
                for i in IDS:
                    relax(i)
            else:
                for i in IDS:
                    if i in goal:
                        wr2(i, ADDR_TORQUE_LIMIT, POLICY_TORQUE)
                        wr1(i, ADDR_ACC, ACC)
                        wr2(i, ADDR_SPEED, SPEED)
        was_relaxed = not goal
        run["on"], run["note"] = False, "Last run: " + why
        if log:
            d = CAL.parent / "runs"
            d.mkdir(exist_ok=True)
            name = f"run-{time.strftime('%Y%m%d-%H%M%S')}"
            np.save(d / f"{name}.npy", np.array(log, np.float32))
            (d / f"{name}.txt").write_text(f"{why}; sensor rejects {imu and imu.rejects[-10:]}, restarts {imu and imu.restarts}\n")
        if not fall and not was_relaxed and not run["limp"]:
            ramp({1: 0, 2: 0, 3: -31.5, 4: 63, 5: -31.5, 6: 0, 7: 0, 8: -31.5, 9: 63, 10: -31.5}, 1.0)


PAGE = (Path(__file__).parent / "calib_page.html").read_text()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, ctype="application/json"):
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(PAGE, "text/html; charset=utf-8")
        if self.path == "/state":
            return self.send(state())
        if self.path == "/live":
            return self.send(live())
        if self.path in ("/twin", "/twin/"):
            return self.send((TWIN / "twin.html").read_text(), "text/html; charset=utf-8")
        if self.path == "/twin/model.json":
            return self.send((TWIN / "model.json").read_text())
        if self.path == "/twin/mesh.bin":
            body = (TWIN / "mesh.bin").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            return self.wfile.write(body)
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        cmd, i = req.get("cmd"), req.get("id")
        cal = load_cal()
        moving = cmd in ("hold", "hold_all", "nudge", "set_zero", "goto")
        if moving and not cal.get("offsets_stored"):
            return self.send({"error": "Store offsets first."})
        res = {"ok": True}
        if cmd == "test":
            if not cal.get("offsets_stored"):
                return self.send({"error": "Store offsets first."})
            threading.Thread(target=test, args=(i,), daemon=True).start()
            return self.send(res)
        if cmd == "pose":
            if not cal.get("offsets_stored"):
                return self.send({"error": "Store offsets first."})
            targets = {int(k): float(v) for k, v in req["targets"].items()}
            threading.Thread(target=ramp, args=(targets, float(req.get("seconds", 2.0))), daemon=True).start()
            return self.send(res)
        if cmd == "store_offsets":
            res["result"] = store_offsets()
            return self.send(res)
        if cmd == "policy":
            bad = policy_ready()
            if bad:
                return self.send({"error": bad})
            run.update(on=True, limp=False, cmd=(float(req.get("vx", 0)), 0.0, float(req.get("wz", 0))), note="starting", hz=0.0)
            threading.Thread(target=policy_loop, args=(float(req.get("seconds", 0)),), daemon=True).start()
            return self.send(res)
        if cmd == "policy_cmd":
            run["cmd"] = (max(-.12, min(.12, float(req.get("vx", 0)))), 0.0, max(-1, min(1, float(req.get("wz", 0)))))
            return self.send(res)
        if cmd == "policy_stop":
            run["on"] = False
            return self.send(res)
        if cmd == "imu_yaw":
            global mount_yaw
            cal["imu_yaw"] = mount_yaw = float(req["deg"])
            save_cal(cal)
            return self.send(res)
        if run["on"] and cmd != "relax_all" and not (MOCK and cmd.startswith("mock_")):
            return self.send({"error": "The policy is running. Press Stop first."})
        if cmd == "relax_all":
            run["limp"], run["on"] = True, False          # limp: the policy must not stiffen Ted again on its way out
        if cmd in ("relax_all", "relax", "set", "match", "undo_match", "set_motors"):
            stop_ramps()
        with lock:
            if cmd == "relax_all":
                for j in IDS:
                    relax(j)
            elif cmd == "set":
                if not cal.get("offsets_stored"):
                    res = {"error": "Store offsets first."}
                else:
                    set_sim(i, float(req["deg"]))
            elif cmd == "relax":
                relax(i)
            elif cmd == "hold":
                hold(i)
            elif cmd == "hold_all":
                for j in IDS:
                    hold(j)
            elif cmd == "nudge":
                nudge(i, float(req["deg"]))
            elif cmd == "shift_zero":
                m = shift_zero(i, float(req["deg"]))
                res = {"error": m} if m else res
            elif cmd == "match":
                res = match({int(k): float(v) for k, v in req["corr"].items()})
            elif cmd == "mock_imu" and MOCK:
                mock_up[:] = req["up"]
            elif cmd == "mock_push" and MOCK:      # tests only: turn a pretend motor by hand
                ph.t[req["bus"]]["raw"] = (ph.t[req["bus"]]["raw"] + req["steps"]) % STEPS
            elif cmd == "set_motors":
                res = set_motors({int(k): v for k, v in req["found"].items()})
            elif cmd == "undo_match":
                res = undo_match()
            elif cmd == "sign":
                set_sign(i, req["sign"])
                load_signs()
            elif cmd == "goto":
                goto(i, float(req["deg"]))
            elif cmd == "set_zero":
                set_zero(i)
            else:
                res = {"error": f"unknown {cmd}"}
        self.send(res)


if __name__ == "__main__":
    if MOCK:                      # start the pretend Ted from the recorded zeros, standing straight
        for k, z in load_cal()["raw_zero"].items():
            ph.t[int(k)].update({"raw": z["raw"], ADDR_OFS: enc_ofs(z.get("offset", 0))})
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # a restart (pkill) also turns torque off below
    load_map()
    load_signs()
    mount_yaw = mount()
    print(f"Board on {port_name}. Open http://localhost:8771/twin (3D) or http://localhost:8771 (zero tuning)")
    try:
        ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("TED_PORT", 8771))), H).serve_forever()
    finally:
        with lock:
            for j in IDS:
                wr1(j, ADDR_TORQUE, 0)
        print("Torque off on all servos.")
