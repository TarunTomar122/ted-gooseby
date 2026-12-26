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
import secrets
import threading
import time
from collections import deque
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
ROBOT = os.environ.get("TED_ROBOT", "v1")            # which body this is: "v1", or "v2" (assembled 26 Dec 2026)
if ROBOT == "v2":
    SIM_RANGE = {"hip yaw": 0.3491, "hip roll": 0.3840, "hip pitch": 1.7453, "knee": 1.4835, "ankle": 1.0036}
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
                    stepmax = max(1, (r[ADDR_SPEED] or 3400) * 0.02)   # 0 = no limit, ~5.2 rad/s
                    r["raw"] = (r["raw"] + max(-stepmax, min(stepmax, d))) % STEPS
                r[ADDR_POS] = int(round(r["raw"] - ofs)) % STEPS

    def ping(self, port, i):
        return 0, (0 if i in self.t else -6), 0

    def read1ByteTxRx(self, port, i, a):
        return (self.t[i].get(a, 0), 0, 0) if i in self.t else (0, -6, 0)

    read2ByteTxRx = read1ByteTxRx

    def readTxRx(self, port, i, a, n):       # only the block read_settings() asks for
        if i not in self.t or (a, n) != (ADDR_TORQUE, 10):
            return [], -6, 0
        r = self.t[i]
        w = lambda k: [r.get(k, 0) & 0xFF, r.get(k, 0) >> 8]
        return [r[ADDR_TORQUE], r.get(ADDR_ACC, 0), *w(ADDR_GOAL), 0, 0, *w(ADDR_SPEED), *w(ADDR_TORQUE_LIMIT)], 0, 0

    def write1ByteTxRx(self, port, i, a, v):
        if i in self.t:
            self.t[i][a] = v
            if a == ADDR_OFS:
                self.t[i][ADDR_POS] = int(round(self.t[i]["raw"] - dec_ofs(v))) % STEPS
        return 0, 0

    write2ByteTxRx = write1ByteTxRx


MOCK = os.environ.get("TED_MOCK") == "1"
AUTO_START = os.environ.get("TED_AUTO_START") == "1"     # started by ted-live.service at boot: real motors only, checked by reading
if AUTO_START and MOCK:
    sys.exit("TED_AUTO_START=1 never runs a pretend Ted. Unset TED_MOCK.")
if not MOCK:
    try:
        port, ph, port_name = open_bus()
    except SystemExit as e:
        if AUTO_START:
            raise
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

# Who may move the motors. Web requests run side by side, so every claim below is made while holding `lock`:
#   - run["busy"]: a walk owns all motors from the moment it is accepted until its last move is over. Nothing else may move
#     or re-tune a motor meanwhile; only Relax all, Stop, Balance and held steering get through.
#   - owner[joint]: the newest move (slider, test, pose...) of a joint. A worker that is no longer the owner gives up.
#   - halt: replaced by Relax all, Stop and a fall. A request that came in before that and was still waiting is refused.
owner, halt = {}, object()


def claim(joints=IDS):
    """A new move of these joints: any older one that is still running or waiting to start gives up."""
    me = object()
    owner.update(dict.fromkeys(joints, me))
    return me


def owns(me, joints):
    return all(owner.get(j) is me for j in joints)


def halt_now(limp):
    """Stop the walk and refuse every waiting request; with limp, also end every move and forbid the walk to stiffen Ted."""
    global halt
    halt = object()
    if limp:
        run["limp"] = True
        claim()
    run["on"] = False                           # first, and without waiting for anything
    steer_close()


# Steering: arrow keys and direction buttons, only while held down; both send policy_keys, and nothing else makes Ted walk.
# The page may steer only with the token /live shows (run["steer_id"], "" = not now) and a seq above every one
# before it. The token changes whenever an old key message must no longer count: a new walk, Stop, Relax all, a button, or
# keys that went quiet. With no key down it also ages, so a first key press that was stuck on the way cannot move Ted long
# after: /live hands out a new one every STEER_FRESH, and keys refuse one older than STEER_STALE. Refusing later than
# renewing means a press just before the next /live still counts. A key that is down never loses its token to age.
# steer_lock is only ever held for a few assignments, never while talking to a motor or waiting for
# `lock`, so keys cannot hold up a stop.
steer_lock = threading.Lock()
STEER_HOLD = 1.0                                    # s a held key counts without a new message. Was 0.35: his Wi-Fi sometimes goes quiet for up to 0.9 s (17 Dec 2026)
STEER_FRESH, STEER_STALE = 2.0, 3.0                 # s an idle token lasts: until /live renews it, until keys refuse it
STAND = (0.0, 0.0, 0.0)                             # ask for balance. Only a key or button held down asks for more, see steer_keys
HOLD_TO_WALK = "Ted only walks while you hold a key or button. Press Balance first, then hold an arrow. If you see no hold buttons, reload the page."


def steer_new(token):
    """Call with steer_lock held. Whatever was asked for before ends here: the command becomes zero."""
    run.update(cmd=STAND, steer_id=token, steer_seq=0, steer_until=None, steer_at=time.monotonic())


def steer_open(caps):
    with steer_lock:
        if run["on"]:
            run["steer_caps"] = caps
            steer_new(secrets.token_hex(8))


def steer_close():
    with steer_lock:
        steer_new("")


def steer_check(idle=STEER_STALE):
    """Call with steer_lock held: lets go of a key that has gone quiet, and replaces a token unused for `idle` seconds."""
    if not run.get("steer_id"):
        return
    until = run.get("steer_until")
    if time.monotonic() >= (run["steer_at"] + idle if until is None else until):
        steer_new(secrets.token_hex(8))


def steer_now():
    """The command for this policy step."""
    with steer_lock:
        steer_check()
        return run["cmd"]


def steer_keys(req):
    """One message from the held arrow keys or direction buttons: a change, a repeat while held, or zero on release."""
    for k in ("vx", "wz"):
        if k not in req:
            raise ValueError(f"{k} must be a number.")
    (vx, _, wz), seq, token = walk_cmd(req), req.get("seq"), req.get("steer_id")
    if type(seq) is not int or not 0 < seq < 2 ** 53:       # JavaScript cannot count past that
        raise ValueError("seq must be a whole number above 0.")
    with steer_lock:
        steer_check()
        if not run["on"] or not run.get("steer_id"):
            raise ValueError("Ted is not taking steering now.")
        if token != run["steer_id"] or seq <= run["steer_seq"]:
            raise ValueError("Old steering message.")
        ahead, back, turn = run["steer_caps"]
        vx, wz = max(-back, min(ahead, vx)), max(-turn, min(turn, wz))
        now = time.monotonic()
        if run["steer_until"] is not None:          # idle time counts from the release; a zero while idle renews nothing
            run["steer_at"] = now
        run.update(cmd=(vx, 0.0, wz), steer_seq=seq, steer_until=now + STEER_HOLD if vx or wz else None)


def relax_all():
    """Torque off everywhere, and nothing that was already running or waiting may turn it on again. Returns the joints that
    never answered. Halts twice: at once, so whoever has the bus lets go soon, and again with the bus, so a walk that was
    accepted in between is ended too."""
    halt_now(True)
    with lock:
        halt_now(True)
        return relax_every()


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


def wr1(i, a, v):           # 0 = the servo answered
    return ph.write1ByteTxRx(port, bus(i), a, v)[0]


def wr2(i, a, v):
    return ph.write2ByteTxRx(port, bus(i), a, v)[0]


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
    """Call with the lock held."""
    cal = load_cal()
    out = {}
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


WAKE_TORQUE = 60            # of 1000


def wake(ids):
    """Switch loose motors on at 6 % torque, holding where they are, before they get more. On 26 Dec V2's motor 8 had goal =
    present and still pushed at its limit until its power was cut: at 30 % that threw the leg 75 degrees. At 6 % it showed
    full load within 0.1 s, before it moved. Returns "" or what is wrong; the motors it switched on are then loose again.
    Call with the lock held."""
    new, bad = {}, ""
    for i in ids:
        if i in goal:
            continue
        p = rd2(i, ADDR_POS)
        if p is None:
            bad = f"{label(i)} did not answer"
            break
        new[i] = p
        for wr, a, v in ((wr2, ADDR_TORQUE_LIMIT, WAKE_TORQUE), (wr1, ADDR_ACC, ACC), (wr2, ADDR_SPEED, SPEED), (wr2, ADDR_GOAL, p)):
            wr(i, a, v)
        if rd2(i, ADDR_TORQUE_LIMIT) != WAKE_TORQUE or rd2(i, ADDR_GOAL) != p:
            bad = f"{label(i)} did not take its settings"
            break
        wr1(i, ADDR_TORQUE, 1)
    t = time.monotonic()
    while new and not bad and time.monotonic() - t < 0.3:
        for i, p in new.items():
            load, now = rd2(i, ADDR_LOAD), rd2(i, ADDR_POS)
            if load is not None and now is not None and (load & 0x3FF) >= 50 and abs(now - p) <= 8:
                bad = f"{label(i)} pushes although it is told to stay. Hold Ted, switch his power off for 10 seconds, then on"
                break
        time.sleep(0.02)
    for i in new:
        if bad:
            wr1(i, ADDR_TORQUE, 0)
        else:
            wr2(i, ADDR_TORQUE_LIMIT, TORQUE_LIMIT)
            goal[i] = new[i]
    if bad:
        print("Not switched on:", bad)
    return bad


def hold(i):
    if i not in goal:
        bad = wake([i])
        if bad:
            raise MotorTrouble(bad)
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


def relax_every():
    """All motors loose. Each one gets its message even if another fails, and a second one if it did not answer.
    Returns the joints that never answered."""
    left = list(IDS)
    for _ in range(2):
        bad = []
        for i in left:
            goal.pop(i, None)
            try:
                ok = wr1(i, ADDR_TORQUE, 0) == 0
            except Exception:
                ok = False
            if not ok:
                bad.append(i)
        left = bad
    return left


def label(i):
    return f"{TED_IDS[i]} (motor {bus(i)})"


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


def save_zero(ids):
    """Jig or pins (19 Dec): Ted is held at true zero by a physical reference, motors loose. Make the pose right now the
    zero of each joint in ids. Keeps the same backup as match(), so undo_match() puts it back. Never by eye."""
    if goal:
        return {"error": "Press Relax all first, then save."}
    ids = [i for i in ids if i in IDS]
    if not ids:
        return {"error": "No joints given."}
    CAL.with_name(f"{CAL.stem}.before-match-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(CAL.read_text())
    for i in ids:
        set_zero(i)
    return {"ok": True, "saved": len(ids)}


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


def test(i, me):
    """Move to +TEST_DEG, wait, come back to 0 and keep holding. me: the claim on this joint; once lost, nothing moves."""
    for deg, wait in ((TEST_DEG, 2.5), (0, 0)):
        with lock:
            if not owns(me, [i]):
                return
            goto(i, deg)
        time.sleep(wait)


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
    for i in IDS:
        with lock:                      # one motor at a time, so Relax all never waits for all ten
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
        time.sleep(0.001)
    return {"rows": rows, "offsets_stored": cal.get("offsets_stored")}


# ---- live 3D page -------------------------------------------------------------------------------
SIM_JOINT = {1: "l_hip_yaw", 2: "l_hip_roll", 3: "l_hip_pitch", 4: "l_knee", 5: "l_ankle",
             6: "r_hip_yaw", 7: "r_hip_roll", 8: "r_hip_pitch", 9: "r_knee", 10: "r_ankle"}
TWIN = Path(__file__).parent / "twin"               # the page
BODY = Path(__file__).parent / "twin_v2" if ROBOT == "v2" else TWIN      # the 3D body and joint ranges it shows
SIM_LIMITS = {}                         # sim joint name -> (lo, hi) in degrees, from tools/twin/model.json
try:
    for b in json.loads((BODY / "model.json").read_text())["bodies"]:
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


def sync_read(g):
    """One sync read with nothing left over from the last one. (The SDK stops at the first motor that fails and keeps the
    OLD numbers of that motor and all after it, and isAvailable() still says yes.)"""
    for k in g.data_dict:
        g.data_dict[k] = []
    quiet_bus()
    try:
        g.txRxPacket()
    except IndexError:
        pass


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
    sync_read(sync)
    return {i: (sync.getData(bus(i), ADDR_POS, 2) if sync.isAvailable(bus(i), ADDR_POS, 2) else None) for i in IDS}


def sim_deg(i, p):
    return None if p is None else round(signs[i] * (p - MID) * 360 / STEPS, 2)


def set_sim(i, deg):
    """Hold joint i at a sim angle (degrees), clamped to the sim joint range."""
    lo, hi = SIM_LIMITS.get(SIM_JOINT[i], (-90, 90))
    deg = max(lo, min(hi, deg))
    goto(i, signs[i] * deg)


def ramp(targets, seconds, ok=lambda: True, me=None):
    """Move the given joints (id -> sim deg) together, smoothly, over `seconds`. A newer move of one of them, or ok()
    turning false, ends this one. me: the claim made when the move was asked for; without it, it is claimed here.
    Returns "" when done, else why not."""
    if me is None:
        with lock:
            me = claim(targets)
    for _ in range(3):
        with lock:
            now = positions()
        if all(now[i] is not None for i in targets):
            break
        time.sleep(0.02)
    now = {i: goal.get(i) if now[i] is None else now[i] for i in targets}      # no answer: start from where it is held
    for i in targets:
        if now[i] is None:                          # never guess: starting from 0 would make the leg jump
            return f"{label(i)} did not answer"
    start = {i: sim_deg(i, now[i]) for i in targets}
    with lock:
        if not owns(me, targets) or not ok():
            return "the move was interrupted"
        bad = wake(targets)
    if bad:
        return bad
    n = max(1, int(seconds / 0.05))
    for k in range(1, n + 1):
        a = k / n
        a = a * a * (3 - 2 * a)          # smooth start and stop
        with lock:
            if not owns(me, targets) or not ok():   # checked inside the lock, or a Relax all just before it would be undone
                return "the move was interrupted"
            for i, t in targets.items():
                set_sim(i, start[i] + a * (t - start[i]))
        time.sleep(0.05)
    return ""


def live():
    if run["on"] and len(run_live) == 10:
        p = dict(run_live)
    else:
        with lock:
            p = positions()
    g, up, age = body_imu()
    with steer_lock:                                # a token and the seq that belongs to it
        steer_check(STEER_FRESH)
        steer = {"steer_id": run.get("steer_id", ""), "steer_seq": run.get("steer_seq", 0)}
    return {"t": time.time(), "mock": MOCK, "robot": ROBOT, "getup": getup_file().exists(), "up": up if age < 0.5 else None, "gyro": g, "imu_yaw": mount_yaw, "imu_stats": imu and [imu.count, imu.errors, imu.restarts, imu.quiet, len(imu.rejects)], "imu_ready": mount_yaw is not None or MOCK,
            "run": {k: run.get(k) for k in ("on", "note", "hz", "volt", "cmd", "late", "policy")} | steer, "full_speed": motor_info["full_speed"], "can_undo": bool(backups()),
            "joints": [{"id": i, "bus": bus(i), "sign": signs[i], "joint": SIM_JOINT[i], "deg": sim_deg(i, p[i]), "held": i in goal,
                        "goal": sim_deg(i, goal.get(i))} for i in IDS]}


# ---- balance sensor and walking policy -------------------------------------------------------------
imu = None
if not MOCK:
    try:
        from bno085 import BNO085
        imu = BNO085().start()
    except Exception as e:                         # no sensor: the page still works, the policy is refused
        print("No balance sensor:", e)
POLICY_DIR = Path(os.environ.get("TED_POLICIES", ROOT / "policies"))


def steer_caps(name):
    """The most the arrow keys may ask of this style: (forward m/s, backward m/s, turn rad/s), none below 0."""
    info = next(p for p in policies() if p["name"] == name)

    def cap(v, most):
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        return max(0.0, min(most, float(v))) if ok else 0.0
    back = info["back"]
    return cap(info["vx"], .18), cap(-back if isinstance(back, (int, float)) else None, .18), cap(info["wz"], 1.0)


def policies():
    """Every walking style on this machine: policies/<name>/policy.npz, with an optional info.json
    {title, note, order, vx, back, wz}; the first one is the default."""
    out = []
    for f in sorted(POLICY_DIR.glob("*/policy.npz")):
        info = {}
        try:
            info = json.loads((f.parent / "info.json").read_text())
        except (OSError, ValueError):
            pass
        out.append({"name": f.parent.name, "title": f.parent.name, "note": "", "order": 99, "vx": .08, "back": -.06, "wz": .6, **info})
    out = [p for p in out if p.get("robot", "v1") == ROBOT]          # a V1 walk would throw V2 over, and the other way round
    return sorted(out, key=lambda p: (p["order"], p["name"]))


# The servo ramps its own speed up and down. Register 41 sets how hard (x 0.15 rad/s^2); 0 does NOT mean "no limit", it
# falls back to register 86 x 85, and the factory 85 = 50 is only ~7.7 rad/s^2. In the twin that alone turns a walk into
# a shuffle on the spot (15 Dec 2026). 254 in both is what LeRobot uses on these servos: ~39 rad/s^2.
ADDR_MAX_ACC, FULL_ACC = 85, 254
motor_info = {"full_speed": None, "regs": {}}


def rd1(i, a):
    for _ in range(6):
        quiet_bus()
        try:
            v, c, _ = ph.read1ByteTxRx(port, bus(i), a)
            if c == 0:
                return v
        except IndexError:
            pass
        time.sleep(0.02)
    return None


def motor_setup():
    """With every motor loose: note each motor's settings, then allow full acceleration. Keeps the old values in
    motor_settings.before.json next to the calibration file."""
    names = {21: "P", 22: "D", 23: "I", 41: "acc", 48: "torque", 85: "max_acc", 86: "acc_mult"}
    bad = []
    with lock:
        for i in IDS:
            wr1(i, ADDR_TORQUE, 0)
        for i in IDS:
            motor_info["regs"][i] = {n: (rd2(i, a) if a == 48 else rd1(i, a)) for a, n in names.items()}
        keep = CAL.with_name("motor_settings.before.json")
        if not keep.exists() and not MOCK:
            keep.write_text(json.dumps(motor_info["regs"], indent=1))
        for i in IDS:
            if motor_info["regs"][i]["max_acc"] != FULL_ACC:
                ok = store(i, ADDR_LOCK, 0, 1) and store(i, ADDR_MAX_ACC, FULL_ACC, 1)
                store(i, ADDR_LOCK, 1, 1)
                if not ok:
                    bad.append(i)
    motor_info["full_speed"] = not bad
    print("Motor settings found:", json.dumps(motor_info["regs"]))
    print("Full acceleration " + (f"NOT confirmed on motors {bad}" if bad else "confirmed on all motors"))


def auto_start_check():
    """motor_setup() for a start at boot: reads only, writes nothing. Exits unless all ten motors answer, are loose and
    already allow full acceleration."""
    bad = [] if len({bus(i) for i in IDS}) == len(IDS) else ["two joints share one servo ID in the calibration file"]
    with lock:
        for i in IDS:
            got = motor_info["regs"][i] = {"torque_on": rd1(i, ADDR_TORQUE), "max_acc": rd1(i, ADDR_MAX_ACC)}
            if got != {"torque_on": 0, "max_acc": FULL_ACC}:
                bad.append(f"{label(i)} {got}")
    if bad:
        sys.exit(f"Not started, nothing was written. Every motor must read torque_on 0 and max_acc {FULL_ACC}: " + "; ".join(bad))
    motor_info["full_speed"] = True
    print("Automatic start: all motors loose, full acceleration confirmed, nothing written.")


ADDR_SYNC_POS, POLICY_TORQUE, MAX_TILT, MIN_VOLT = 56, int(os.environ.get("TED_TORQUE", 1000)), 40.0, 6.0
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


# Opt-in (TED_WALK_MONITOR=1): the sync read also brings every motor's load, voltage, temperature and status (registers
# 56-65 in one reply). Before a walk one bad sample is enough: no start above START_MAX degrees. During a walk a motor at
# STOP_TEMP makes all motors loose, but only after HOT_LEN readings in a row (2 s): these motors send single false
# readings (68, 70, 60 and 84 C on 15 Dec 2026, with 27-31 C right before or after), and a real one heats over seconds.
# A fault the motor itself reports still stops the walk at once.
WALK_MONITOR = os.environ.get("TED_WALK_MONITOR") == "1"
START_MAX, STOP_TEMP, MONITOR_LEN, HOT_LEN = 50, 60, 10, 100
hot_run = {}                                        # joint -> how many bad temperatures in a row
# Servo IDs in the order that read asks them. 9 before 8: in 1..10 order some replies of 9 (right knee) came back damaged.
MONITOR_ORDER = (1, 2, 3, 4, 5, 6, 7, 9, 8, 10)


class MotorTrouble(Exception):
    """A motor is too hot, gives no sane temperature or reports a fault."""


def watch_motors(blocks, too_hot):
    """blocks: joint -> its registers 56-65, only of motors that answered just now. Notes the highest temperatures and
    raises MotorTrouble if any motor is at too_hot or more, or has an impossible temperature (0, over 125), for HOT_LEN
    readings in a row (at once before a walk), or has a fault."""
    seen, bad = run.setdefault("monitor", {"max_temp_c": {}}), {}
    for i, d in blocks.items():
        temp, status = d[7], d[9]
        wrong = []
        if not 0 < temp <= 125:
            wrong.append(f"gives an invalid temperature ({temp})")
        else:
            seen["max_temp_c"][TED_IDS[i]] = max(temp, seen["max_temp_c"].get(TED_IDS[i], 0))
            if temp >= too_hot:
                wrong.append(f"is too hot ({temp} C)")
        hot_run[i] = hot_run.get(i, 0) + 1 if wrong else 0
        if wrong and too_hot == STOP_TEMP and hot_run[i] < HOT_LEN:
            if hot_run[i] == 1:
                seen.setdefault("odd_temps", []).append([TED_IDS[i], temp])
            wrong = []
        if status & ~1:                             # bit 1, voltage, is left to MIN_VOLT, as in SERVO_FAULTS
            wrong.append(faults(status) or f"reports an unknown fault (status {status})")
        if wrong:
            bad[i] = " and ".join(wrong)
    if bad:
        seen["trouble"] = {label(i): {"load": blocks[i][4] | blocks[i][5] << 8, "volt": blocks[i][6] / 10,
                                      "temp_c": blocks[i][7], "status": blocks[i][9]} for i in bad}
        raise MotorTrouble("; ".join(f"{label(i)} {m}" for i, m in bad.items()))


def read_pos_speed(too_hot=STOP_TEMP):
    """Positions (rad) and speeds (rad/s) of all joints in sim signs, from one sync read. None if a servo is missing.
    With WALK_MONITOR it raises MotorTrouble for any motor that answered with trouble, also if another one is missing."""
    if MOCK:
        if WALK_MONITOR:
            t = {i: ph.t[bus(i)] for i in IDS}
            watch_motors({i: [0, 0, 0, 0, r[ADDR_LOAD] & 0xFF, r[ADDR_LOAD] >> 8, r[ADDR_VOLT], r[ADDR_TEMP], 0, r.get(65, 0)]
                          for i, r in t.items()}, too_hot)
        return [signs[i] * (ph.t[bus(i)][ADDR_POS] - MID) * 2 * math.pi / STEPS for i in IDS], [0.0] * 10
    from scservo_sdk import GroupSyncRead
    if run.get("sync") is None:
        run["sync"] = GroupSyncRead(port, ph, ADDR_SYNC_POS, MONITOR_LEN if WALK_MONITOR else 4)
        for i in MONITOR_ORDER if WALK_MONITOR else IDS:
            run["sync"].addParam(i)
    g = run["sync"]
    run["lost"] = None
    sync_read(g)
    if WALK_MONITOR:                                # first, so a hot motor counts even if a later one did not answer
        watch_motors({i: g.data_dict[bus(i)] for i in IDS if len(g.data_dict[bus(i)]) == MONITOR_LEN}, too_hot)
    try:
        lost = [k for k in g.data_dict if not g.isAvailable(k, ADDR_SYNC_POS, g.data_length)]
        if lost:                                    # the first one failed; the ones after it were not heard
            run["lost"] = next(i for i in IDS if bus(i) == lost[0])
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
    """Why a walk cannot start now, or None. Call with the lock held and claim the walk before letting it go."""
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


def number(req, k):
    """req[k] as a plain number, 0 if it is missing. Raises ValueError, in words for the page, for anything else."""
    v = req.get(k, 0)
    try:
        x = math.nan if isinstance(v, bool) else float(v)
    except (TypeError, ValueError, OverflowError):
        x = math.nan
    if not math.isfinite(x):
        raise ValueError(f"{k} must be a number.")
    return x


def walk_cmd(req):
    """The walking command asked for, (vx, 0, wz), kept within the steering limits: 0.18 m/s and 1 rad/s."""
    vx, wz = number(req, "vx"), number(req, "wz")
    return max(-.18, min(.18, vx)), 0.0, max(-1.0, min(1.0, wz))


# Faults the servo itself reports in every reply (bit 1, voltage, is left to MIN_VOLT: a full battery may set it).
SERVO_FAULTS = {2: "an angle sensor fault", 4: "overheating", 8: "too much current", 32: "overload"}
# Opt-in trial, not yet proven: before the first policy target, write acceleration 254 again, three times over all motors.
WALK_ACC_REPEAT = os.environ.get("TED_WALK_ACC_REPEAT") == "1"
ACC_SWEEPS, ACC_GAP = 3, 0.03


def faults(status):
    """The faults in a servo's status byte, in words, or ""."""
    hurt = [t for b, t in SERVO_FAULTS.items() if status & b]
    return "reports " + " and ".join(hurt) if hurt else ""


def differs(got, want):
    return ", ".join(f"{k} is {got[k]}, not {v}" for k, v in want.items() if got[k] != v)


def read_settings(i):
    """What motor i is really set to now: registers 40-49 in one reply, plus its acceleration cap. None if no good reply."""
    try:
        quiet_bus()
        d, c, status = ph.readTxRx(port, bus(i), ADDR_TORQUE, 10)
        if c != 0 or len(d) != 10:
            return None
        quiet_bus()
        cap, c, _ = ph.read1ByteTxRx(port, bus(i), ADDR_MAX_ACC)
        if c != 0:
            return None
    except Exception:
        return None
    w = lambda k: d[k] | d[k + 1] << 8
    return {"torque on": d[0], "acceleration": d[1], "goal": w(2), "speed": w(6), "torque limit": w(8),
            "acceleration cap": cap, "status": status}


def set_motion(joints, torque, acc, speed, stopped, also=None, tries=3):
    """Write speed, acceleration and torque limit, then read them back from every motor; only motors that do not match are
    written again, with the same values, `tries` rounds at most. `also`: settings that are checked but never written.
    The lock is let go between motors so Relax all gets in. Returns ({joint: what is wrong}, {joint: last readback})."""
    want = {"torque limit": torque, "acceleration": acc, "speed": speed, **(also or {})}
    left, seen, bad = list(joints), {}, {}
    for _ in range(tries):
        for i in left:
            with lock:
                if stopped():
                    return {}, seen
                for wr, a, v in ((wr2, ADDR_TORQUE_LIMIT, torque), (wr1, ADDR_ACC, acc), (wr2, ADDR_SPEED, speed)):
                    try:
                        wr(i, a, v)                 # the answer does not matter: only the readback below counts
                    except Exception:
                        pass
            time.sleep(0.001)
        bad = {}
        for i in left:
            with lock:
                if stopped():
                    return {}, seen
                got = seen[i] = read_settings(i)
            time.sleep(0.001)
            if got is None:
                bad[i] = "did not answer the settings check"
                continue
            if also and faults(got["status"]):
                return {i: faults(got["status"])}, seen      # its own protection: do not push on
            if differs(got, want):
                bad[i] = differs(got, want)
        left = list(bad)
        if not left:
            break
    return bad, seen


def repeat_acc(settings, stopped):
    """Write only the acceleration again, ACC_SWEEPS times over all motors, at least ACC_GAP after the writes before it.
    `settings`: the readback set_motion() just confirmed. Each motor must still read exactly that, goal included, and report
    no fault, right before and right after its write. Nothing is tried twice: the first trouble ends it. The lock is let go
    between motors. Returns ({joint: what is wrong}, [per sweep {joint: {"before": readback, "after": readback}}])."""
    sweeps = []

    def check(i, seen, when):
        got = seen[when] = read_settings(i)
        if got is None:
            return f"did not answer {when} the repeated acceleration"
        return faults(got["status"]) or differs(got, {k: v for k, v in settings[i].items() if k != "status"})

    for _ in range(ACC_SWEEPS):
        t = time.perf_counter() + ACC_GAP
        while (left := t - time.perf_counter()) > 0:
            if stopped():
                return {}, sweeps
            time.sleep(min(left, 0.005))
        sweeps.append({})
        for i in settings:
            with lock:
                if stopped():
                    return {}, sweeps
                seen = sweeps[-1][i] = {}
                wrong = check(i, seen, "before")
                if stopped():                       # Stop and Relax all win, also over a fault
                    return {}, sweeps
                if not wrong:
                    try:
                        c, status = ph.write1ByteTxRx(port, bus(i), ADDR_ACC, FULL_ACC)
                        wrong = "did not confirm the repeated acceleration" if c != 0 else faults(status)
                    except Exception:
                        wrong = "did not confirm the repeated acceleration"
                    wrong = wrong or check(i, seen, "after")
                if wrong:
                    return ({} if stopped() else {i: wrong}), sweeps
            time.sleep(0.001)
    return {}, sweeps


class Follow:
    """Spots a joint that grossly and persistently does not follow its targets. Plain error is no use: in the twin healthy
    walks reach 28 degrees of it. Each sign must last HOLD fresh readings in a row (0.2 s):
      - the joint is over 20 degrees outside EVERY target of the last 0.2 s (lag alone stays inside): stop;
      - over the last 0.7 s the targets moved over 15 degrees and the joint under a fifth of that: only a warning (`slow`,
        `worst`) while the joint still really moves, a stop if it also moved under ALIVE in the last 0.5 s (a jam).
    Movement is measured on smoothed readings (the middle three of five), so jitter or one odd reading is not movement.
    The price: a joint that keeps creeping by more than ALIVE is pushed for as long as the walk lasts. ALIVE sits
    between half a degree of jitter and the slow joints in six saved walks (1 degree already stopped two of those)."""
    FAR, ASKED, SHARE, HOLD, WINDOW, LAG = math.radians(20), math.radians(15), 0.2, 10, 35, 10
    ALIVE, RECENT = math.radians(0.75), 20

    def __init__(self):
        self.raw, self.mean, self.q = deque(maxlen=self.LAG), deque(maxlen=self.WINDOW), deque(maxlen=self.WINDOW)
        self.smooth = deque(maxlen=self.WINDOW)
        self.far, self.still, self.peak = [0] * 10, [0] * 10, [0.0] * 10
        self.low, self.fine = [0] * 10, [0] * 10
        self.slow, self.worst = set(), {}           # joints to warn about now; and each one's biggest shortfall so far

    def sent(self, tgt):
        self.raw.append([float(t) for t in tgt])
        last = list(self.raw)[-5:]
        self.mean.append([sum(t[j] for t in last) / len(last) for j in range(10)])     # ignore jitter

    def check(self, q):
        """q: a FRESH reading, taken after the last sent(). Returns (joint number, what is wrong) if the walk must stop."""
        self.q.append([float(v) for v in q])
        if len(self.q) >= 5:
            self.smooth.append([sum(sorted(r[j] for r in list(self.q)[-5:])[1:4]) / 3 for j in range(10)])
        if not self.raw:
            return None
        for j in range(10):
            v, t = self.q[-1][j], [r[j] for r in self.raw]
            self.peak[j] = max(self.peak[j], abs(v - t[-1]))
            off = max(v - max(t), min(t) - v)
            self.far[j] = self.far[j] + 1 if len(t) == self.LAG and off > self.FAR else 0
            m, p = [r[j] for r in self.mean], [r[j] for r in self.smooth] or [v]
            asked, moved, recent = max(m) - min(m), max(p) - min(p), p[-self.RECENT:]
            low = len(m) == self.WINDOW and asked > self.ASKED and moved < self.SHARE * asked
            self.low[j], self.fine[j] = (self.low[j] + 1, 0) if low else (0, self.fine[j] + 1)
            self.still[j] = self.still[j] + 1 if low and max(recent) - min(recent) < self.ALIVE else 0
            d = math.degrees
            if self.far[j] >= self.HOLD:
                return j + 1, f"is not following: at {d(v):.0f} degrees, asked for {d(t[-1]):.0f}"
            if self.still[j] >= self.HOLD:
                return j + 1, f"is not following: asked to move {d(asked):.0f} degrees, moved {d(moved):.0f}"
            if self.low[j] >= self.HOLD:
                w = self.worst.setdefault(j + 1, {"times": 0, "readings": 0, "asked_deg": 0.0, "moved_deg": 0.0})
                w["times"] += j + 1 not in self.slow
                w["readings"] += 1
                self.slow.add(j + 1)
                if d(asked - moved) > w["asked_deg"] - w["moved_deg"]:
                    w.update(asked_deg=round(d(asked), 1), moved_deg=round(d(moved), 1))
            elif self.fine[j] >= self.HOLD:
                self.slow.discard(j + 1)
        return None

    def warning(self, joints):
        """One line about these joints ("" if there are none)."""
        return "; ".join(f"{label(i)} moves less than asked (at worst {self.worst[i]['moved_deg']:.0f} of "
                         f"{self.worst[i]['asked_deg']:.0f} degrees)" for i in sorted(joints))


def policy_thread(seconds, name):
    try:
        policy_loop(seconds, name)
    finally:
        with lock:
            run["on"] = run["busy"] = False


def monitor_refuses():
    """Why the motors are not fit to start, or "". Reads only. A lost reply is asked for again twice; a bad one never."""
    for _ in range(3):
        try:
            with lock:
                if read_pos_speed(START_MAX + 1):
                    return ""
        except MotorTrouble as e:
            return str(e)
    return (label(run["lost"]) if run.get("lost") else "a motor") + " did not give its temperature"


def stay_here():
    """Stop was pressed on the way to the crouch: every held joint's goal becomes where it is now, so nothing moves on."""
    with lock:
        if run["limp"]:
            return
        now = positions()
        for i in list(goal):
            if now[i] is not None:
                try:
                    wr2(i, ADDR_GOAL, now[i])
                    goal[i] = now[i]
                except IndexError:                  # short reply; this joint stops at its last small step instead
                    pass


def policy_loop(seconds, name):
    """Crouch, check every motor's settings, then run the policy at 50 Hz until stopped. Any trouble ends it: a fall or a
    lost motor makes Ted loose; a quiet sensor, low battery or the time limit makes him hold the crouch; a motor with wrong
    settings or one that is jammed or far off makes him stay as he is, slow again, with no move back to the crouch. A motor
    that moves, but less than asked, is only a warning. Stop before the first step also makes him stay as he is.
    With WALK_MONITOR: motors unfit at the start mean nothing is written at all; heat or a motor fault later makes Ted loose."""
    import numpy as np

    log, why, fall = [], "stopped", False
    fault = stuck = None                            # fault: stay put afterwards. stuck: the joint that did not follow
    refused = False                                 # by the motor monitor, before anything was written
    full = False                                    # every motor confirmed full speed and torque
    info, follow, missed, late = {}, Follow(), 0, 0
    try:
        from rl_forward import load_policy
        P = load_policy(POLICY_DIR / name / "policy.npz")
        caps = steer_caps(name)
        if WALK_MONITOR:
            info["monitor"] = run["monitor"] = {"max_temp_c": {}}
            hot_run.clear()
            bad = monitor_refuses()
            if bad:
                refused, why = True, f"did not start: {bad}"
                fault = why
                return
        run["note"] = "getting into the crouch"
        bad = ramp({i: math.degrees(P.default[i - 1]) for i in IDS}, 2.5, lambda: run["on"])
        if bad:
            if run["on"]:
                why = fault = f"could not get into the crouch: {bad}"
            else:
                stay_here()
            return
        t_end = time.time() + 6                     # wait for every joint to arrive
        rs = None
        while time.time() < t_end and run["on"]:
            with lock:
                rs = read_pos_speed()
            if rs and max(abs(a - b) for a, b in zip(rs[0], P.default)) < math.radians(6):
                break
            time.sleep(0.1)
        else:
            if run["on"]:
                far = max(IDS, key=lambda i: abs(rs[0][i - 1] - P.default[i - 1])) if rs else run.get("lost")
                why = fault = "Ted could not reach the crouch" + (f": {label(far)} " + ("is furthest off" if rs else "did not answer") if far else "")
            else:
                stay_here()
            return
        run["note"] = "checking the motors"
        wrong, info["settings"] = set_motion(IDS, POLICY_TORQUE, FULL_ACC, 0,     # speed 0 = as fast as it can; the policy limits its own
                                             lambda: not run["on"], {"torque on": 1, "acceleration cap": FULL_ACC})
        info["acceleration start"] = {"variant": "REPEAT" if WALK_ACC_REPEAT else "BASE"}
        if WALK_ACC_REPEAT and not wrong and run["on"]:
            wrong, info["acceleration start"]["sweeps"] = repeat_acc(info["settings"], lambda: not run["on"])
        if wrong:
            why = fault = "did not start walking: " + "; ".join(f"{label(i)} {m}" for i, m in wrong.items())
            fall = WALK_MONITOR and any(m.startswith("reports ") for m in wrong.values())      # a motor fault: loose
            return
        if not run["on"]:
            return
        for _ in range(3):                          # where he is now, not before the check
            with lock:
                last = read_pos_speed()
            if last:
                break
        else:
            why = fault = "did not start walking: " + (label(run["lost"]) if run.get("lost") else "a motor") + " did not answer"
            return
        full = True
        P.reset(last[0])
        run["note"] = "running"
        t0 = nxt = time.perf_counter()
        k = miss = tipped = 0
        warned = set()                              # the joints in the note now
        volt = 7.4
        steer_open(caps)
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
                if rs is None:                      # never steer on old numbers: no policy step, Ted keeps his last targets
                    miss, missed = miss + 1, missed + 1
                    if miss > 5:
                        why, fall = (label(run["lost"]) if run.get("lost") else "a motor") + " stopped answering", True
                        break
                else:
                    miss = 0
                    lag = follow.check(rs[0])
                    if lag:
                        stuck, why = lag[0], f"{label(lag[0])} {lag[1]}"
                        fault = why
                        break
                    if follow.slow != warned:       # only a change is news; the walk goes on
                        for i in follow.slow - warned:
                            if "first_s" not in follow.worst[i]:
                                follow.worst[i]["first_s"] = round(time.perf_counter() - t0, 2)
                                print("Warning:", follow.warning([i]))
                        warned = set(follow.slow)
                        run["note"] = "running" + ("; warning: " + follow.warning(warned) if warned else "")
                    q, qd = rs
                    cmd = steer_now()
                    tgt = P.step(np.array(g), -np.array(up), np.array(cmd), q, qd)
                    send_targets(tgt)
                    follow.sent(tgt)
                if k % 50 == 25 and not MOCK:
                    try:
                        v, c, _ = ph.read1ByteTxRx(port, bus(1 + (k // 50) % 10), ADDR_VOLT)
                        volt = v / 10 if c == 0 and v else volt
                    except IndexError:
                        pass
            if rs is not None:                      # a lost reading leaves a gap in the log's time, not a made-up row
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
    except MotorTrouble as e:
        why, fall = str(e), True
        fault = why
    except Exception as e:
        why, fall = f"error: {e!r}", True
    finally:
        steer_close()                               # whatever ended the walk, before the last moves
        unsure = {}
        if fall:
            left = relax_all()
            if left:
                info["no answer when relaxed"] = [label(i) for i in left]
                why += "; SWITCH THE POWER OFF, no answer from " + ", ".join(map(label, left))
        elif not refused:
            if stuck:
                with lock:
                    if not run["limp"]:             # stop it pushing: its goal becomes where it is now
                        quiet_bus()
                        p = rd2(stuck, ADDR_POS, tries=2)
                        if p is not None:
                            wr2(stuck, ADDR_GOAL, p)
                            goal[stuck] = p
                        info["stuck motor"] = {"position": p, **(read_settings(stuck) or {}), "load": rd2(stuck, ADDR_LOAD, tries=1)}
            # Posing speed again. Full torque only stays if he was walking with it; before that he held the crouch with less.
            unsure, info["settings after"] = set_motion([i for i in IDS if i in goal], POLICY_TORQUE if full else TORQUE_LIMIT,
                                                        ACC, SPEED, lambda: run["limp"])
            if unsure:
                why += "; not slowed down again: " + "; ".join(f"{label(i)} {m}" for i, m in unsure.items())
        was_relaxed = not goal
        slow = follow.warning(i for i in follow.worst if i != stuck)
        run["on"], run["note"] = False, "Last run: " + why + ("; warning: " + slow if slow else "")
        info.update(fault=fault, steps=len(log), late=late, missed_reads=missed,
                    peak_error_deg={TED_IDS[i]: round(math.degrees(follow.peak[i - 1]), 1) for i in IDS},
                    slow_joints={label(i): w for i, w in sorted(follow.worst.items())})
        try:                                        # a full disk must not stop the rest
            d = CAL.parent / "runs"
            d.mkdir(exist_ok=True)
            stem = f"run-{time.strftime('%Y%m%d-%H%M%S')}"
            if log:
                np.save(d / f"{stem}.npy", np.array(log, np.float32))
            (d / f"{stem}.txt").write_text(f"policy {name}; torque {POLICY_TORQUE}; full acceleration at start-up {motor_info['full_speed']}; {why}; sensor rejects {imu and imu.rejects[-10:]}, restarts {imu and imu.restarts}\n"
                                           f"details {json.dumps(info)}\n")
        except OSError as e:
            print("Could not save the run log:", e)
        if full and not fall and not fault and not unsure and not was_relaxed and not run["limp"]:
            rest = {i: math.degrees(P.default[i - 1]) for i in IDS} if ROBOT == "v2" else {
                1: 0, 2: 0, 3: -31.5, 4: 63, 5: -31.5, 6: 0, 7: 0, 8: -31.5, 9: 63, 10: -31.5}
            ramp(rest, 1.0, lambda: not run["limp"])


# ---- experimental get-up (added 18 Dec 2026; opt-in from the page, never started by anything else) ----------------------
# The scripted face-down / side get-up plus a bounded residual policy, trained in simulation only
# (reports/getup_1218/residual). Only from face-down or a side; refused on his back, sitting or anything unclear.
# Safety: motors unfit at the start (heat, faults) mean nothing is written; then every joint is held where it is and only
# then given full torque. Ted goes loose on Stop, Relax all, a quiet balance sensor, a lost motor, a motor fault or heat
# (watch_motors), a joint at 80 % load or more for 1.5 s (before the servo's own cut-out after 2 s), any error, and the time
# limit. Only when he has stood upright for 1 s does he keep his torque and move to the crouch.
GETUP_DIR = Path(__file__).parent / "getup"
GETUP_LOAD_PCT, GETUP_LOAD_LEN = 80.0, 75          # % of full load, readings in a row (1.5 s at 50 Hz)
GETUP_SPARE, GETUP_MAX = 3.0, 12.0                  # s after the motion's own length; s at most in all
GETUP_MAX_V2 = 40.0                                 # V2's way up takes ~11 s (sit, kneel on one knee, stand, small catching steps) and he may try 3 times
GETUP_REST = 30.0                                   # s between attempts, so hot motors can cool
GETUP_UP_LEN = 50                                   # readings within 15 degrees of upright (1 s) to count as up
getup_last = {"end": 0.0}


def getup_module():
    if str(GETUP_DIR) not in sys.path:
        sys.path.insert(0, str(GETUP_DIR))
    if ROBOT == "v2":                               # V2 has its own learned get-up (26 Dec): getup_v2.py + getup_v2.npz
        import getup_v2
        return getup_v2
    import getup_ted
    return getup_ted


def getup_file():
    return GETUP_DIR / ("getup_v2.npz" if ROBOT == "v2" else "getup_ted.npz")


def getup_check():
    """What the get-up would do now, from the balance sensor alone. Reads nothing from the motors."""
    if not getup_file().exists():
        return {"ok": False, "message": "No get-up is installed for this Ted. Help him up by hand."}
    try:
        gt = getup_module()
    except Exception as e:
        return {"ok": False, "message": f"The get-up is not installed: {e!r}"}
    g, up, age = body_imu()
    if age > 0.2:
        return {"ok": False, "message": "The balance sensor is not answering."}
    ok, route, msg = gt.classify(up, g)
    return {"ok": ok, "route": route, "message": msg, "up": [round(v, 3) for v in up]}


def getup_thread(route):
    try:
        getup_loop(route)
    finally:
        getup_last["end"] = time.monotonic()
        with lock:
            run["on"] = run["busy"] = False


def getup_loop(route):
    import numpy as np

    log, why, loose, refused, stood = [], "stopped", True, False, False
    info, hot, low = {"route": route}, [0] * 10, 0
    try:
        G = getup_module().GetUp(getup_file())
        info["monitor"] = run["monitor"] = {"max_temp_c": {}}
        hot_run.clear()
        bad = monitor_refuses()
        if bad:
            refused, why = True, f"did not start: {bad}"
            return
        run["note"] = "get-up: holding where he lies"
        with lock:
            if not run["on"]:
                return
            for i in IDS:                           # torque on at the present position: nothing moves yet
                hold(i)
        wrong, info["settings"] = set_motion(IDS, POLICY_TORQUE, FULL_ACC, 0, lambda: not run["on"],
                                             {"torque on": 1, "acceleration cap": FULL_ACC})
        if not wrong and WALK_ACC_REPEAT and run["on"]:
            wrong, _ = repeat_acc(info["settings"], lambda: not run["on"])
        if wrong:
            why = "did not start: " + "; ".join(f"{label(i)} {m}" for i, m in wrong.items())
            return
        for _ in range(3):
            with lock:
                last = read_pos_speed()
            if last:
                break
        else:
            why = "did not start: " + (label(run["lost"]) if run.get("lost") else "a motor") + " did not answer"
            return
        g, up, age = body_imu()
        ok, now_route, msg = getup_module().classify(up, g)
        if not ok or now_route != route:
            why = f"did not start: Ted moved ({msg})"
            return
        G.start(route, last[0])
        limit = min(GETUP_MAX_V2, G.max_time) if ROBOT == "v2" else min(GETUP_MAX, G.duration + GETUP_SPARE)
        info["limit_s"] = round(limit, 2)
        run["note"] = f"get-up from {msg}"
        t0 = nxt = time.perf_counter()
        k = miss = upk = 0
        while run["on"]:
            if time.perf_counter() - t0 > limit:
                why = f"time is up ({limit:.0f} s) and he is not up"
                break
            g, up, age = body_imu()
            if age > 0.25:
                why = "the balance sensor went quiet"
                break
            with lock:
                if not run["on"]:
                    break
                rs = read_pos_speed()               # with WALK_MONITOR: heat or a motor fault raises MotorTrouble
                if rs is None:
                    miss += 1
                    if miss > 5:
                        why = (label(run["lost"]) if run.get("lost") else "a motor") + " stopped answering"
                        break
                else:
                    miss = 0
                    loads, volts, sync_ = [], [], run.get("sync")
                    for n, i in enumerate(IDS):          # registers 56-65 of this read: load 60-61, voltage 62
                        d = (sync_.data_dict.get(bus(i)) or []) if sync_ is not None else []
                        pct = ((d[4] | d[5] << 8) & 0x3FF) / 10 if len(d) == MONITOR_LEN else 0.0
                        loads.append(pct)
                        if len(d) == MONITOR_LEN and d[6]:
                            volts.append(d[6] / 10)
                        hot[n] = hot[n] + 1 if pct >= GETUP_LOAD_PCT else 0
                    over = [IDS[n] for n in range(10) if hot[n] >= GETUP_LOAD_LEN]
                    if over:
                        why = f"{label(over[0])} pushed at {GETUP_LOAD_PCT:.0f} % load or more for {GETUP_LOAD_LEN / 50:.1f} s"
                        break
                    low = low + 1 if volts and min(volts) < MIN_VOLT else 0
                    if low >= 25:
                        why = f"the battery is low ({min(volts):.1f} V)"
                        break
                    tgt = G.step(np.array(up), np.array(g), np.array(rs[0]), np.array(rs[1]))
                    send_targets(tgt)
                    log.append([time.perf_counter() - t0, *g, *up, *rs[0], *rs[1], *tgt, *loads, G.phase])
            upk = upk + 1 if up[2] > math.cos(math.radians(15)) and getattr(G, "may_finish", True) else 0      # V2 also sits upright halfway
            if upk >= GETUP_UP_LEN:
                why, stood, loose = f"he is up ({time.perf_counter() - t0:.1f} s)", True, False
                break
            k += 1
            nxt += 0.02
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()
            if k % 25 == 0:
                run["hz"] = k / (time.perf_counter() - t0)
    except MotorTrouble as e:
        why = str(e)
    except Exception as e:
        why = f"error: {e!r}"
    finally:
        if refused:
            pass                                    # nothing was written
        elif loose or run["limp"]:
            left = relax_all()
            if left:
                why += "; SWITCH THE POWER OFF, no answer from " + ", ".join(map(label, left))
        run["on"], run["note"] = False, "Last get-up: " + why + ("" if stood or refused else " (motors loose)")
        info.update(why=why, steps=len(log), stood=stood)
        try:
            d = CAL.parent / "runs"
            d.mkdir(exist_ok=True)
            stem = f"getup-{time.strftime('%Y%m%d-%H%M%S')}"
            if log:
                np.save(d / f"{stem}.npy", np.array(log, np.float32))
            (d / f"{stem}.txt").write_text(f"get-up {route}; torque {POLICY_TORQUE}; {why}\ndetails {json.dumps(info)}\n"
                                           "columns: t, gyro 3, up 3, q 10, qd 10, target 10, load % 10, phase\n")
        except OSError as e:
            print("Could not save the get-up log:", e)
        if stood and not run["limp"]:               # up: posing speed again, then the walking crouch, as after a walk
            set_motion([i for i in IDS if i in goal], POLICY_TORQUE, ACC, SPEED, lambda: run["limp"])
            rest = [0, 0, -25.8, 51.6, -25.8] * 2 if ROBOT == "v2" else [0, 0, -31.5, 63, -31.5] * 2
            ramp(dict(zip(range(1, 11), rest)), 1.0, lambda: not run["limp"])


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
        if self.path == "/getup_check":            # read-only: what the get-up would do from this pose
            return self.send(getup_check())
        if self.path == "/policies":               # only the styles that start_policy accepts
            return self.send([p for p in policies() if not p.get("marches_at_zero")])
        if self.path in ("/twin", "/twin/"):
            return self.send((TWIN / "twin.html").read_text(), "text/html; charset=utf-8")
        if self.path == "/twin/model.json":
            return self.send((BODY / "model.json").read_text())
        if self.path.split("?")[0] == "/twin/mesh.bin":
            body = (BODY / "mesh.bin").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            return self.wfile.write(body)
        self.send_error(404)

    def do_POST(self):
        seen = halt                                 # before anything that can wait: see `halt`
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        try:
            res = self.dispatch_command(str(req.get("cmd")), req.get("id"), req, seen)
        except MotorTrouble as e:                   # a motor that failed the check at switch-on
            res = {"error": str(e)}
        self.send(res)

    def dispatch_command(self, cmd, i, req, seen):
        global mount_yaw
        # These work at any time (the arrow keys only while they hold the token), and Relax all needs nothing but the bus.
        if cmd == "relax_all":
            left = relax_all()
            return {"error": "Switch the power off: no answer from " + ", ".join(map(label, left))} if left else {"ok": True}
        if cmd == "policy_stop":
            halt_now(False)
            with lock:                              # again, in case a walk was being accepted just now
                halt_now(False)
            return {"ok": True}
        if cmd == "policy_cmd":
            try:
                if any(walk_cmd(req)):              # it would go on with nobody holding anything (pages from before 15 Dec 2026)
                    return {"error": HOLD_TO_WALK}
            except ValueError as e:
                return {"error": str(e)}
            with steer_lock:
                steer_new(secrets.token_hex(8) if run.get("steer_id") else "")      # Balance beats keys still on their way
            return {"ok": True}
        if cmd == "policy_keys":
            try:
                steer_keys(req)
            except ValueError as e:
                return {"error": str(e)}
            return {"ok": True}
        one = cmd in ("set", "goto", "hold", "relax", "nudge", "set_zero", "shift_zero", "sign", "test")
        if one and i not in IDS:
            return {"error": f"no joint {i}"}
        res = {"ok": True}
        with lock:
            if not (MOCK and cmd.startswith("mock_")):
                if run["on"]:
                    return {"error": "The policy is already running." if cmd == "policy" else "The policy is running. Press Stop first."}
                if run.get("busy"):
                    return {"error": "Ted is still stopping. Try again in a moment."}
                if seen is not halt and cmd != "relax":
                    return {"error": "Ted was stopped just now. Try again."}
            if cmd in ("set", "goto", "hold", "hold_all", "nudge", "set_zero", "test", "pose") and not load_cal().get("offsets_stored"):
                return {"error": "Store offsets first."}
            if one:
                me = claim([i])
            elif cmd in ("hold_all", "store_offsets", "match", "save_zero", "undo_match", "set_motors"):
                claim()
            if cmd == "policy":
                return self.start_policy(req)
            if cmd == "getup":
                return self.start_getup(req)
            if cmd == "test":
                threading.Thread(target=test, args=(i, me), daemon=True).start()
            elif cmd == "pose":
                targets, seconds = {int(k): float(v) for k, v in req["targets"].items()}, float(req.get("seconds", 2.0))
                if not set(targets) <= set(IDS):
                    return {"error": "no such joint"}
                threading.Thread(target=ramp, args=(targets, seconds), kwargs={"me": claim(targets)}, daemon=True).start()
            elif cmd == "store_offsets":
                res["result"] = store_offsets()
            elif cmd == "imu_yaw":
                cal = load_cal()
                cal["imu_yaw"] = mount_yaw = float(req["deg"])
                save_cal(cal)
            elif cmd == "set":
                set_sim(i, float(req["deg"]))
            elif cmd == "relax":
                relax(i)
            elif cmd == "hold":
                hold(i)
            elif cmd == "hold_all":
                bad = wake(IDS)
                if bad:
                    return {"error": bad}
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
            elif cmd == "save_zero":                # jig / pins: {"cmd": "save_zero", "ids": [1..10]}
                res = save_zero([int(x) for x in req.get("ids", IDS)])
            elif cmd == "sign":
                set_sign(i, req["sign"])
                load_signs()
            elif cmd == "goto":
                goto(i, float(req["deg"]))
            elif cmd == "set_zero":
                set_zero(i)
            else:
                res = {"error": f"unknown {cmd}"}
        return res

    def start_getup(self, req):
        """Called with the lock held. Only the page's Get up button sends this, with the route it was shown."""
        if not load_cal().get("offsets_stored"):
            return {"error": "Store offsets first."}
        if mount_yaw is None and not MOCK:
            return {"error": "Set up the balance sensor first."}
        if not WALK_MONITOR:
            return {"error": "The get-up needs the motor monitor (TED_WALK_MONITOR=1)."}
        if time.monotonic() - getup_last["end"] < GETUP_REST:
            return {"error": f"Let the motors rest: wait {GETUP_REST - (time.monotonic() - getup_last['end']):.0f} s more."}
        c = getup_check()
        if not c["ok"]:
            return {"error": c["message"]}
        if req.get("route") != c["route"]:
            return {"error": "Ted moved since the check. Press Get up again."}
        claim()
        steer_close()
        run.update(on=True, busy=True, limp=False, policy="getup", cmd=STAND, note="get-up: starting", hz=0.0)
        try:
            threading.Thread(target=getup_thread, args=(c["route"],), daemon=True).start()
        except RuntimeError as e:
            run.update(on=False, busy=False, note=f"could not start: {e}")
            return {"error": run["note"]}
        return {"ok": True, "route": c["route"]}

    def start_policy(self, req):
        """Called with the lock held, so no other request can get between the checks and the claim."""
        bad = policy_ready()
        if bad:
            return {"error": bad}
        styles = policies()
        known = [p["name"] for p in styles if not p.get("marches_at_zero")]
        name = req.get("name") or (known[0] if known else None)
        if name is None:
            return {"error": "No walking style can be started: none is installed that stands still at zero command."}
        if name not in known:
            if any(p["name"] == name for p in styles):
                return {"error": f"{name} cannot be started: it keeps marching at zero command, so letting go of the keys would not stop its steps."}
            return {"error": f"No walking style called {name}."}
        try:
            cmd, seconds = walk_cmd(req), number(req, "seconds")     # seconds 0 = no time limit
        except ValueError as e:
            return {"error": str(e)}
        if seconds < 0:
            return {"error": "seconds cannot be negative."}
        if any(cmd):
            return {"error": HOLD_TO_WALK}
        walk = threading.Thread(target=policy_thread, args=(seconds, name), daemon=True)
        claim()                                     # ends a test or pose that is still going
        steer_close()                               # opens again once the policy itself runs
        run.update(on=True, busy=True, limp=False, policy=name, cmd=STAND, note="starting", hz=0.0)
        try:
            walk.start()
        except RuntimeError as e:                   # no thread: nobody else would ever give the motors back
            run.update(on=False, busy=False, note=f"could not start: {e}")
            return {"error": run["note"]}
        return {"ok": True}


if __name__ == "__main__":
    if MOCK:                      # start the pretend Ted from the recorded zeros, standing straight
        for k, z in load_cal()["raw_zero"].items():
            ph.t[int(k)].update({"raw": z["raw"], ADDR_OFS: enc_ofs(z.get("offset", 0))})
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # a restart (pkill) also turns torque off below
    load_map()
    load_signs()
    mount_yaw = mount()
    serve = lambda: ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("TED_PORT", 8771))), H)
    server = None
    if AUTO_START:
        server = serve()          # out here, not in the try below: a taken port must not end in a torque-off write
        auto_start_check()
    else:
        motor_setup()
    print(f"Board on {port_name}. Open http://localhost:8771/twin (3D) or http://localhost:8771 (zero tuning)")
    try:
        (server or serve()).serve_forever()
    finally:
        left = relax_all()                          # also ends a walk, test or pose that is still going
        print("Torque off on all servos." if not left else "SWITCH THE POWER OFF, no answer from " + ", ".join(map(label, left)))
