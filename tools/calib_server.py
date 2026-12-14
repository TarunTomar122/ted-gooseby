"""Ted's zero-pose fine-tuning page: http://localhost:8771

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

from servo_id import (ADDR_ACC, ADDR_GOAL, ADDR_LOCK, ADDR_MAX, ADDR_MIN, ADDR_OFS, ADDR_POS,
                      ADDR_SPEED, ADDR_TEMP, ADDR_TORQUE, ADDR_VOLT, TED_IDS, open_bus)

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "calibration_zero.json"
ADDR_TORQUE_LIMIT, ADDR_LOAD = 48, 60
MID, STEPS = 2048, 4096
TORQUE_LIMIT = 300          # of 1000
SPEED, ACC = 150, 10        # steps/s (~13 deg/s), gentle acceleration
# Sim joint ranges (rad, sim/biped.xml), made symmetric because servo direction may be flipped, + 5 deg margin.
SIM_RANGE = {"hip yaw": 0.4363, "hip roll": 0.6109, "hip pitch": 2.0071, "knee": 1.4835, "ankle": 1.0036}
IDS = list(range(1, 11))

port, ph, port_name = open_bus()
lock = threading.Lock()
goal = {}                   # id -> goal while held


def limit_steps(i):
    joint = TED_IDS[i].split(" ", 1)[1]
    return int((SIM_RANGE[joint] + math.radians(5)) * STEPS / (2 * math.pi))


def enc_ofs(v):             # sign-magnitude, sign in bit 11
    return (abs(v) & 0x7FF) | (0x800 if v < 0 else 0)


def dec_ofs(r):
    return -(r & 0x7FF) if r & 0x800 else (r & 0x7FF)


def rd2(i, a, tries=4):
    for _ in range(tries):
        try:
            v, c, _ = ph.read2ByteTxRx(port, i, a)
            if c == 0:
                return v
        except IndexError:                # short reply (e.g. right after an EEPROM write)
            pass
        time.sleep(0.03)
    return None


def wr1(i, a, v):
    ph.write1ByteTxRx(port, i, a, v)


def wr2(i, a, v):
    ph.write2ByteTxRx(port, i, a, v)


def load_cal():
    return json.loads(CAL.read_text())


def save_cal(cal):
    CAL.write_text(json.dumps(cal, indent=2))


def write_offset(i, ofs):
    """Torque must be off. Writes offset and the angle limits around the middle."""
    lim = limit_steps(i)
    wr1(i, ADDR_LOCK, 0)
    wr2(i, ADDR_OFS, enc_ofs(ofs))
    wr2(i, ADDR_MIN, MID - lim)
    wr2(i, ADDR_MAX, MID + lim)
    wr1(i, ADDR_LOCK, 1)
    time.sleep(0.15)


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


def set_zero(i):
    cal = load_cal()
    was_held = i in goal
    wr1(i, ADDR_TORQUE, 0)
    goal.pop(i, None)
    time.sleep(0.05)
    p = rd2(i, ADDR_POS)
    old = dec_ofs(rd2(i, ADDR_OFS) or 0)
    c = cal["raw_zero"][str(i)].get("conv", 1)
    new = old + c * (p - MID)
    write_offset(i, new)
    cal["raw_zero"][str(i)]["offset"] = new
    cal["raw_zero"][str(i)]["raw"] = (p + c * old) % STEPS
    save_cal(cal)
    if was_held:
        hold(i)


HINT = {"hip yaw": "toes turn towards Ted's left", "hip roll": "foot swings out to Ted's left",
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
                v, _, _ = ph.read1ByteTxRx(port, i, ADDR_VOLT)
                t, _, _ = ph.read1ByteTxRx(port, i, ADDR_TEMP)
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
        if cmd == "store_offsets":
            res["result"] = store_offsets()
            return self.send(res)
        with lock:
            if cmd == "relax_all":
                for j in IDS:
                    relax(j)
            elif cmd == "relax":
                relax(i)
            elif cmd == "hold":
                hold(i)
            elif cmd == "hold_all":
                for j in IDS:
                    hold(j)
            elif cmd == "nudge":
                nudge(i, float(req["deg"]))
            elif cmd == "sign":
                set_sign(i, req["sign"])
            elif cmd == "goto":
                goto(i, float(req["deg"]))
            elif cmd == "set_zero":
                set_zero(i)
            else:
                res = {"error": f"unknown {cmd}"}
        self.send(res)


if __name__ == "__main__":
    print(f"Board on {port_name}. Open http://localhost:8771")
    try:
        ThreadingHTTPServer(("127.0.0.1", 8771), H).serve_forever()
    finally:
        with lock:
            for j in IDS:
                wr1(j, ADDR_TORQUE, 0)
        print("Torque off on all servos.")
