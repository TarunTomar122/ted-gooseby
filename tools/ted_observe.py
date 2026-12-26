"""Watch Ted without touching him: a strictly read-only server for the live 3D page.

    python tools/ted_observe.py            # http://127.0.0.1:8771/twin
    python tools/ted_observe.py --once     # print every motor's settings as JSON, then exit

It only ever asks the servos to READ registers. It never writes one: no torque, goal, speed or setting, not at start and
not on exit, so motors that are holding keep holding. It does not start the balance sensor. Stop calib_server.py first
(it uses the same port and the same servo wires); this refuses to open the servo board while port 8771 is taken.

GET /live, /readback, /policies, /twin, /twin/model.json, /twin/mesh.bin. Anything else is refused.
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from servo_id import TED_IDS, open_bus

ROOT = Path(__file__).resolve().parent.parent
CAL = Path(os.environ.get("TED_CAL", ROOT / "calibration_zero.json"))
POLICY_DIR = Path(os.environ.get("TED_POLICIES", ROOT / "policies"))
TWIN = Path(__file__).resolve().parent / "twin"
ADDRESS = ("127.0.0.1", 8771)
MID, STEPS = 2048, 4096
SIM_JOINT = {1: "l_hip_yaw", 2: "l_hip_roll", 3: "l_hip_pitch", 4: "l_knee", 5: "l_ankle",
             6: "r_hip_yaw", 7: "r_hip_roll", 8: "r_hip_pitch", 9: "r_knee", 10: "r_ankle"}
FAULTS = {1: "voltage", 2: "angle sensor", 4: "temperature", 8: "current", 32: "overload"}
NOTE = "Read only: watching, no motor commands"
SNAPSHOT = "Register values at the time of reading. A snapshot, not tested under motion."
LIVE_EVERY, READBACK_EVERY = 0.1, 2.0       # seconds; however many pages are open, the servos are not asked more often


def word(d, k):
    return d[k] | d[k + 1] << 8


def load_cal(path):
    """Joint number -> {bus, sign, offset, raw} from the calibration file. Raises ValueError if it cannot be trusted."""
    zero = json.loads(Path(path).read_text())["raw_zero"]
    cal = {}
    for i in TED_IDS:
        z = zero[str(i)]
        cal[i] = {"bus": z.get("bus", i), "sign": z.get("sign"), "offset": z.get("offset"), "raw": z.get("raw")}
        if type(cal[i]["bus"]) is not int or not 0 <= cal[i]["bus"] <= 253 or cal[i]["sign"] not in (1, -1, None):
            raise ValueError(f"bad motor number or sign for joint {i}")
    if len({c["bus"] for c in cal.values()}) != len(cal):
        raise ValueError("two joints have the same motor number")
    return cal


class Cached:
    """Calls fn at most once per `every` seconds; simultaneous callers share the one answer."""

    def __init__(self, fn, every):
        self.fn, self.every, self.lock, self.at, self.value = fn, every, threading.Lock(), None, None

    def __call__(self):
        with self.lock:
            if self.at is None or time.monotonic() - self.at >= self.every:
                self.value, self.at = self.fn(), time.monotonic()
            return self.value


class Observer:
    def __init__(self, port, ph, cal):
        self.port, self.ph, self.cal, self.lock = port, ph, cal, threading.Lock()
        self.live = Cached(self._live, LIVE_EVERY)
        self.readback = Cached(self._readback, READBACK_EVERY)

    def read(self, bus, addr, n, tries=1):
        """Exactly n register bytes from one servo: (bytes, status, ""), or (None, None, why) if no complete reply came.
        The only place that talks to the servos."""
        why = ""
        for _ in range(tries):
            with self.lock:
                try:
                    self.port.ser.reset_input_buffer()      # a late reply must not be taken for this one
                    d, comm, status = self.ph.readTxRx(self.port, bus, addr, n)
                    if comm == 0 and len(d) == n:
                        return list(d), status, ""
                    why = f"no valid reply (code {comm})" if comm else f"partial reply ({len(d)} of {n} bytes)"
                except Exception as e:                      # short packet in the SDK, or the USB cable came out
                    self.port.is_using = False              # the SDK leaves its own busy flag set in that case
                    why = f"{type(e).__name__}: {e}"
        return None, None, why

    def deg(self, i, steps):
        """Joint angle in the twin's degrees; None if it was not read, is out of range, or its direction is unknown."""
        sign = self.cal[i]["sign"]
        if steps is None or steps >= STEPS or sign is None:
            return None
        return round(sign * (steps - MID) * 360 / STEPS, 2)

    def _live(self):
        joints = []
        for i, c in self.cal.items():
            p, status, why = self.read(c["bus"], 56, 2)
            s = None
            if p:                                           # no answer: do not wait for the same servo twice
                s, st, why = self.read(c["bus"], 40, 4)     # torque on, acceleration, goal
                status |= st or 0
            joints.append({"id": i, "bus": c["bus"], "sign": c["sign"], "joint": SIM_JOINT[i],
                           "deg": self.deg(i, p and word(p, 0)), "held": s and s[0] == 1,
                           "goal": self.deg(i, word(s, 2)) if s and s[0] == 1 else None,
                           "status": status, "error": why or None})
        return {"t": time.time(), "mock": False, "read_only": True, "up": None, "gyro": None, "imu_yaw": None,
                "imu_stats": None, "imu_ready": False, "imu": "unavailable: not started by the read-only server",
                "run": {"on": False, "note": NOTE, "hz": None, "volt": None, "cmd": None, "late": None, "policy": None},
                "full_speed": None, "can_undo": False, "joints": joints}

    def _readback(self):
        servos = []
        for i, c in self.cal.items():
            errors, status = {}, []

            def get(name, addr, n):
                d, st, why = self.read(c["bus"], addr, n, tries=2)
                if d is None:
                    errors[name] = why
                    return [None] * n
                status.append(st)
                return d
            gains, ctl = get("gains", 21, 3), get("control", 40, 10)
            now, caps = get("present", 56, 8), get("acceleration cap", 85, 2)
            w = lambda d, k: None if d[k] is None else word(d, k)
            bits = None
            if status:
                bits = 0
                for s in status:
                    bits |= s
            pos = w(now, 0)
            servos.append({
                "id": i, "name": TED_IDS[i], "joint": SIM_JOINT[i], "bus": c["bus"], "sign": c["sign"],
                "cal": {"raw_zero": c["raw"], "offset": c["offset"]},
                "position": pos, "deg": self.deg(i, pos), "torque_enable": ctl[0], "acc": ctl[1], "goal": w(ctl, 2),
                "speed": w(ctl, 6), "torque_limit": w(ctl, 8), "max_acc": caps[0], "acc_mult": caps[1],
                "p": gains[0], "d": gains[1], "i": gains[2],
                "volt": None if now[6] is None else now[6] / 10, "temp": now[7],
                "status": bits, "faults": None if bits is None else [n for b, n in FAULTS.items() if bits & b],
                "errors": errors})
        return {"t": time.time(), "read_only": True, "note": SNAPSHOT, "imu": "unavailable: not started by the read-only server",
                "cal_file": CAL.name, "complete": not any(s["errors"] for s in servos), "servos": servos}


def policies():
    """Same list as calib_server.py: policies/<name>/policy.npz with an optional info.json. For information only."""
    out = []
    for f in sorted(POLICY_DIR.glob("*/policy.npz")):
        try:
            info = json.loads((f.parent / "info.json").read_text())
        except (OSError, ValueError):
            info = {}
        out.append({"name": f.parent.name, "title": f.parent.name, "note": "", "order": 99, "vx": .08, "back": -.06, "wz": .6, **info})
    return sorted(out, key=lambda p: (p["order"], p["name"]))


FILES = {"/twin": ("observe.html", "text/html; charset=utf-8"), "/twin/": ("observe.html", "text/html; charset=utf-8"),
         "/twin/model.json": ("model.json", "application/json"), "/twin/mesh.bin": ("mesh.bin", "application/octet-stream")}


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if code == 405:
                self.send_header("Allow", "GET")
            self.end_headers()
            self.wfile.write(body)
        except OSError:                                     # the page was closed meanwhile
            self.close_connection = True

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        data = {"/live": self.server.observer.live, "/readback": self.server.observer.readback, "/policies": policies}
        if path in data:
            return self.reply(200, data[path]())
        if path in FILES:
            name, ctype = FILES[path]
            try:
                return self.reply(200, (TWIN / name).read_bytes(), ctype)
            except FileNotFoundError:
                return self.reply(404, {"error": f"{name} is missing"})
        self.reply(404, {"error": "not found"})

    def refuse(self):
        self.close_connection = True
        self.reply(405, {"error": "This server is read only."})

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = refuse


class Server(ThreadingHTTPServer):
    daemon_threads = True
    observer = None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["--once"]):
        sys.exit(__doc__)
    try:
        cal = load_cal(CAL)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        sys.exit(f"Cannot use the calibration file {CAL}: {type(e).__name__}: {e}")
    try:                                    # before the servo board: two programs on the same wires garble each other
        server = Server(ADDRESS, Handler)
    except OSError as e:
        sys.exit(f"Port {ADDRESS[1]} is not free ({e}). Stop calib_server.py first; if this server is already running, "
                 f"open http://127.0.0.1:{ADDRESS[1]}/readback. The servo board was not opened.")
    with server:
        port, ph, name = open_bus()
        server.observer = Observer(port, ph, cal)
        if argv:
            print(json.dumps(server.observer.readback(), indent=2))
            return
        print(f"Read only. Board on {name}. Open http://127.0.0.1:{ADDRESS[1]}/twin", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass                            # nothing to undo: no servo was changed


if __name__ == "__main__":
    main()
