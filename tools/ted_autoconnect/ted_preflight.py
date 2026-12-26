"""Boot check for ted-live.service: exit 0 only when it is safe to start calib_server.py.

A normal start of calib_server.py writes a permanent (EEPROM) setting to any motor whose max_acc does not read 254, and a
motor that does not answer counts as that. The service sets TED_AUTO_START=1, so there it only reads and refuses instead.
To catch trouble before the server opens anything, this first reads every motor with the read-only ted_observe.py --once, and passes only if,
twice in a row, all 10 motors answer completely, all are loose (torque off) and all have max_acc 254. Any other result
exits 1 and systemd tries again later. It writes nothing to the motors and stops no other program: while another server
has port 8771, ted_observe.py refuses before it opens the servo board, so this fails too.

Install next to ted_observe.py, in the release's tools/ directory.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEVICES = ("/dev/ttyAMA0", "/dev/i2c-8")       # servo board, balance sensor (bno085.py uses bus 8)
OBSERVE = Path(__file__).resolve().parent / "ted_observe.py"
JOINTS, MAX_ACC = set(range(1, 11)), 254
READS, GAP, TIMEOUT = 2, 2.0, 20            # good reads needed in a row, seconds between them, seconds for one read


def problem(report):
    """Why the server must not start, or None. Anything missing or unexpected is a problem."""
    if not isinstance(report, dict) or not isinstance(report.get("servos"), list):
        return "no motor list in the reply"
    servos = report["servos"]
    if not all(isinstance(s, dict) for s in servos):
        return "bad motor entry"
    ids = [s.get("id") for s in servos]
    if len(ids) != len(JOINTS) or any(type(i) is not int for i in ids) or set(ids) != JOINTS:
        return f"expected motors 1-10 once each, got {ids}"
    bad = []
    for s in servos:
        if s.get("errors") != {}:
            bad.append(f"{s['id']}: incomplete reply")
        elif type(s.get("torque_enable")) is not int or s["torque_enable"] != 0:
            bad.append(f"{s['id']}: torque is not off ({s.get('torque_enable')})")
        elif type(s.get("max_acc")) is not int or s["max_acc"] != MAX_ACC:
            bad.append(f"{s['id']}: max_acc is {s.get('max_acc')}, not {MAX_ACC}")
    if bad:
        return "motor " + "; ".join(bad)
    return None if report.get("complete") is True else "report is not marked complete"


def read_motors():
    r = subprocess.run([sys.executable, str(OBSERVE), "--once"], stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, timeout=TIMEOUT)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-300:] or f"ted_observe.py exited with {r.returncode}")
    return json.loads(r.stdout)


def check(read=read_motors, sleep=time.sleep, exists=os.path.exists):
    missing = [d for d in DEVICES if not exists(d)]
    if missing:
        return "missing " + ", ".join(missing)
    for n in range(READS):
        if n:
            sleep(GAP)                      # motors still powering up can answer once and then drop out
        try:
            why = problem(read())
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            why = f"{type(e).__name__}: {e}"
        if why:
            return why
    return None


if __name__ == "__main__":
    why = check()
    if why:
        sys.exit(f"Not ready, server not started: {why}")
    print("All 10 motors answer, torque off, max_acc 254. Starting the server.")
