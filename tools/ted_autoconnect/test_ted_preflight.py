"""python3 test_ted_preflight.py    (fake motor reports only; no robot)"""
import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ted_preflight as p

GOOD = {"complete": True, "servos": [{"id": i, "errors": {}, "torque_enable": 0, "max_acc": 254} for i in range(1, 11)]}


def changed(**kw):
    r = copy.deepcopy(GOOD)
    r["servos"][6].update(kw)
    return r


class Preflight(unittest.TestCase):
    def run_check(self, *reports, exists=lambda d: True):
        self.reads = 0

        def read():
            r = reports[min(self.reads, len(reports) - 1)]
            self.reads += 1
            if isinstance(r, Exception):
                raise r
            return r
        return p.check(read, lambda s: None, exists)

    def test_good_needs_two_reads(self):
        self.assertIsNone(self.run_check(GOOD))
        self.assertEqual(self.reads, 2)

    def test_refuses(self):
        bad = [None, [], {}, {"servos": [1]}, {**GOOD, "complete": False}, {**GOOD, "servos": GOOD["servos"][:9]},
               {**GOOD, "servos": GOOD["servos"][:9] + GOOD["servos"][:1]},
               changed(errors={"control": "no valid reply"}), changed(errors=None),
               changed(torque_enable=1), changed(torque_enable=None), changed(torque_enable=False),
               changed(max_acc=50), changed(max_acc=None), changed(id="7"),
               RuntimeError("port 8771 is not free"), ValueError("bad JSON"), subprocess.TimeoutExpired("x", 20)]
        for r in bad:
            with self.subTest(r=r):
                self.assertIsNotNone(self.run_check(r))

    def test_motor_drops_out_on_second_read(self):
        self.assertIsNotNone(self.run_check(GOOD, changed(max_acc=None)))

    def test_missing_device_never_touches_motors(self):
        self.assertIn("/dev/i2c-8", self.run_check(GOOD, exists=lambda d: d != "/dev/i2c-8"))
        self.assertEqual(self.reads, 0)

    def test_real_subprocess(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "ted_observe.py"
            with mock.patch.object(p, "OBSERVE", f):
                f.write_text(f"import json,sys\nassert sys.argv[1:] == ['--once']\nprint(json.dumps({GOOD!r}))")
                self.assertEqual(p.read_motors(), GOOD)
                f.write_text("import sys\nsys.exit('Port 8771 is not free')")
                with self.assertRaisesRegex(RuntimeError, "not free"):
                    p.read_motors()


if __name__ == "__main__":
    unittest.main()
