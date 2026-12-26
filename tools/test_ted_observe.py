"""Offline tests of ted_observe.py: pretend motors, no serial port, no robot.

    python tools/test_ted_observe.py"""
import contextlib
import http.client
import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
REAL_SDK = importlib.util.find_spec("scservo_sdk") is not None
if not REAL_SDK:
    sys.modules["scservo_sdk"] = types.SimpleNamespace(PacketHandler=None, PortHandler=None)
import ted_observe as o  # noqa: E402


def zeros(**extra):
    z = {str(i): {"raw": 100 + i, "offset": i, "sign": 1 if i % 2 else -1} for i in range(1, 11)}
    z["4"]["bus"], z["5"]["bus"] = 5, 4                     # two motors swapped on the bus
    for k, v in extra.items():
        z[k[1:]].update(v)
    return {"raw_zero": z}


def registers(i):
    r = [0] * 100
    r[21:24] = [32, 33, 1]                                  # P, D, I
    r[40:50] = [i % 2, 254, 0x0A, 0x08, 0, 0, 0x2C, 0x01, 0xE8, 0x03]     # goal 2058, speed 300, torque limit 1000
    r[56:64] = [i, 0x09, 0, 0, 0, 0, 74, 25]                # position 2304 + i
    r[85:87] = [250, 2]
    return r


class Bus:
    """Pretend packet handler. It has readTxRx and nothing else, so any other servo call fails the test."""

    def __init__(self):
        self.r, self.asked, self.fail, self.status, self.inside = {i: registers(i) for i in range(1, 11)}, [], {}, {}, 0

    def readTxRx(self, port, i, a, n):
        self.inside += 1
        assert self.inside == 1, "two reads at the same time"
        time.sleep(0.0002)
        self.inside -= 1
        self.asked.append((i, a, n))
        bad = self.fail.get((i, a), self.fail.get(i))
        if isinstance(bad, Exception):
            raise bad
        if bad == "silent":
            return [], -6, 0
        d = self.r[i][a:a + n]
        return (d[:-1] if bad == "short" else d), 0, self.status.get(i, 0)


def port():
    return types.SimpleNamespace(ser=mock.Mock(spec=["reset_input_buffer"]), is_using=False)


def cal_file(data):
    f = Path(tempfile.mkdtemp(prefix="ted_observe_")) / "cal.json"
    f.write_text(data if isinstance(data, str) else json.dumps(data))
    return f


def observer(cal=None, bus=None):
    return o.Observer(port(), bus or Bus(), o.load_cal(cal_file(cal or zeros())))


class Readings(unittest.TestCase):
    def test_live_schema_mapping_and_signs(self):
        s = observer().live()
        self.assertLessEqual({"t", "mock", "up", "gyro", "imu_yaw", "imu_stats", "imu_ready", "run", "full_speed",
                              "can_undo", "joints"}, set(s))
        self.assertEqual(set(s["run"]), {"on", "note", "hz", "volt", "cmd", "late", "policy"})
        self.assertIs(s["mock"], False)
        self.assertIsNone(s["up"])
        self.assertIn("Read only", s["run"]["note"])
        self.assertEqual([j["joint"] for j in s["joints"]], list(o.SIM_JOINT.values()))
        j = {j["id"]: j for j in s["joints"]}
        self.assertEqual(j[4]["bus"], 5)
        self.assertEqual(j[4]["deg"], round(-(2304 + 5 - 2048) * 360 / 4096, 2))
        self.assertTrue(j[4]["held"])                       # motor 5 is on
        self.assertEqual(j[4]["goal"], round(-10 * 360 / 4096, 2))
        self.assertIs(j[2]["held"], False)
        self.assertIsNone(j[2]["goal"])

    def test_failed_and_partial_reads_are_missing_not_stale(self):
        for bad in ("silent", "short", IndexError("x"), OSError("unplugged")):
            ob = observer()
            ob._live()
            ob.port.is_using = True
            ob.ph.fail[3] = bad
            ob.ph.fail[7, 40] = bad
            j = {j["id"]: j for j in ob._live()["joints"]}
            self.assertEqual((j[3]["deg"], j[3]["held"], j[3]["goal"], j[3]["status"]), (None,) * 4)
            self.assertTrue(j[3]["error"])
            self.assertIsNotNone(j[7]["deg"])               # its position did arrive
            self.assertIsNone(j[7]["held"])
            self.assertTrue(j[7]["error"])
            self.assertIsNotNone(j[8]["deg"])
            if isinstance(bad, Exception):
                self.assertFalse(ob.port.is_using)          # or every later read would fail too

    def test_unknown_sign_or_impossible_position_gives_no_angle(self):
        ob = observer(zeros(_1={"sign": None}))
        ob.ph.r[2][56:58] = [0xFF, 0xFF]
        j = ob.live()["joints"]
        self.assertEqual([j[0]["deg"], j[1]["deg"]], [None, None])
        self.assertIsNotNone(j[2]["deg"])

    def test_readback(self):
        ob = observer()
        ob.ph.status[1] = 32 + 1
        ob.ph.fail[6] = "silent"
        ob.ph.fail[2, 85] = "short"
        s = json.loads(json.dumps(ob.readback()))
        a = {x["id"]: x for x in s["servos"]}
        self.assertEqual(len(a), 10)
        self.assertFalse(s["complete"])
        self.assertIn("not tested under motion", s["note"])
        want = {"bus": 1, "sign": 1, "position": 2305, "torque_enable": 1, "acc": 254, "goal": 2058, "speed": 300,
                "torque_limit": 1000, "max_acc": 250, "acc_mult": 2, "p": 32, "d": 33, "i": 1, "volt": 7.4, "temp": 25,
                "status": 33, "faults": ["voltage", "overload"], "errors": {}, "cal": {"raw_zero": 101, "offset": 1}}
        self.assertEqual({k: a[1][k] for k in want}, want)
        self.assertTrue(all(a[6][k] is None for k in ("position", "deg", "torque_enable", "speed", "volt", "p", "status", "faults")))
        self.assertEqual(len(a[6]["errors"]), 4)
        self.assertEqual((a[2]["max_acc"], list(a[2]["errors"])), (None, ["acceleration cap"]))
        self.assertTrue(observer().readback()["complete"])

    def test_bad_calibration_is_refused(self):
        for bad in (zeros(_1={"bus": 2}), zeros(_1={"sign": 0}), zeros(_1={"bus": 254}), {"raw_zero": {}}, "not json"):
            with mock.patch.object(o, "CAL", cal_file(bad)), mock.patch.object(o, "open_bus") as opened:
                with self.assertRaises(SystemExit):
                    o.main([])
                opened.assert_not_called()

    @unittest.skipUnless(REAL_SDK, "scservo_sdk is not installed")
    def test_real_sdk_puts_only_read_instructions_on_the_wire(self):
        from scservo_sdk import PacketHandler, PortHandler
        sent, regs = [], registers(1)

        class Wire:
            buf = b""

            def reset_input_buffer(self): self.buf = b""
            def flush(self): pass

            def write(self, p):
                sent.append(list(p))
                body = [p[2], p[6] + 2, 0, *regs[p[5]:p[5] + p[6]]]
                self.buf += bytes([255, 255, *body, ~sum(body) & 255])
                return len(p)

            def read(self, n):
                out, self.buf = self.buf[:n], self.buf[n:]
                return out
        p = PortHandler("nowhere")
        p.ser = Wire()
        ob = o.Observer(p, PacketHandler(0), o.load_cal(cal_file(zeros())))
        self.assertTrue(ob.readback()["complete"])
        self.assertTrue(all(j["deg"] is not None for j in ob.live()["joints"]))
        self.assertEqual(len(sent), 60)
        self.assertEqual({x[4] for x in sent}, {2})         # 2 = READ; 3 would be WRITE


class Web(unittest.TestCase):
    def setUp(self):
        self.ob = observer()
        self.srv = o.Server(("127.0.0.1", 0), o.Handler)
        self.srv.observer = self.ob
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def ask(self, path, method="GET", body=None):
        c = http.client.HTTPConnection(*self.srv.server_address, timeout=5)
        c.request(method, path, body)
        r = c.getresponse()
        out = r.status, r.read(), r.getheader("Content-Type")
        c.close()
        return out

    def test_pages(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(o, "TWIN", Path(d)):
            self.assertEqual(self.ask("/twin")[0], 404)
            for n in ("observe.html", "model.json", "mesh.bin", "twin.html"):
                (Path(d) / n).write_text(n)
            self.assertEqual(self.ask("/twin")[:2], (200, b"observe.html"))
            self.assertEqual(self.ask("/twin/model.json")[:2], (200, b"model.json"))
            self.assertEqual(self.ask("/twin/mesh.bin")[1:], (b"mesh.bin", "application/octet-stream"))
            for p in ("/", "/state", "/twin/twin.html", "/twin/../ted_observe.py"):
                self.assertEqual(self.ask(p)[0], 404, p)
        self.assertEqual(self.ob.ph.asked, [])              # pages alone never use the servo wires
        self.assertEqual(len(json.loads(self.ask("/live?x=1")[1])["joints"]), 10)
        self.assertEqual(len(json.loads(self.ask("/readback")[1])["servos"]), 10)
        self.assertIsInstance(json.loads(self.ask("/policies")[1]), list)

    def test_every_write_is_refused(self):
        for m in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            for p in ("/", "/live", "/twin"):
                self.assertEqual(self.ask(p, m, None if m == "OPTIONS" else '{"cmd":"relax"}')[0], 405)
        self.assertEqual(self.ob.ph.asked, [])

    def test_many_viewers_share_readings(self):
        bad = []

        def view():
            for p in ("/live", "/readback", "/live"):
                if self.ask(p)[0] != 200:
                    bad.append(p)
        self.ob.live.every = self.ob.readback.every = 60
        ts = [threading.Thread(target=view) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(bad, [])
        self.assertEqual(len(self.ob.ph.asked), 60)         # one live (20 reads) and one readback (40)


class Main(unittest.TestCase):
    def test_once_prints_json_and_only_reads(self):
        bus, out = Bus(), io.StringIO()
        with mock.patch.object(o, "CAL", cal_file(zeros())), mock.patch.object(o, "ADDRESS", ("127.0.0.1", 0)), \
                mock.patch.object(o, "open_bus", return_value=(port(), bus, "pretend")), contextlib.redirect_stdout(out):
            o.main(["--once"])
        self.assertTrue(json.loads(out.getvalue())["complete"])
        self.assertEqual({(a, n) for _, a, n in bus.asked}, {(21, 3), (40, 10), (56, 8), (85, 2)})

    def test_busy_port_means_the_servo_board_is_never_opened(self):
        with o.Server(("127.0.0.1", 0), o.Handler) as busy, mock.patch.object(o, "ADDRESS", busy.server_address), \
                mock.patch.object(o, "CAL", cal_file(zeros())), mock.patch.object(o, "open_bus") as opened:
            for args in ([], ["--once"]):
                with self.assertRaises(SystemExit):
                    o.main(args)
            opened.assert_not_called()

    def test_never_loads_the_controller_or_the_sensor(self):
        self.assertFalse({"calib_server", "bno085"} & set(sys.modules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
