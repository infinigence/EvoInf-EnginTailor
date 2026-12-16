"""The in-process driver: CycleRecorder JSON as the report reads it, best_of, and self_trace against a fake xcrun.

No MLX and no xctrace.

    python -B -m unittest tests/test_headroom_driver.py -v
"""
import contextlib
import io
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from enginetailor.headroom import analysis, driver, trace
from tests.test_headroom_report import Fixture


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def record(clock, rec, name, cycles):
    """Run `cycles` = [(build, encode, wait, host, k, accepted)] in seconds through rec's phase `name`."""
    with rec.phase(name) as ph:
        for build, encode, wait, host, k, accepted in cycles:
            rec.cycle(k=k)
            for boundary, d in zip(("build", "encode", "wait"), (build, encode, wait)):
                clock.t += d
                rec.mark(boundary)
            clock.t += host
            rec.mark("host", a=accepted)
    return ph


class Recorder(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock(50.0)
        self.rec = driver.CycleRecorder(commit="abc", mode="prod", env={"X": "1"}, clock=self.clock,
                                        wall=lambda: 1000.0)

    def roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "driver.json"
            self.rec.save(p)
            return json.loads(p.read_text())

    def test_json_shape(self):
        record(self.clock, self.rec, "x_untraced", [(0.001, 0, 0, 0, None, None)])
        js = self.roundtrip()
        self.assertEqual(js["schema"], "enginetailor.headroom.driver.v1")
        self.assertEqual((js["commit"], js["mode"], js["env"]), ("abc", "prod", {"X": "1"}))
        self.assertEqual(js["phases"]["x_untraced"]["cycles"], 1)
        self.assertEqual(js["roofline"], {})

    def test_cycles_correlate_onto_the_trace_clock(self):
        # c0 starts at the phase anchor; c1 starts 0.5 ms after c0's host ends (time outside a cycle is not logged)
        record(self.clock, self.rec, "x_TRACED", [(0.002, 0.001, 0.003, 0.0005, 2, 1)])
        self.clock.t += 0.0005
        with self.assertRaises(ValueError):          # one phase name, one record
            record(self.clock, self.rec, "x_TRACED", [])
        ph = self.roundtrip()["phases"]["x_TRACED"]
        self.assertEqual(ph["starts"], [1000.0])
        trace_start = 1000.0 - 1e-6                 # the trace started 1 µs before the phase
        cyc = analysis.correlate_cycles(ph, trace_start, 0, (0, 10 ** 12))
        self.assertEqual(len(cyc), 1)
        c = cyc[0]
        self.assertEqual((c["k"], c["accepted"]), (2, 1))
        self.assertEqual([(k, b - a) for k, a, b in c["parts"]],
                         [("build", 2_000_000), ("encode", 1_000_000), ("wait", 3_000_000), ("host", 500_000)])
        self.assertEqual(c["a"], 1000)
        self.assertEqual(c["b"], 1000 + 6_500_000)
        self.assertAlmostEqual(analysis.phase_cycle_mean_ms(ph, 0), 6.5)

    def test_cycle_mean_skips_warmup_and_skipped_boundaries_are_zero(self):
        cycles = [(0.010, 0, 0, 0), (0.001, 0.001, 0, 0.002), (0.003, 0, 0.001, 0)]
        with self.rec.phase("p") as ph:
            for build, encode, wait, host in cycles:
                self.rec.cycle()
                for boundary, d in zip(driver.BOUNDARIES, (build, encode, wait, host)):
                    if d:
                        self.clock.t += d
                        self.rec.mark(boundary)
        self.assertEqual(ph["cycle_log"][2]["encode_ms"], 0.0)
        self.assertAlmostEqual(ph["cycle_log"][2]["wait_ms"], 1.0)
        self.assertEqual(len(ph["starts"]), 3)
        self.assertAlmostEqual(analysis.phase_cycle_mean_ms(ph, 1), (4.0 + 4.0) / 2)

    def test_boundaries_must_come_in_order(self):
        with self.rec.phase("p"):
            self.rec.cycle()
            self.rec.mark("encode")
            with self.assertRaises(ValueError):
                self.rec.mark("build")
        with self.assertRaises(RuntimeError):
            self.rec.cycle()

    def test_report_reads_a_recorded_driver(self):
        """The fixture's three cycles, recorded instead of hand-written, give the same report numbers."""
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            hand = json.loads(f.driver.read_text())
            clock = FakeClock(0.0)
            rec = driver.CycleRecorder(commit="abc123", mode="prod", env={"X": None}, clock=clock, wall=lambda: 1000.0)
            for name, ph in hand["phases"].items():
                with rec.phase(name, **{k: v for k, v in ph.items() if k not in ("starts", "cycle_log", "cycles")}):
                    for i, c in enumerate(ph["cycle_log"]):
                        if ph.get("starts"):
                            clock.t = ph["starts"][i] - 1000.0
                        rec.cycle(**{k: c[k] for k in ("k", "a") if k in c})
                        for boundary, key in zip(driver.BOUNDARIES, trace.PHASE_KEYS):
                            if c.get(key):
                                clock.t += c[key] / 1e3
                                rec.mark(boundary)
            rec.roofline.update(hand["roofline"])
            rec.save(f.driver)
            with contextlib.redirect_stdout(io.StringIO()):
                R = analysis.analyze_run(f.src(), d)
            self.assertEqual(R["cycles"]["n"], 2)
            self.assertEqual((R["cycles"]["wall_ns"], R["cycles"]["busy_ns"]), (7500, 2500))
            self.assertAlmostEqual(R["overhead"]["overhead_ms"], 0.00075)
            self.assertEqual(R["driver"]["primitives"][0]["GBps"], 1073.0)


class BestOf(unittest.TestCase):
    def test_eager_and_lazy(self):
        calls = []
        best, med = driver.best_of(lambda: calls.append(1), n=3, inner=4)
        self.assertEqual(len(calls), 1 + 3 * 4)
        self.assertLessEqual(best, med)
        synced = []
        driver.best_of(lambda: "work", n=2, inner=3, sync=synced.append)
        self.assertEqual(synced, [["work"], ["work"] * 3, ["work"] * 3])

    def test_rate(self):
        self.assertAlmostEqual(driver.rate(0.5, 0.6, bytes_moved=1e9)["GBps_best"], 2.0)
        self.assertAlmostEqual(driver.rate(0.5, 0.6, flops=1e12)["TFLOPs_best"], 2.0)


# Use a single process for the fake recording. A shell waiting for a
# background sleep can miss the interrupt between startup and wait.
FAKE_XCRUN = r"""#!/usr/bin/env python3
import signal
import sys
import time
from pathlib import Path

cmd = sys.argv[2]
if cmd == "version":
    print("xctrace version fake")
    sys.exit(0)

out = Path(sys.argv[sys.argv.index("--output") + 1])
if cmd == "record":
    def stop(signum, frame):
        (out / "stop").write_text("stopped by SIGINT")
        sys.exit(0)

    out.mkdir(parents=True)
    signal.signal(signal.SIGINT, stop)
    print("Starting recording with the Metal System Trace template. Ctrl-C to stop the recording.", flush=True)
    time.sleep(float(sys.argv[sys.argv.index("--time-limit") + 1].removesuffix("s")))
    (out / "stop").write_text("time limit")
elif cmd == "export":
    schema = sys.argv[sys.argv.index("--xpath") + 1].split("'")[1]
    out.write_text(f'<trace-query-result><node><schema name="{schema}"></schema></node></trace-query-result>')
else:
    sys.exit(2)
"""


class SelfTrace(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        xcrun = folder / "xcrun"
        xcrun.write_text(FAKE_XCRUN)
        xcrun.chmod(xcrun.stat().st_mode | stat.S_IEXEC)
        self.enterContext(mock.patch.dict(os.environ, {"PATH": f"{folder}{os.pathsep}{os.environ['PATH']}"}))
        self.out = folder / "cap"

    def start_trace(self):
        return driver.self_trace(os.getpid(), self.out, time_limit=30, shader_timeline=False, settle_s=0)

    def test_stop_interrupts_the_recording_and_keeps_the_capture(self):
        t0 = time.monotonic()
        receipt = self.start_trace().stop(timeout_s=60)
        self.assertLess(time.monotonic() - t0, 20)
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["returncode"], 0)
        self.assertIn("--attach", receipt["argv"])
        self.assertIn("SIGINT", (self.out / "capture.trace" / "stop").read_text())
        self.assertEqual(set(receipt["tables"]), set(trace.TABLES))
        self.assertTrue(all(t.get("rows") == 0 for t in receipt["tables"].values()))

    def test_a_phase_that_raises_still_stops_the_capture(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.start_trace() as tr:
                raise KeyboardInterrupt
        self.assertIsNotNone(tr.proc.poll())
        self.assertEqual(tr.receipt["status"], "ok")


if __name__ == "__main__":
    unittest.main()
