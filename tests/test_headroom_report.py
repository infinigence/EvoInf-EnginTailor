"""CPU-only checks for the headroom report on synthetic xctrace-shaped exports.

They establish parsing (interned id/ref cells, <sentinel/> slots, process refs), the interval arithmetic,
idle classification, queue depth, shader coverage and bubbles, cycle correlation with overhead removal,
the floor waterfall, the suite projection, N-arm comparison and the JSON/HTML contract. They do not
qualify a hardware capture.

    python -B -m unittest tests/test_headroom_report.py -v
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from enginetailor.headroom import analysis, cli, render, text, trace

GPU_COLS = [("start", "start-time"), ("duration", "duration"), ("channel-name", "gpu-channel-name"),
            ("frame-number", "gpu-frame-number"), ("start-latency", "duration"), ("event-depth", "metal-nesting-level"),
            ("event-label", "formatted-label"), ("state", "gpu-state"), ("connection-UUID", "connection-uuid64"),
            ("color", "render-buffer-depth"), ("process", "process"), ("gpu", "metal-device-name"),
            ("channel-subtitle", "metal-object-label"), ("iosurface-accesses", "formatted-label"),
            ("bytes", "size-in-bytes"), ("cmdbuffer-id", "metal-command-buffer-id"),
            ("encoder-id", "metal-command-buffer-id"), ("gpu-submission-id", "uint64")]
SUB_COLS = [("start", "start-time"), ("duration", "duration"), ("event-type", "metal-event-name"),
            ("gpu", "metal-device-name"), ("track-label", "string"), ("num-encoders", "uint32"),
            ("encoder-time", "duration"), ("process", "process"), ("thread", "thread"), ("event-icon", "metal-event"),
            ("event-label", "narrative"), ("encoder-time-label", "narrative"), ("frame-number", "uint32"),
            ("color", "render-buffer-depth"), ("cmdbuffer-id", "metal-command-buffer-id")]
SHADER_COLS = [("start", "start-time"), ("duration", "duration"), ("name", "metal-object-label"),
               ("label", "metal-object-label"), ("pso-label", "metal-object-label"), ("event-name", "gpu-event-name"),
               ("shader-type", "metal-object-label"), ("percent-of-kick", "percent"),
               ("total-kick-percent", "percent"), ("color", "render-buffer-depth"),
               ("event-priority", "metal-workload-priority"), ("process", "process"), ("gpu", "metal-device-name"),
               ("channel-name", "gpu-channel-name"), ("event-depth", "metal-nesting-level"),
               ("connection-UUID", "connection-uuid64")]
TIME_COLS = [("trace-start-time", "event-time"), ("duration", "duration")]


class Doc:
    """Builds one xctrace table export, interning repeated cells as id/ref like the real exporter."""

    def __init__(self, schema, cols):
        self.schema, self.cols, self.rows, self.n, self.seen = schema, cols, [], 0, {}

    def _id(self):
        self.n += 1
        return self.n

    def cell(self, tag, text):
        key = (tag, str(text))
        if key in self.seen:
            return '<%s ref="%d"/>' % (tag, self.seen[key])
        i = self._id()
        self.seen[key] = i
        return '<%s id="%d" fmt="%s">%s</%s>' % (tag, i, text, text, tag)

    def process(self, name, pid):
        key = ("process", name, pid)
        if key in self.seen:
            return '<process ref="%d"/>' % self.seen[key]
        i = self._id()
        self.seen[key] = i
        return '<process id="%d" fmt="%s (%s)">%s<device-session id="%d" fmt="TODO">TODO</device-session></process>' % (
            i, name, pid, self.cell("pid", pid), self._id())

    def row(self, values):
        cells = []
        for (mn, etype), v in zip(self.cols, values):
            if v is None:
                cells.append("<sentinel/>")
            elif mn == "process":
                cells.append(self.process(*v))
            else:
                cells.append(self.cell(etype, v))
        self.rows.append("<row>%s</row>" % "".join(cells))

    def write(self, path):
        cols = "".join("<col><mnemonic>%s</mnemonic><name>%s</name><engineering-type>%s</engineering-type></col>"
                       % (mn, mn, et) for mn, et in self.cols)
        Path(path).write_text('<?xml version="1.0"?>\n<trace-query-result>\n<node xpath="//x"><schema name="%s">%s'
                              '</schema>%s</node></trace-query-result>\n' % (self.schema, cols, "".join(self.rows)))
        return str(path)


def gpu_row(s, d, pid=("python3", "100"), cb="", depth=0, lat=0):
    v = [None] * len(GPU_COLS)
    v[0], v[1], v[2], v[4], v[5], v[10], v[11], v[15], v[16] = s, d, "Compute", lat, depth, pid, "M5 Ultra", cb, cb
    return v


def sub_row(s, d, cb, pid=("python3", "100"), enc=1):
    v = [None] * len(SUB_COLS)
    v[0], v[1], v[2], v[5], v[6], v[7], v[14] = s, d, "CommandBufferSubmission", enc, d, pid, cb
    return v


def shader_row(s, d, name, pid=("python3", "100")):
    v = [None] * len(SHADER_COLS)
    v[0], v[1], v[2], v[4], v[5], v[6], v[11], v[13], v[14] = s, d, name + " (0)", name + " (0)", "Shader Timeline", \
        "Compute", pid, "Compute", 0
    return v


# Scenario (ns), pid 100:
#   cb1 [0,1000]  commit 0     | cb2 [1000,2000] commit 500  (back to back)
#   cb3 [5000,6000] commit 4000  -> gap [2000,5000]: host late 2000, submit->start 1000 (a drain)
#   cb4 [7000,8000] commit 1500  -> gap [6000,7000]: queued stall 1000
#   cb5 [9000,9500] no submission -> gap [8000,9000]: unjoined 1000
# pid 200 (another process) adds [2500,3000].
GPU = [(0, 1000, "cb1"), (1000, 1000, "cb2"), (5000, 1000, "cb3"), (7000, 1000, "cb4"), (9000, 500, "cb5")]
COMMITS = {"cb1": 0, "cb2": 500, "cb3": 4000, "cb4": 1500}
SHADERS = [(0, 400, "A"), (300, 400, "B"), (800, 200, "A"), (1000, 900, "C"), (5000, 1000, "D"), (7000, 1000, "D"),
           (9000, 500, "E")]


class Fixture:
    def __init__(self, root, shaders=True, nested=False, overhead=True):
        self.root = Path(root)
        g = Doc(trace.T_GPU, GPU_COLS)
        for s, d, cb in GPU:
            g.row(gpu_row(s, d, cb=cb))
        if nested:
            g.row(gpu_row(100, 200, cb="cb1", depth=1))
        g.row(gpu_row(2500, 500, pid=("other", "200"), cb="x1"))
        self.gpu = g.write(self.root / "gpu.xml")
        sdoc = Doc(trace.T_SUB, SUB_COLS)
        for cb, c in COMMITS.items():
            sdoc.row(sub_row(c - 300, 300, cb))
        self.sub = sdoc.write(self.root / "cb.xml")
        self.shader = None
        if shaders:
            sh = Doc(trace.T_SHADER, SHADER_COLS)
            for s, d, n in SHADERS:
                sh.row(shader_row(s, d, n))
            self.shader = sh.write(self.root / "shader.xml")
        t = Doc(trace.T_TIME, TIME_COLS)
        t.row([1000.0, 10_000])
        self.time = t.write(self.root / "time.xml")
        # cycles: c0 [0,2000] skipped; c1 [2000,6000] build 2000/encode 1000/wait 1000; c2 [6000,9500]
        log = [{"build_ms": 0.002, "encode_ms": 0.0, "wait_ms": 0.0, "host_ms": 0.0},
               {"build_ms": 0.002, "encode_ms": 0.001, "wait_ms": 0.001, "host_ms": 0.0, "k": 2, "a": 1},
               {"build_ms": 0.001, "encode_ms": 0.001, "wait_ms": 0.001, "host_ms": 0.0005, "k": 2, "a": 0}]
        starts = [1000.0 + 0e-9, 1000.0 + 2000e-9, 1000.0 + 6000e-9]
        phases = {"x_TRACED": {"trace": {"name": "x"}, "cycle_log": log, "starts": starts, "cycles": 3,
                               "tokens_per_cycle": 1.5}}
        if overhead:
            phases["x_untraced"] = {"cycle_log": [{"build_ms": 0.003}, {"build_ms": 0.003}, {"build_ms": 0.003}],
                                    "cycles": 3, "tokens_per_cycle": 1.5}
        self.driver = self.root / "driver.json"
        self.driver.write_text(json.dumps({"commit": "abc123", "mode": "prod", "env_buffer": {"X": None},
                                           "phases": phases,
                                           "roofline": {"copy": {"best_s": 0.008, "median_s": 0.0081,
                                                                 "GBps_best": 1073.0}}}))
        self.work = self.root / "work.json"
        self.work.write_text(json.dumps({"unit": "cycle", "achievable": {"bandwidth_GBps": 1.0},
                                         "classes": [{"name": "dense", "bytes": 600, "match": "^[AB]$"},
                                                     {"name": "other", "bytes": 400, "match": "."}]}))
        self.e2e = self.root / "e2e.json"
        self.e2e.write_text(json.dumps({"summary": {"c1": {"request_latency_s": 10, "ttft_s": 2},
                                                    "c2": {"request_latency_s": 5, "ttft_s": 1},
                                                    "c3": {"request_latency_s": 20, "ttft_s": 0}}}))

    def src(self, **kw):
        d = {"name": "run", "xml": [p for p in (self.gpu, self.sub, self.shader, self.time) if p],
             "driver": str(self.driver), "work_model": str(self.work)}
        d.update(kw)
        return d


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class Parsing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.f = Fixture(self.tmp.name, nested=True)

    def test_schema_detection_and_refs(self):
        self.assertEqual(trace.table_schema(self.f.gpu), trace.T_GPU)
        rows = trace.load_gpu(self.f.gpu)
        # every row resolves its process through id or ref: the prototype dropped ref'd process cells
        self.assertEqual(sum(1 for r in rows if r["pid"] == "100"), len(GPU) + 1)
        self.assertEqual({r["cb"] for r in rows if r["pid"] == "100"}, {"cb1", "cb2", "cb3", "cb4", "cb5"})
        self.assertEqual(trace.load_timeinfo(self.f.time), 1000.0)

    def test_positional_mapping_keeps_two_columns_of_one_type(self):
        r = next(trace.iter_table(self.f.gpu, trace.T_GPU))
        self.assertEqual((r["cmdbuffer-id"].text, r["encoder-id"].text), ("cb1", "cb1"))
        self.assertIsNone(r["frame-number"])  # a <sentinel/> slot

    def test_rejects_dtd(self):
        bad = Path(self.tmp.name) / "bad.xml"
        bad.write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><x/>')
        with self.assertRaises(trace.InputError):
            trace.table_schema(str(bad))

    def test_shader_suffix_stripped(self):
        sh = trace.load_shaders(self.f.shader, "100")
        self.assertEqual({n for _, _, n in sh}, {"A", "B", "C", "D", "E"})


class Analysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.f = Fixture(self.tmp.name, nested=True)
        self.R = quiet(analysis.analyze_run, self.f.src(), self.tmp.name)

    def test_window_and_pid(self):
        W = self.R["window"]
        self.assertEqual(self.R["pid"], "100")
        self.assertEqual((W["t0_ns"], W["t1_ns"], W["busy_ns"], W["idle_ns"]), (0, 9500, 4500, 5000))
        self.assertEqual(W["intervals"], 5)            # the nested depth-1 row is excluded
        self.assertAlmostEqual(W["all_process_util"], 5000 / 9500)

    def test_idle_classes(self):
        I = self.R["idle"]
        self.assertEqual(I["window"], {"host_late": 2000, "submit_latency": 1000, "queued_stall": 1000,
                                       "unjoined": 1000})
        self.assertEqual(I["drains"], 1)
        self.assertEqual(I["cold_start"]["median_ns"], 1000)
        self.assertAlmostEqual(I["joined"], 4 / 5)
        self.assertTrue(any("submission row" in w for w in self.R["warnings"]))

    def test_queue_depth(self):
        q = {b["bucket"]: b["ns"] for b in self.R["queue"]}
        self.assertEqual(q["0 (nothing committed)"], 1500)
        self.assertEqual(q["1"], 5000)
        self.assertEqual(q["2–3"], 3000)

    def test_cycles_in_cycle_only(self):
        C = self.R["cycles"]
        self.assertEqual(C["n"], 2)
        self.assertEqual((C["wall_ns"], C["busy_ns"]), (7500, 2500))
        self.assertEqual(C["idle"], {"host_late": 2000, "submit_latency": 1000, "queued_stall": 1000,
                                     "unjoined": 1000})
        self.assertEqual(C["drains"], 1)
        ph = {p["key"]: p for p in C["phases"]}
        self.assertEqual((ph["build"]["wall_ns"], ph["build"]["busy_ns"]), (3000, 0))
        self.assertEqual((ph["encode"]["wall_ns"], ph["encode"]["busy_ns"]), (2000, 1000))

    def test_overhead_and_waterfall(self):
        oh = self.R["overhead"]
        self.assertEqual(oh["untraced_phase"], "x_untraced")
        self.assertAlmostEqual(oh["untraced_cycle_ms"], 0.003)
        self.assertAlmostEqual(oh["overhead_ms"], 0.00075)
        wf = {r["bucket"]: r["ms"] for r in self.R["waterfall"]["rows"]}
        self.assertAlmostEqual(wf["floor"], 0.001)
        self.assertAlmostEqual(wf["gpu_above_floor"], 0.00025)
        self.assertAlmostEqual(wf["host_late"], 0.00025)     # 0.001 per cycle minus 0.00075 overhead
        self.assertAlmostEqual(wf["submit_latency"], 0.0005)
        self.assertAlmostEqual(wf["residual"], 0.0, places=12)
        self.assertEqual(self.R["waterfall"]["reference"], "untraced")

    def test_shaders_coverage_exclusive_and_bubbles(self):
        S = self.R["shaders"]
        ex = {x["name"]: x["exclusive_ns"] for x in S["names"]}
        self.assertAlmostEqual(ex["A"], 550)
        self.assertAlmostEqual(ex["B"], 350)
        self.assertAlmostEqual(sum(ex.values()), 4300)
        self.assertEqual((S["covered_cbs"], S["cbs"]), (5, 5))
        self.assertEqual(S["bubbles_covered_ns"], 200)
        self.assertAlmostEqual(S["classes"]["dense"]["share"], 900 / 4300)
        # shader gaps that fall inside command buffers: [700,800] in cb1 and [1900,2000] in cb2, 100 ns each
        self.assertEqual(S["in_buffer_gap_buckets"][0]["n"], 2)
        self.assertEqual(S["in_buffer_gap_buckets"][0]["sum_ns"], 200)

    def test_findings_are_scoped(self):
        text = " ".join(analysis.findings(self.R))
        self.assertIn("not ALU or bandwidth utilization", text)
        self.assertIn("between command buffers", text)
        self.assertNotIn("phase to attack", text)
        self.assertNotIn("Kernel GPU work is", text)


class Headroom(unittest.TestCase):
    def test_class_split_from_measured_ms_reconciles_to_trace_busy(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d, shaders=False)
            f.work.write_text(json.dumps({"unit": "cycle", "achievable": {"bandwidth_GBps": 1.0, "compute_TFLOPs": 1.0},
                                          "classes": [{"name": "a", "bytes": 600, "flops": 600, "measured_ms": 0.002},
                                                      {"name": "b", "bytes": 400, "measured_ms": 0.0005}]}))
            R = quiet(analysis.analyze_run, f.src(), d)
            cs = R["class_split"]
            self.assertAlmostEqual(cs["busy_pc_ms"], 0.00125)
            self.assertAlmostEqual(cs["scale"], 0.00125 / 0.0025)
            rows = {r["name"]: r for r in cs["rows"]}
            self.assertAlmostEqual(rows["a"]["measured_ms"], 0.001)
            self.assertAlmostEqual(rows["a"]["floor_ms"], 0.0006)
            self.assertAlmostEqual(rows["a"]["AI"], 1.0)
            self.assertAlmostEqual(rows["a"]["roof_frac"], 0.6)
            L = R["levers"]
            self.assertEqual([x["ms"] for x in L], sorted([x["ms"] for x in L], reverse=True))
            keys = {x["key"]: x for x in L}
            self.assertAlmostEqual(keys["kernel:a"]["ms"], 0.0004)          # 0.001 measured − 0.0006 floor
            self.assertAlmostEqual(keys["kernel:a"]["realistic_ms"], 0.0)  if keys["kernel:a"]["realistic_ms"] else None
            self.assertIn("host_late", keys)
            prose = " ".join(text.conclusions(R, None, "en"))
            self.assertIn("bandwidth-bound", prose)
            self.assertIn("floor", prose)

    def test_roofline_svg_and_timeline_render(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            R = quiet(analysis.analyze_run, f.src(), d)
            svg, legend = render.svg_timeline(R, "en", k=2)
            self.assertIn("<svg", svg)
            self.assertIn("cycle #1", svg)
            self.assertTrue(any("host" in lab for _, lab in legend))
            roof = render.svg_roofline([("x", 2.0, 0.5, "circle", "#000")], 1000.0, 100.0)
            self.assertIn("ridge 100 FLOP/B", roof)


class ShaderCoverage(unittest.TestCase):
    def test_partial_coverage_extrapolates_and_warns(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            sh = Doc(trace.T_SHADER, SHADER_COLS)
            sh.row(shader_row(0, 900, "A"))            # only cb1 sampled, 90 % shader-active
            f.shader = sh.write(Path(d) / "shader.xml")
            R = quiet(analysis.analyze_run, f.src(), d)
            S = R["shaders"]
            self.assertEqual(S["covered_cbs"], 1)
            self.assertAlmostEqual(S["covered_shader_frac"], 0.9)
            self.assertAlmostEqual(S["bubbles_ns"], 0.1 * 4500)
            self.assertTrue(any("covers" in w for w in R["warnings"]))


class Fallbacks(unittest.TestCase):
    def test_no_submissions_no_driver(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d, shaders=False)
            R = quiet(analysis.analyze_run, {"name": "bare", "gpu_xml": f.gpu}, d)
            self.assertIsNone(R["idle"])
            self.assertIsNone(R["cycles"])
            self.assertIsNone(R["waterfall"])
            page = render.render_single(R, None, {"title": "t", "lang": "en"}, {})
            self.assertIn("Needs per-cycle stamps", page)

    def test_driver_without_stamps_is_marked_approximate(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            drv = json.loads(f.driver.read_text())
            del drv["phases"]["x_TRACED"]["starts"]
            f.driver.write_text(json.dumps(drv))
            R = quiet(analysis.analyze_run, f.src(), d)
            self.assertTrue(R["cycles"]["approximate"])
            self.assertTrue(R["waterfall"]["approximate"])
            self.assertTrue(any("no per-cycle stamps" in w for w in R["warnings"]))

    def test_missing_untraced_phase_uses_traced_reference(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d, overhead=False)
            R = quiet(analysis.analyze_run, f.src(), d)
            self.assertEqual(R["waterfall"]["reference"], "traced")
            self.assertTrue(any("trace overhead is not removed" in w for w in R["warnings"]))


class Projection(unittest.TestCase):
    def test_measured_and_assumed_cells(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            R = quiet(analysis.analyze_run, f.src(), d)
            P = analysis.project_suite(str(f.e2e), {"c1": (R, False), "c2": (R, True)})
            b = {x["bucket"]: x["s"] for x in P["buckets"]}
            self.assertAlmostEqual(P["suite_s"], 35)
            self.assertAlmostEqual(P["projected_decode_s"], 12)
            self.assertAlmostEqual(b["host_late"], 12 * 0.00025 / 0.003)
            self.assertAlmostEqual(sum(b.values()), 12)
            cells = {c["cell"]: c for c in P["cells"]}
            self.assertTrue(cells["c2"]["assumed"])
            self.assertIsNone(cells["c3"]["run"])


class Cli(unittest.TestCase):
    def test_report_writes_html_and_json_with_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            out = Path(d) / "r.html"
            rc = quiet(cli.main, ["report", "--xml", f.gpu, f.sub, f.shader, f.time, "--driver", str(f.driver),
                                "--work-model", str(f.work), "--suite-e2e", str(f.e2e), "--cells", "c1",
                                "--assume-cells", "c2", "--lang", "en", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertFalse(out.with_suffix(".json").exists())          # one file by default
            page = out.read_text()
            js = json.loads(page.split("id='mst-data'>", 1)[1].split("</script>", 1)[0].replace("<\\/", "</"))
            self.assertEqual(js["schema"], trace.JSON_SCHEMA)
            self.assertEqual(js["run"]["files"][trace.T_GPU]["sha256"], trace.sha256_file(f.gpu))
            self.assertEqual(js["run"]["driver"]["commit"], "abc123")
            self.assertIn("host_late_pc_ms", js["run"]["metrics"])
            for sid in ("conclusions", "levers", "anatomy", "roofline", "timeline", "projection", "idle", "shaders",
                        "spans"):
                self.assertIn("id='%s'" % sid, page)
            self.assertNotIn("median kernel", page)
            self.assertLess(page.index("id='conclusions'"), page.index("id='evidence'"))
            zh = Path(d) / "zh.html"
            quiet(cli.main, ["report", "--xml", f.gpu, f.sub, f.time, "--driver", str(f.driver), "--work-model",
                           str(f.work), "--out", str(zh), "--json", str(Path(d) / "zh.json")])
            self.assertIn("结论", zh.read_text())
            self.assertTrue((Path(d) / "zh.json").exists())

    def test_legacy_flags_still_work(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            out = Path(d) / "legacy.html"
            rc = quiet(cli.main, ["--gpu-xml", f.gpu, "--timeinfo-xml", f.time, "--driver", str(f.driver),
                                "--roofline", "ignored.json", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())

    def test_compare_three_arms_with_aa_spread(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(d)
            base = f.src()
            spec = {"reference": "ref", "runs": [
                {"name": "ref", "replicates": [dict(base), dict(base)]},
                {"name": "b", **{k: v for k, v in base.items() if k != "name"}},
                {"name": "c", **{k: v for k, v in base.items() if k != "name"}}],
                "projection": {"e2e": str(f.e2e), "cells": {"c1": "b", "c2": {"arm": "c", "assumed": True}}}}
            sp = Path(d) / "spec.json"
            sp.write_text(json.dumps(spec))
            out = Path(d) / "cmp.html"
            self.assertEqual(quiet(cli.main, ["compare", "--spec", str(sp), "--lang", "en", "--out", str(out), "--json",
                                            str(Path(d) / "cmp.json")]), 0)
            js = json.loads((Path(d) / "cmp.json").read_text())
            self.assertEqual(set(js["arms"]), {"ref", "b", "c"})
            self.assertEqual(js["arms"]["ref"]["n"], 2)
            page = out.read_text()
            self.assertIn("≤ A/A", page)          # identical arms sit inside the reference's A/A range
            self.assertIn("c (n=1)", page)
            self.assertIn("Warnings", page)        # replicate warnings (e.g. unjoined submissions) are surfaced

    def test_capture_dry_run_and_argument_checks(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["capture", "--out", str(Path(d) / "cap"), "--time-limit", "5", "--dry-run",
                             "--launch", "--", "./probe", "4"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertIn("--launch", plan["argv"])
            self.assertEqual(plan["argv"][-2:], ["./probe", "4"])
            self.assertTrue(plan["template"].endswith("bound.tracetemplate"))
            self.assertFalse((Path(d) / "cap").exists())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["capture", "--out", str(Path(d) / "x"), "--time-limit", "5"]), 2)


if __name__ == "__main__":
    unittest.main()
