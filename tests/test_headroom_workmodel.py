"""Work models built from rule tables, as the report reads them, and the headroom CLI through python -m enginetailor.

No MLX and no xctrace.

    python -B -m unittest tests/test_headroom_workmodel.py -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enginetailor.headroom import analysis, workmodel

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "enginetailor/headroom/rules/inkling2-verify.json"


def param(name, nbytes, size=0, ndim=1):
    return {"name": name, "nbytes": nbytes, "size": size, "ndim": ndim, "shape": []}


INVENTORY = [param("layers.0.attn.weight", 1000, size=500, ndim=2), param("layers.0.norm", 10, size=5),
             param("layers.0.experts.w", 12800, size=6400, ndim=3), param("lm_head.weight", 4000, size=2000, ndim=2)]
RULES_TABLE = [
    {"class": "dense", "match": r"^layers\.\d+\.(?!experts)", "rows": 3, "repeat": 2, "match_kernels": "gemv"},
    {"class": "experts", "match": r"\.experts\.", "fraction": 8 / 128},
    {"class": "experts", "flops": 1e6},
    {"class": "lm_head", "match": r"^lm_head\.", "rows": 3},
    {"class": "kv", "bytes": 2e6},
]


def load(wm):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "wm.json"
        p.write_text(json.dumps(wm))
        return analysis.load_work_model(str(p))


class BuildWorkModel(unittest.TestCase):
    def test_rules_give_bytes_flops_and_floor(self):
        wm = workmodel.build_work_model(INVENTORY, RULES_TABLE, {"bandwidth_GBps": 1.0, "compute_TFLOPs": 1e-3},
                                        unit="cycle", label="toy")
        W = load(wm)
        rows = {c["name"]: c for c in W["classes"]}
        self.assertEqual(list(rows), ["dense", "experts", "lm_head", "kv"])
        self.assertEqual(rows["dense"]["bytes"], 2 * 1010)               # both layer params, 2 visits
        self.assertEqual(rows["dense"]["flops"], 2 * 500 * 3 * 2)        # only the 2-D one multiplies rows
        self.assertEqual(rows["dense"]["match"], "gemv")
        self.assertEqual(rows["experts"]["bytes"], 800)                  # 8 of 128 experts touched
        self.assertEqual(rows["experts"]["flops"], 1e6)                  # 3-D: FLOPs only from the fixed rule
        self.assertEqual(rows["lm_head"]["flops"], 2 * 2000 * 3)
        self.assertEqual((rows["kv"]["bytes"], rows["kv"]["flops"]), (2e6, 0))
        # floor per class = max(bytes / 1 GB/s, flops / 1 GFLOP/s), in ms
        self.assertAlmostEqual(rows["dense"]["floor_ms"], 6000 / 1e9 * 1e3)
        self.assertEqual(rows["dense"]["bound"], "flops")
        self.assertEqual(rows["kv"]["bound"], "bytes")
        self.assertAlmostEqual(W["floor_ms"], (6000 + 1e6 + 12000 + 2e6) / 1e9 * 1e3)
        self.assertEqual((W["unit"], W["label"]), ("cycle", "toy"))

    def test_a_rule_that_matches_no_parameter_is_an_error(self):
        with self.assertRaises(ValueError):
            workmodel.build_work_model(INVENTORY, [{"class": "x", "match": "^nope"}], {})

    def test_achievable_from_driver_roofline(self):
        drv = {"roofline": {"copy": {"GBps_best": 900.0}, "sum": {"GBps_best": 1000.0},
                            "mm": {"TFLOPs_best": 100.0}}}
        self.assertEqual(workmodel.achievable_from(drv), {"bandwidth_GBps": 1000.0, "compute_TFLOPs": 100.0})
        self.assertEqual(workmodel.achievable_from({"bandwidth_GBps": 5}), {"bandwidth_GBps": 5})

    def test_a_driver_without_rates_is_refused_not_a_zero_floor(self):
        drv = {"schema": "enginetailor.headroom.driver.v1", "env": {}, "phases": {"p": {"starts": [], "cycle_log": []}},
               "roofline": {}}
        with self.assertRaises(ValueError):
            workmodel.achievable_from(drv)

    def test_inkling2_rules_follow_the_layer_schedule(self):
        """Layers 6-17 are visited three times; expert bytes are 8/128 x 3 rows x 0.698 distinct."""
        inv = []
        for i in range(24):
            inv += [param("model.layers.%d.self_attn.q_proj.weight" % i, 100, size=50, ndim=2),
                    param("model.layers.%d.mlp.experts.w13.weight" % i, 12800, ndim=3)]
        inv += [param("lm_head.weight", 1000, size=500, ndim=2), param("draft.fc.weight", 10, size=5, ndim=2)]
        spec = json.loads(RULES.read_text())
        self.assertTrue(all(r.get("note") for r in spec["rules"]))
        rows = {c["name"]: c for c in workmodel.build_work_model(inv, spec["rules"], {})["classes"]}
        self.assertEqual(rows["dense"]["bytes"], 100 * 48)
        self.assertEqual(rows["dense"]["flops"], 2 * 50 * 3 * 48)
        self.assertAlmostEqual(rows["experts"]["bytes"], 12800 * 8 / 128 * 3 * 0.698 * 48)
        self.assertEqual(rows["lm_head"]["bytes"], 1000)
        self.assertEqual(rows["draft"]["bytes"], 10 + 1000)


def headroom(*args):
    return subprocess.run([sys.executable, "-B", "-m", "enginetailor", "headroom", *args], cwd=ROOT,
                          capture_output=True, text=True)


class Cli(unittest.TestCase):
    def test_help(self):
        for cmd in ("report", "compare", "capture", "export", "workmodel"):
            p = headroom(cmd, "--help")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("python -m enginetailor headroom %s" % cmd, p.stdout)
        top = subprocess.run([sys.executable, "-B", "-m", "enginetailor", "--help"], cwd=ROOT, capture_output=True,
                             text=True)
        self.assertIn("headroom", top.stdout)

    def test_workmodel_writes_what_report_reads(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "inv.json").write_text(json.dumps(INVENTORY))
            (d / "rules.json").write_text(json.dumps({"unit": "token", "label": "toy", "source": "test",
                                                      "rules": RULES_TABLE}))
            (d / "drv.json").write_text(json.dumps({"roofline": {"copy": {"GBps_best": 1.0}}}))
            p = headroom("workmodel", "--inventory", str(d / "inv.json"), "--rules", str(d / "rules.json"),
                         "--achievable", str(d / "drv.json"), "--out", str(d / "wm.json"))
            self.assertEqual(p.returncode, 0, p.stderr)
            W = analysis.load_work_model(str(d / "wm.json"))
            self.assertEqual((W["unit"], W["label"], W["source"]), ("token", "toy", "test"))
            self.assertAlmostEqual(json.loads(p.stdout)["floor_ms"], W["floor_ms"])
            (d / "bad.json").write_text(json.dumps([{"class": "x", "match": "^nope"}]))
            p = headroom("workmodel", "--inventory", str(d / "inv.json"), "--rules", str(d / "bad.json"),
                         "--achievable", str(d / "drv.json"), "--out", str(d / "bad-wm.json"))
            self.assertEqual(p.returncode, 2)
            self.assertIn("no parameter matches", p.stderr)


if __name__ == "__main__":
    unittest.main()
