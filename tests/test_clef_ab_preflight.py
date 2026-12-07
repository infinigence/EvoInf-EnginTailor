"""CPU-only checks for the #343 Clef 68.5% A/B pre-flight driver.

No model, no Metal lock, no measurement: these tests exercise case selection,
threshold validation and the report arithmetic with synthetic receipts.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments/clef-ab-preflight-20261113/ab68_driver.py"
if not MODULE_PATH.is_file():
    raise unittest.SkipTest("Clef 68.5% pre-flight driver is not projected into this checkout")
SPEC = importlib.util.spec_from_file_location("clef_ab68_driver_under_test", MODULE_PATH)
assert SPEC and SPEC.loader
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def case(case_id, tokens, stratum="inventory/0-511"):
    return {"id": case_id, "suite": "local-dev", "total_tokens": tokens,
            "stratum": stratum, "request_sha256": "0" * 64}


SHORT = [case("a", 367), case("b", 400), case("c", 405), case("d", 434), case("e", 448)]
LONG = case("long", 3514, "inventory/2048-4096")


class CaseSelectionTest(unittest.TestCase):
    def test_short5_selects_exactly_the_five_short_cases(self):
        selection = {"cases": [*SHORT, LONG]}
        chosen = DRIVER.select_cases(selection, "short5")
        self.assertEqual([item["id"] for item in chosen], ["a", "b", "c", "d", "e"])

    def test_registered_keeps_the_suite_order(self):
        selection = {"cases": [LONG, *SHORT]}
        chosen = DRIVER.select_cases(selection, "registered")
        self.assertEqual([item["id"] for item in chosen], ["long", "a", "b", "c", "d", "e"])

    def test_explicit_order_is_kept(self):
        selection = {"cases": [*SHORT, LONG]}
        chosen = DRIVER.select_cases(selection, "registered", "e,a")
        self.assertEqual([item["id"] for item in chosen], ["e", "a"])

    def test_unknown_and_duplicate_ids_are_rejected(self):
        selection = {"cases": [*SHORT, LONG]}
        with self.assertRaises(DRIVER.PlanError):
            DRIVER.select_cases(selection, "registered", "a,missing")
        with self.assertRaises(DRIVER.PlanError):
            DRIVER.select_cases(selection, "registered", "a,a")

    def test_short5_rejects_a_sixth_short_case(self):
        selection = {"cases": [*SHORT, case("extra", 500), LONG]}
        with self.assertRaises(DRIVER.PlanError):
            DRIVER.select_cases(selection, "short5")


class ThresholdTest(unittest.TestCase):
    def kwargs(self, **overrides):
        values = dict(blocks=5, aa_runs=4, accepted_swapout_pages=1024,
                      max_void_retries=3, max_case_regression=0.03, parity_max_dp=0.035,
                      gate_disk_gib=20.0, gate_swap_gib=3.0, max_load=4.0,
                      max_rss_gib=8.0, max_process_rss_gib=10.0,
                      swap_used_cap_gib=8.0, disk_hard_gib=8.0,
                      hard_timeout_s=900.0, heartbeat_s=180.0,
                      total_timeout_s=10800.0, expected_peak_gib=7.02)
        values.update(overrides)
        return DRIVER.validate_limits(**values)

    def test_defaults_are_valid(self):
        self.assertEqual(self.kwargs(), [])

    def test_bad_rounds_and_rss_are_reported(self):
        errors = self.kwargs(blocks=6, aa_runs=1, max_rss_gib=7.0)
        self.assertTrue(any("--blocks" in error for error in errors))
        self.assertTrue(any("--aa-runs" in error for error in errors))
        self.assertTrue(any("--max-rss-gib" in error for error in errors))

    def test_timeout_order_is_enforced(self):
        self.assertTrue(any("--hard-timeout-s must be at least" in error
                            for error in self.kwargs(hard_timeout_s=10.0)))
        self.assertTrue(any("must exceed --heartbeat-s" in error
                            for error in self.kwargs(hard_timeout_s=60.0, heartbeat_s=180.0)))
        self.assertTrue(any("--total-timeout-s" in error
                            for error in self.kwargs(total_timeout_s=900.0)))


class ParsingTest(unittest.TestCase):
    def test_swap_usage_units(self):
        self.assertEqual(DRIVER.parse_swap_usage_mib("used = 893.56M"), 893.56)
        self.assertAlmostEqual(DRIVER.parse_swap_usage_mib("used = 1.20G"), 1228.8)
        self.assertIsNone(DRIVER.parse_swap_usage_mib("no swap field"))

    def test_expected_peaks_follow_the_longest_case(self):
        short = DRIVER.expected_peaks(SHORT)
        self.assertEqual((short["A"], short["B"], short["key"]), (6.58, 5.65, "short5"))
        full = DRIVER.expected_peaks([*SHORT, LONG])
        self.assertEqual((full["A"], full["B"], full["key"]), (7.02, 6.13, "registered"))

    def test_sign_test_matches_the_registered_five_block_case(self):
        self.assertAlmostEqual(DRIVER.sign_test_one_sided_p([0.1] * 5), 0.03125)
        self.assertAlmostEqual(DRIVER.sign_test_one_sided_p([0.1, -0.1, 0.1, 0.1, 0.1]), 0.1875)


class ReportTest(unittest.TestCase):
    def _receipt(self, path, a_ms, b_ms, peak_gib):
        data = {"samples": [
            {"id": "short", "stratum": "inventory/0-511", "milliseconds": a_ms,
             "probabilities": {"q": {"a": 0.7, "b": 0.3}},
             "peak": peak_gib * 2 ** 30},
            {"id": "long", "stratum": "inventory/2048-4096", "milliseconds": b_ms,
             "probabilities": {"q": {"a": 0.7, "b": 0.3}},
             "peak": peak_gib * 2 ** 30}]}
        path.write_text(json.dumps(data))

    def test_report_arithmetic_on_synthetic_receipts(self):
        cases = [case("short", 400), case("long", 3514, "inventory/2048-4096")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = []
            block_rows = []
            for index in range(2):
                a_path = root / f"block-{index}-A.json"
                b_path = root / f"block-{index}-B.json"
                self._receipt(a_path, 1000.0, 2000.0, 7.0)
                self._receipt(b_path, 900.0, 1800.0, 6.0)
                outputs.append({"A": a_path, "B": b_path})
                block_rows.append({
                    "index": index, "order": "AB" if index == 0 else "BA",
                    "A": {"geomean_ms": math.sqrt(1000.0 * 2000.0), "pages": {},
                          "void_retries": 0},
                    "B": {"geomean_ms": math.sqrt(900.0 * 1800.0), "pages": {},
                          "void_retries": 0},
                    "gain": 0.10})
            aa_runs = [{"geomean_ms": math.sqrt(1000.0 * 2000.0),
                        "samples": [
                            {"id": "short", "stratum": "inventory/0-511",
                             "milliseconds": 1000.0},
                            {"id": "long", "stratum": "inventory/2048-4096",
                             "milliseconds": 2000.0}],
                        "void_retries": 0},
                       {"geomean_ms": math.sqrt(1000.0 * 2000.0) * 1.004,
                        "samples": [
                            {"id": "short", "stratum": "inventory/0-511",
                             "milliseconds": 1004.0},
                            {"id": "long", "stratum": "inventory/2048-4096",
                             "milliseconds": 2008.0}],
                        "void_retries": 0}]
            plan = {
                "suite": {"registered": True, "case_set": "registered"},
                "cases": cases,
                "baseline_commit": "0" * 40,
                "candidate_commit": "1" * 40,
                "candidate_env": {"CLEF_ANE_INT8": "7168"},
                "thresholds": {}, "timeouts": {},
                "expected_peak_gib": {"A": 7.02, "B": 6.13},
                "allow_new_ane_packages": False,
            }
            args = SimpleNamespace(parity_max_dp=0.035, max_rss_gib=8.0,
                                   max_process_rss_gib=10.0,
                                   max_case_regression=0.03, label="test")
            report = DRIVER.build_report(
                plan=plan, args=args, cases=cases, aa_runs=aa_runs,
                block_rows=block_rows, outputs=outputs, voids=[],
                host={"ok": True},
                cache_before={"packages": 32},
                cache_after={"clean": True, "new": [], "before": 32, "after": 32})
            self.assertEqual(report["verdict"], "PASS")
            self.assertTrue(report["timing_passed"])
            self.assertTrue(report["parity_passed"])
            self.assertAlmostEqual(report["median_gain"], 0.10, places=6)
            self.assertEqual(report["positive_blocks"], 2)
            self.assertEqual(report["void_retries_total"], 0)
            self.assertAlmostEqual(report["max_case_regression"], -0.10, places=6)
            self.assertEqual(set(report["per_stratum"]), {"0-511", "2048-4096"})

    def test_subset_is_flagged_as_supplementary(self):
        cases = [case("short", 400)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_path, b_path = root / "A.json", root / "B.json"
            self._receipt(a_path, 1000.0, 2000.0, 7.0)
            self._receipt(b_path, 900.0, 1800.0, 6.0)
            plan = {"suite": {"registered": False, "case_set": "short5"},
                    "cases": cases, "baseline_commit": "0" * 40,
                    "candidate_commit": "1" * 40, "candidate_env": {}, "thresholds": {},
                    "timeouts": {}, "expected_peak_gib": {"A": 6.58, "B": 5.65},
                    "allow_new_ane_packages": False}
            args = SimpleNamespace(parity_max_dp=0.035, max_rss_gib=8.0,
                                   max_process_rss_gib=10.0,
                                   max_case_regression=0.03, label="subset")
            report = DRIVER.build_report(
                plan=plan, args=args, cases=cases,
                aa_runs=[{"geomean_ms": 1000.0, "samples": [
                    {"id": "short", "stratum": "inventory/0-511", "milliseconds": 1000.0}],
                    "void_retries": 0},
                    {"geomean_ms": 1005.0, "samples": [
                        {"id": "short", "stratum": "inventory/0-511",
                         "milliseconds": 1005.0}], "void_retries": 0}],
                block_rows=[{"index": 0, "order": "AB",
                             "A": {"geomean_ms": 1000.0, "pages": {}, "void_retries": 0},
                             "B": {"geomean_ms": 900.0, "pages": {}, "void_retries": 0},
                             "gain": 0.10}],
                outputs=[{"A": a_path, "B": b_path}], voids=[],
                host={}, cache_before={"packages": 32},
                cache_after={"clean": True, "new": [], "before": 32, "after": 32})
            self.assertTrue(report["supplementary"])
            self.assertIn("not registered 8-case coverage", report["claim_scope"])


if __name__ == "__main__":
    unittest.main()
