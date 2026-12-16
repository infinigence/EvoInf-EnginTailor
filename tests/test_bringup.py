"""Tests for `enginetailor.bringup` (Phase-0 scaffold and interleaved A/A calibration)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enginetailor import bringup


class BringupTest(unittest.TestCase):
    def test_scaffold_generates_runnable_gate_and_bench_and_guards_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_model"
            dry = bringup.scaffold_family(
                "demo_model", modality="llm", precision="fp8", out_dir=out_dir, dry_run=True
            )
            self.assertTrue(dry["dry_run"])
            self.assertFalse(out_dir.exists())

            res = bringup.scaffold_family(
                "demo_model", modality="llm", precision="fp8", out_dir=out_dir
            )
            self.assertEqual(len(res["files"]), 5)
            for name in ("__init__.py", "model.py", "gate.py", "bench.py", "BRINGUP-CHECKLIST.md"):
                self.assertTrue((out_dir / name).is_file(), name)

            with self.assertRaises(FileExistsError):
                bringup.scaffold_family("demo_model", modality="llm", out_dir=out_dir)

            # Generated gate --negative-control must convict placeholder corruption -> CONTROL PASS
            neg = subprocess.run(
                [sys.executable, str(out_dir / "gate.py"), "--negative-control"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(neg.returncode, 0, neg.stderr)
            self.assertIn("CONTROL PASS", neg.stdout)

            # Generated bench emits parseable METRIC latency_ms=...
            bench = subprocess.run(
                [sys.executable, str(out_dir / "bench.py"), "--repeats", "2", "--delay-ms", "1.0"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bench.returncode, 0, bench.stderr)
            self.assertIn("METRIC latency_ms=", bench.stdout)

    def test_calibration_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "enginetailor", "bringup", "calibrate-aa", "--help"],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--max-drift-pct", result.stdout)

    def test_calibrate_aa_pass_and_fail_and_cli_output(self):
        stable = iter(["METRIC t=10.00", "METRIC t=10.02", "METRIC t=10.01", "METRIC t=10.03"])
        ok = bringup.calibrate_aa(
            "echo ok", r"t=([0-9.]+)", pairs=2, max_drift_pct=0.5, runner=lambda: next(stable)
        )
        self.assertTrue(ok["passed"])
        self.assertLessEqual(ok["max_pair_drift_pct"], 0.5)
        self.assertAlmostEqual(ok["recommended_mde_pct"], 2.0 * ok["recommended_noise_floor_pct"], places=3)

        noisy = iter(["METRIC t=10.00", "METRIC t=10.50", "METRIC t=10.00", "METRIC t=10.05"])
        bad = bringup.calibrate_aa(
            "echo bad", r"t=([0-9.]+)", pairs=2, max_drift_pct=0.5, runner=lambda: next(noisy)
        )
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["max_pair_drift_pct"], 4.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "aa.json"
            cmd = f'{sys.executable} -c "print(\'METRIC latency_ms=12.50\')"'
            rc = bringup.main([
                "calibrate-aa", "--command", cmd, "--metric-regex", r"latency_ms=([0-9.]+)",
                "--pairs", "2", "--max-drift-pct", "0.5", "--out", str(out_json),
            ])
            self.assertEqual(rc, 0)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], bringup.AA_SCHEMA)
            self.assertTrue(doc["passed"])


if __name__ == "__main__":
    unittest.main()
