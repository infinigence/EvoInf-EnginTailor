"""Tests for dual-anchor, dispatch-aware, parallelism-aware roofline & headroom ledger."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enginetailor import roofline
from orchestrate.campaign import advisory


class AttainableRooflineTest(unittest.TestCase):
    def _sample_peaks(self) -> roofline.Peaks:
        return roofline.Peaks(
            hbm_bw_bytes_s=1094e9,
            tc_flops_s=110.8e12,
            source="measured:m5ultra",
            detail={"read_only_gbs": 1094.0, "read_write_gbs": 937.0},
            read_only_bw_bytes_s=1094e9,
            read_write_bw_bytes_s=937e9,
            dispatch_overhead_us=3.71,
            backend="mlx",
        )

    def test_dual_anchor_and_dispatch_and_parallelism_floors(self):
        peaks = self._sample_peaks()
        # Read-write anchor gives higher floor than read-only anchor for identical bytes
        ro = roofline.classify_attainable(0, 1e9, 2.0, peaks, bw_anchor="read_only")
        rw = roofline.classify_attainable(0, 1e9, 2.0, peaks, bw_anchor="read_write")
        self.assertEqual(ro["bw_anchor"], "read_only")
        self.assertEqual(rw["bw_anchor"], "read_write")
        self.assertGreater(rw["attainable_ms"], ro["attainable_ms"])

        # Dispatch-limited tiny op chain (300 dispatches * 3.71 us = 1.113 ms >> tiny bytes)
        disp = roofline.classify_attainable(1e6, 1e6, 2.0, peaks, dispatches=300, bw_anchor="read_write")
        self.assertEqual(disp["floor_regime"], "dispatch_limited")
        self.assertGreater(disp["attainable_ms"], 1.1)

        # Parallelism-limited MoE routed experts override naive byte floor
        moe = roofline.classify_attainable(
            1.835e10, 3.852e9, 6.40, peaks, dispatches=120, bw_anchor="read_only", parallelism_floor_ms=6.20
        )
        self.assertEqual(moe["floor_regime"], "parallelism_limited")
        self.assertAlmostEqual(moe["attainable_ms"], 6.20, places=3)
        self.assertAlmostEqual(moe["recoverable_ms"], 0.20, places=3)

    def test_conserved_headroom_ledger_and_cli_integration(self):
        peaks = self._sample_peaks()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            peaks_path = roofline.save_peaks(peaks, calib_dir=root / "cal", slug="m5ultra")
            loaded = roofline.load_peaks(calib_dir=root / "cal", slug="m5ultra")
            self.assertEqual(loaded.backend, "mlx")
            self.assertAlmostEqual(loaded.read_only_bw_gbs, 1094.0, places=1)
            self.assertAlmostEqual(loaded.read_write_bw_gbs, 937.0, places=1)
            self.assertAlmostEqual(loaded.dispatch_overhead_us, 3.71, places=2)

            spec = {
                "unit": "cycle",
                "reference_ms": 15.78,
                "gpu_busy_ms": 14.80,
                "idle_overhead_ms": 0.98,
                "constraint_tax_pct": 0.0,
                "ops": [
                    {
                        "name": "routed_experts",
                        "bytes": 3.852e9,
                        "flops": 1.835e10,
                        "measured_ms": 6.40,
                        "dispatches": 120,
                        "bw_anchor": "read_only",
                        "parallelism_floor_ms": 6.20,
                    },
                    {
                        "name": "dense_gemv",
                        "bytes": 2.988e9,
                        "flops": 7.854e9,
                        "measured_ms": 4.20,
                        "dispatches": 96,
                        "bw_anchor": "read_only",
                    },
                    {
                        "name": "attention_and_glue",
                        "bytes": 1.5e9,
                        "flops": 2.1e9,
                        "measured_ms": 4.20,
                        "dispatches": 180,
                        "bw_anchor": "read_write",
                    },
                ],
            }
            spec_path = root / "spec.json"
            out_path = root / "ledger.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            roofline.main(["ledger", "--spec", str(spec_path), "--peaks", str(peaks_path), "--out", str(out_path)])
            ledger = json.loads(out_path.read_text(encoding="utf-8"))

            # Exact 4-bucket conservation
            bucket_sum = (
                ledger["physical_floor_ms"]
                + ledger["kernel_excess_ms"]
                + ledger["idle_overhead_ms"]
                + ledger["unattributed_ms"]
            )
            self.assertAlmostEqual(bucket_sum, ledger["reference_ms"], places=3)

            # Seamless handoff into campaign advisory parser
            parsed = advisory.parse_headroom(out_path)
            self.assertEqual(parsed["source_schema"], "enginetailor.headroom.ledger.v1")
            self.assertTrue(parsed["has_floor_model"])
            self.assertGreater(parsed["attainable_pct"], 70.0)


if __name__ == "__main__":
    unittest.main()
