"""Unit tests for analytical MFU / Effective-BW estimates."""

from __future__ import annotations

import math
import unittest

from enginetailor.perf_metrics import (
    DEVICE_PEAKS,
    METRICS_VERSION,
    QWEN3_4B,
    QWEN3_4B_WEIGHT_BYTES_BF16,
    QWEN35_2B,
    attach_perf_estimate,
    estimate_row,
    linear_flops,
    model_cost,
    resolve_device,
    resolve_model,
)


class ResolveTests(unittest.TestCase):
    def test_model_aliases(self):
        self.assertIs(resolve_model("Qwen/Qwen3-4B"), QWEN3_4B)
        self.assertIs(resolve_model("/mnt/models/Qwen3-4B"), QWEN3_4B)
        self.assertIs(resolve_model("Qwen/Qwen3.5-2B"), QWEN35_2B)
        self.assertIs(resolve_model("models--Qwen--Qwen3.5-2B"), QWEN35_2B)
        self.assertIsNone(resolve_model("Llama-3-8B"))

    def test_device_aliases(self):
        self.assertEqual(resolve_device("NVIDIA SM100")["slug"], "sm100")
        self.assertEqual(resolve_device("NVIDIA SM103 SXM6 AC")["slug"], "sm103")
        self.assertEqual(
            resolve_device("NVIDIA GeForce RTX 5070 Laptop GPU")["slug"],
            "rtx5070_laptop",
        )
        self.assertIsNone(resolve_device("NVIDIA SM90"))


class CostTests(unittest.TestCase):
    def test_weight_bytes_match_calibration(self):
        self.assertEqual(QWEN3_4B["weight_bytes_bf16"], QWEN3_4B_WEIGHT_BYTES_BF16)

    def test_batch_scales_linear_flops(self):
        f1 = linear_flops(QWEN3_4B, tokens=1, batch=1)
        f16 = linear_flops(QWEN3_4B, tokens=1, batch=16)
        self.assertAlmostEqual(f16 / f1, 16.0, places=9)

    def test_decode_mean_context(self):
        fl_lo, by_lo = model_cost(
            metric="decode_ms_step",
            batch=1,
            input_len=64,
            output_len=1,
            cfg=QWEN3_4B,
            elem=2,
        )
        fl_hi, by_hi = model_cost(
            metric="decode_ms_step",
            batch=1,
            input_len=64,
            output_len=256,
            cfg=QWEN3_4B,
            elem=2,
        )
        self.assertGreater(fl_hi, fl_lo)
        self.assertGreater(by_hi, by_lo)
        # weights dominate; KV term grows with mean ctx
        self.assertGreater(by_hi, QWEN3_4B_WEIGHT_BYTES_BF16)
        self.assertAlmostEqual(by_lo, QWEN3_4B_WEIGHT_BYTES_BF16 +
                               36 * 2 * 8 * 128 * 2 * 64, places=3)

    def test_prefill_quadratic_attention(self):
        fl64, _ = model_cost(
            metric="prefill_ms", batch=1, input_len=64, output_len=1, cfg=QWEN3_4B, elem=2
        )
        fl256, _ = model_cost(
            metric="prefill_ms", batch=1, input_len=256, output_len=1, cfg=QWEN3_4B, elem=2
        )
        # attention term alone scales ~16x from 64->256; total should grow more than linear
        lin64 = linear_flops(QWEN3_4B, 64, 1)
        lin256 = linear_flops(QWEN3_4B, 256, 1)
        attn64 = fl64 - lin64
        attn256 = fl256 - lin256
        self.assertAlmostEqual(attn256 / attn64, 16.0, places=6)


class EstimateRowTests(unittest.TestCase):
    def _decode_row(self, **kw):
        base = {
            "stack": "enginetailor",
            "metric": "decode_ms_step",
            "batch": 1,
            "input_len": 64,
            "output_len": 256,
            "ms_step": 2.645,
            "dtype": "bfloat16",
            "model": "Qwen/Qwen3-4B",
            "hw": "NVIDIA SM100",
        }
        base.update(kw)
        return base

    def test_happy_path_mfu_bw(self):
        est = estimate_row(self._decode_row())
        self.assertEqual(est["version"], METRICS_VERSION)
        self.assertEqual(est["source"], "estimated")
        self.assertEqual(est["peak_source"], "measured:sm100")
        self.assertIsNotNone(est["mfu"])
        self.assertIsNotNone(est["effective_bw_gbs"])
        self.assertIsNotNone(est["bw_utilization"])
        self.assertGreater(est["mfu"], 0)
        self.assertLess(est["mfu"], 1.0)  # far from peak at ~2.6ms
        # Effective BW should be in the same ballpark as weight_bytes / time
        elapsed = 2.645 / 1e3
        approx = QWEN3_4B_WEIGHT_BYTES_BF16 / elapsed / 1e9
        self.assertAlmostEqual(est["effective_bw_gbs"] / approx, 1.0, delta=0.05)

    def test_same_cost_across_stacks(self):
        a = estimate_row(self._decode_row(stack="enginetailor", ms_step=2.6))
        b = estimate_row(self._decode_row(stack="sglang", ms_step=3.2))
        self.assertEqual(a["model_flops"], b["model_flops"])
        self.assertEqual(a["estimated_bytes"], b["estimated_bytes"])
        self.assertEqual(a["peak_source"], b["peak_source"])
        self.assertGreater(a["mfu"], b["mfu"])

    def test_sm103_peak(self):
        est = estimate_row(self._decode_row(hw="NVIDIA SM103 SXM6 AC"))
        self.assertEqual(est["device_slug"], "sm103")
        self.assertEqual(est["peak_source"], DEVICE_PEAKS["sm103"]["source"])

    def test_unknown_model(self):
        est = estimate_row(self._decode_row(model="mystery-7b"))
        self.assertIsNone(est["mfu"])
        self.assertEqual(est["reason"], "unknown_model")

    def test_unknown_device(self):
        est = estimate_row(self._decode_row(hw="NVIDIA SM90"))
        self.assertEqual(est["reason"], "unknown_device")

    def test_incomplete_shape(self):
        row = self._decode_row()
        del row["input_len"]
        est = estimate_row(row)
        self.assertEqual(est["reason"], "incomplete_shape")

    def test_historical_dtype_default(self):
        row = self._decode_row()
        del row["dtype"]
        est = estimate_row(row)
        self.assertEqual(est["dtype"], "bfloat16")
        self.assertIsNotNone(est["mfu"])

    def test_attach_and_reuse_version(self):
        row = attach_perf_estimate(self._decode_row())
        self.assertIn("perf_estimate", row)
        again = estimate_row(row)
        self.assertIs(again, row["perf_estimate"])

    def test_prefill_row(self):
        est = estimate_row({
            "stack": "enginetailor",
            "metric": "prefill_ms",
            "batch": 1,
            "input_len": 2048,
            "output_len": 1,
            "ms": 18.0,
            "dtype": "bfloat16",
            "model": "Qwen/Qwen3-4B",
            "hw": "NVIDIA SM100",
        })
        self.assertIsNotNone(est["mfu"])
        self.assertGreater(est["model_flops"], linear_flops(QWEN3_4B, 2048, 1))


if __name__ == "__main__":
    unittest.main()
