from __future__ import annotations

import os
from pathlib import Path
import unittest

from enginetailor.models.qwen35.loader_moe import (
    build_manifest,
    estimate_memory,
    iter_tensors,
    load_config,
)


class Qwen35ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = os.environ.get("ENGINETAILOR_MODEL_DIR", "")
        if not raw or not (Path(raw) / "model.safetensors.index.json").is_file():
            raise unittest.SkipTest("ENGINETAILOR_MODEL_DIR does not contain the pinned checkpoint")
        cls.model_dir = Path(raw)
        cls.manifest = build_manifest(cls.model_dir)

    def test_exact_text_only_closure(self):
        manifest = self.manifest
        self.assertEqual(manifest.revision, "a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9")
        self.assertEqual(manifest.tensor_count, 74_763)
        self.assertEqual(manifest.total_nbytes, 123_706_066_944)
        self.assertEqual(manifest.dtype_counts, {"BF16": 37_527, "F32": 72, "F8_E4M3": 37_164})
        self.assertEqual(manifest.dtype_nbytes, {
            "BF16": 3_174_325_248,
            "F32": 27_648,
            "F8_E4M3": 120_531_714_048,
        })
        self.assertEqual(manifest.role_counts, {
            "embedding": 1,
            "full_attention": 120,
            "gdn": 432,
            "lm_head": 1,
            "norms_misc": 97,
            "routed_experts": 73_728,
            "router": 48,
            "shared_expert": 336,
        })
        self.assertEqual(manifest.role_nbytes, {
            "embedding": 1_525_678_080,
            "full_attention": 943_845_888,
            "gdn": 3_203_163_648,
            "lm_head": 1_525_678_080,
            "norms_misc": 595_968,
            "routed_experts": 115_978_272_768,
            "router": 75_497_472,
            "shared_expert": 453_335_040,
        })
        self.assertTrue(
            all(
                row.name == "lm_head.weight"
                or row.name.startswith("model.language_model.")
                for row in manifest.tensors
            )
        )

    def test_visual_and_mtp_are_provably_excluded(self):
        manifest = self.manifest
        self.assertEqual(manifest.excluded_tensor_count, 1_893)
        self.assertEqual(manifest.excluded_nbytes, 3_446_246_368)
        self.assertEqual(dict(manifest.excluded_prefix_counts), {"model.visual.": 333, "mtp.": 1_560})
        self.assertFalse(any(row.name.startswith(("model.visual.", "mtp.")) for row in manifest.tensors))
        with self.assertRaisesRegex(ValueError, "refusing excluded tensor"):
            next(iter_tensors(["model.visual.blocks.0.attn.proj.bias"], self.model_dir))
        with self.assertRaisesRegex(ValueError, "refusing excluded tensor"):
            next(iter_tensors(["mtp.fc.weight"], self.model_dir))
        with self.assertRaisesRegex(KeyError, "unknown checkpoint tensors"):
            next(iter_tensors(["model.language_model.not_a_tensor"], self.model_dir))

    def test_architecture_and_native_fp8_contract(self):
        cfg = load_config(self.model_dir)
        self.assertEqual(cfg["num_hidden_layers"], 48)
        self.assertEqual(cfg["layer_types"].count("linear_attention"), 36)
        self.assertEqual(cfg["layer_types"].count("full_attention"), 12)
        self.assertEqual(
            [i for i, kind in enumerate(cfg["layer_types"]) if kind == "full_attention"],
            list(range(3, 48, 4)),
        )
        self.assertEqual(
            (
                cfg["hidden_size"],
                cfg["num_attention_heads"],
                cfg["num_key_value_heads"],
                cfg["head_dim"],
            ),
            (3072, 32, 2, 256),
        )
        self.assertEqual(
            (
                cfg["linear_num_key_heads"],
                cfg["linear_num_value_heads"],
                cfg["linear_key_head_dim"],
                cfg["linear_value_head_dim"],
                cfg["linear_conv_kernel_dim"],
            ),
            (16, 64, 128, 128, 4),
        )
        self.assertEqual((cfg["num_experts"], cfg["num_experts_per_tok"], cfg["moe_intermediate_size"]), (256, 8, 1024))
        self.assertEqual(cfg["shared_expert_intermediate_size"], 1024)
        self.assertEqual(cfg["vocab_size"], 248_320)
        self.assertEqual(cfg["dtype"], "bfloat16")
        self.assertFalse(cfg["tie_word_embeddings"])
        self.assertEqual(cfg["rope_parameters"], {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default",
        })
        quant = cfg["quantization_config"]
        self.assertEqual(quant["quant_method"], "fp8")
        self.assertEqual(quant["activation_scheme"], "dynamic")
        self.assertEqual(quant["weight_block_size"], [128, 128])

    def test_conservative_32k_capacity_estimate(self):
        for batch in (16, 32):
            with self.subTest(batch=batch):
                report = estimate_memory(self.manifest, batch_size=batch)
                self.assertEqual(report["context"], 32768)
                self.assertEqual(report["decode_steps"], 128)
                self.assertEqual(report["state_capacity_tokens"], 32896)
                self.assertEqual(report["fp32_inverse_scale_widening"], 14_713_344)
                self.assertEqual(report["loaded_text_tensors_runtime"], 123_720_780_288)
                self.assertTrue(report["fits"])
                self.assertGreater(report["safety_margin"], 0)


if __name__ == "__main__":
    unittest.main()
