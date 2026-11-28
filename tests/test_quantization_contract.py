from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enginetailor.quantization import QuantizationContractError, load_quant_artifact


VALID_ARTIFACT = {
    "schema_version": 1,
    "artifact_id": "qwen3-4b-mlx-w8-g64",
    "format": "mlx-packed",
    "source": {
        "model": "Qwen/Qwen3-4B",
        "revision": "1" * 40,
    },
    "method": {
        "name": "weight-only-affine",
        "training_free": True,
        "uses_gradients": False,
        "optimizer_steps": 0,
    },
    "quantization": {
        "weights": {
            "dtype": "int8",
            "bits": 8,
            "scheme": "affine",
            "group_size": 64,
        },
        "activations": {"dtype": "bf16"},
        "kv_cache": {"dtype": "bf16"},
        "compute": {
            "input_dtype": "bf16",
            "accumulator_dtype": "fp32",
            "output_dtype": "bf16",
        },
        "scope": {
            "include_roles": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "exclude_roles": ["rmsnorm"],
            "dispatch": {"max_tokens_per_forward": 1},
        },
    },
}


class QuantArtifactContractTests(unittest.TestCase):
    def test_loads_training_free_quant_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "quant-artifact.json"
            path.write_text(json.dumps(VALID_ARTIFACT))

            artifact = load_quant_artifact(path)

        self.assertEqual(artifact.artifact_id, "qwen3-4b-mlx-w8-g64")
        self.assertEqual(artifact.format, "mlx-packed")
        self.assertEqual(artifact.quantization.weights.bits, 8)
        self.assertEqual(artifact.quantization.compute.accumulator_dtype, "fp32")
        self.assertEqual(artifact.quantization.scope.exclude_roles, ("rmsnorm",))
        self.assertEqual(
            artifact.quantization.scope.dispatch["max_tokens_per_forward"], 1
        )

    def test_rejects_training_or_gradient_based_quantization(self):
        invalid_methods = (
            {"training_free": False, "uses_gradients": False, "optimizer_steps": 0},
            {"training_free": True, "uses_gradients": True, "optimizer_steps": 0},
            {"training_free": True, "uses_gradients": False, "optimizer_steps": 1},
        )
        for method_fields in invalid_methods:
            with self.subTest(method=method_fields), tempfile.TemporaryDirectory() as td:
                data = json.loads(json.dumps(VALID_ARTIFACT))
                data["method"].update(method_fields)
                path = Path(td) / "quant-artifact.json"
                path.write_text(json.dumps(data))

                with self.assertRaisesRegex(
                    QuantizationContractError, "training-free"
                ):
                    load_quant_artifact(path)

    def test_preserves_training_free_calibration_and_search_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            data = json.loads(json.dumps(VALID_ARTIFACT))
            data["method"]["calibration"] = {
                "dataset": "pinned-calibration-slice",
                "dataset_sha256": "2" * 64,
                "samples": 128,
            }
            data["method"]["search"] = {
                "kind": "role-layer-mask",
                "uses_backward": False,
            }
            path = Path(td) / "quant-artifact.json"
            path.write_text(json.dumps(data))

            artifact = load_quant_artifact(path)

        self.assertEqual(
            artifact.method.calibration["dataset"], "pinned-calibration-slice"
        )
        self.assertEqual(artifact.method.search["kind"], "role-layer-mask")

    def test_rejects_unknown_artifact_format_before_backend_selection(self):
        with tempfile.TemporaryDirectory() as td:
            data = json.loads(json.dumps(VALID_ARTIFACT))
            data["format"] = "vendor-magic"
            path = Path(td) / "quant-artifact.json"
            path.write_text(json.dumps(data))

            with self.assertRaisesRegex(
                QuantizationContractError, "artifact format"
            ):
                load_quant_artifact(path)

    def test_rejects_mutable_weight_revision(self):
        with tempfile.TemporaryDirectory() as td:
            data = json.loads(json.dumps(VALID_ARTIFACT))
            data["source"]["revision"] = "main"
            path = Path(td) / "quant-artifact.json"
            path.write_text(json.dumps(data))

            with self.assertRaisesRegex(
                QuantizationContractError, "immutable"
            ):
                load_quant_artifact(path)


if __name__ == "__main__":
    unittest.main()
