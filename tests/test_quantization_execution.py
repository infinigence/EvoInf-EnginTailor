from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enginetailor.quantization import (
    HardwareEnvelope,
    load_quant_artifact,
    select_execution_adapter,
)

from test_quantization_contract import VALID_ARTIFACT


class ExecutionAdapterTests(unittest.TestCase):
    def _artifact(self, root: Path, *, platform: str):
        data = json.loads(json.dumps(VALID_ARTIFACT))
        if platform == "metal":
            data["format"] = "derived-ptq"
        else:
            data["artifact_id"] = "qwen3-4b-cuda-fp8"
            data["format"] = "derived-ptq"
            data["method"]["name"] = "dynamic-rowwise-fp8"
            data["quantization"]["weights"].update(
                {
                    "dtype": "fp8_e4m3",
                    "bits": 8,
                    "scheme": "per-output-channel",
                    "group_size": None,
                }
            )
            data["quantization"]["activations"] = {
                "dtype": "fp8_e4m3",
                "bits": 8,
                "scheme": "per-token",
            }
        path = root / f"{platform}.json"
        path.write_text(json.dumps(data))
        return load_quant_artifact(path)

    def test_selects_real_cuda_and_metal_execution_adapters_independently(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            metal_artifact = self._artifact(root, platform="metal")
            cuda_artifact = self._artifact(root, platform="cuda")

            metal = select_execution_adapter(
                metal_artifact,
                HardwareEnvelope(
                    platform="metal",
                    device="metal:0",
                    total_memory_bytes=100,
                    allocatable_memory_bytes=100,
                    features=frozenset({"metal", "mlx_quantized_matmul"}),
                    measurement="test-probe",
                ),
            )
            cuda = select_execution_adapter(
                cuda_artifact,
                HardwareEnvelope(
                    platform="cuda",
                    device="cuda:0",
                    total_memory_bytes=100,
                    allocatable_memory_bytes=100,
                    features=frozenset({"cuda", "fp8_tensor_core"}),
                    measurement="test-probe",
                ),
            )

        self.assertEqual(metal.adapter_id, "metal-mlx-w8-scoped-lmhead")
        self.assertEqual(
            metal.implementation,
            "enginetailor.models.mlx.runner:_install_scoped_w8_projections+_install_w8_lmhead_table",
        )
        self.assertEqual(cuda.adapter_id, "cuda-torch-fp8")
        self.assertEqual(cuda.implementation, "enginetailor.backends.fp8_gemm")


if __name__ == "__main__":
    unittest.main()
