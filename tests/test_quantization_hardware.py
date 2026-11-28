from __future__ import annotations

import unittest

from enginetailor.quantization import (
    HardwareEnvelope,
    admit_peak_memory,
    detect_cuda_envelope,
    detect_metal_envelope,
)


class HardwareEnvelopeTests(unittest.TestCase):
    def test_memory_admission_uses_the_full_allocatable_hardware_envelope(self):
        envelope = HardwareEnvelope(
            platform="cuda",
            device="cuda:0",
            total_memory_bytes=100,
            allocatable_memory_bytes=60,
            features=frozenset({"sm_90", "fp8"}),
            measurement="test-probe",
        )

        at_limit = admit_peak_memory(60, envelope)
        over_limit = admit_peak_memory(61, envelope)

        self.assertTrue(at_limit.accepted)
        self.assertEqual(at_limit.remaining_bytes, 0)
        self.assertFalse(over_limit.accepted)
        self.assertEqual(over_limit.over_by_bytes, 1)

    def test_cuda_and_metal_probes_expose_current_allocatable_memory_without_haircut(self):
        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def mem_get_info(_device):
                return 60, 100

            @staticmethod
            def get_device_capability(_device):
                return 9, 0

            @staticmethod
            def get_device_name(_device):
                return "Test CUDA"

        class Torch:
            cuda = Cuda()

        class Mlx:
            @staticmethod
            def quantized_matmul():
                raise AssertionError("capability probe must not execute a matmul")

        cuda = detect_cuda_envelope(device=0, torch_module=Torch())
        metal = detect_metal_envelope(
            total_memory_bytes=100,
            allocatable_memory_bytes=60,
            mlx_module=Mlx(),
        )

        self.assertEqual(cuda.allocatable_memory_bytes, 60)
        self.assertIn("fp8_tensor_core", cuda.features)
        self.assertEqual(metal.allocatable_memory_bytes, 60)
        self.assertIn("mlx_quantized_matmul", metal.features)


if __name__ == "__main__":
    unittest.main()
