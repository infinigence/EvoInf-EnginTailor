from __future__ import annotations

import unittest

from enginetailor.quantization import (
    HardwareEnvelope,
    QualityVerdict,
    admit_peak_memory,
    admit_quantization,
)


class QuantizationAdmissionTests(unittest.TestCase):
    def test_requires_both_oracles_hardware_fit_and_performance_gate(self):
        resource = admit_peak_memory(
            60,
            HardwareEnvelope(
                platform="cuda",
                device="cuda:0",
                total_memory_bytes=100,
                allocatable_memory_bytes=60,
                features=frozenset({"cuda"}),
                measurement="test-probe",
            ),
        )

        accepted = admit_quantization(
            execution_gate_passed=True,
            quality_verdict=QualityVerdict(accepted=True, failures=()),
            resource_admission=resource,
            performance_gate_passed=True,
        )
        rejected = admit_quantization(
            execution_gate_passed=False,
            quality_verdict=QualityVerdict(accepted=True, failures=()),
            resource_admission=resource,
            performance_gate_passed=True,
        )

        self.assertTrue(accepted.accepted)
        self.assertEqual(accepted.failures, ())
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.failures, ("execution-oracle",))


if __name__ == "__main__":
    unittest.main()
