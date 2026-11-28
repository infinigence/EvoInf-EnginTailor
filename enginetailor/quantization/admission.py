"""Final admission join for a quantized deployment candidate."""

from __future__ import annotations

from dataclasses import dataclass

from enginetailor.quantization.hardware import ResourceAdmission
from enginetailor.quantization.quality import QualityVerdict


@dataclass(frozen=True)
class QuantizationAdmission:
    accepted: bool
    failures: tuple[str, ...]


def admit_quantization(
    *,
    execution_gate_passed: bool,
    quality_verdict: QualityVerdict,
    resource_admission: ResourceAdmission,
    performance_gate_passed: bool,
) -> QuantizationAdmission:
    """Join independent receipts without weakening any authority."""

    failures = []
    if not execution_gate_passed:
        failures.append("execution-oracle")
    if not quality_verdict.accepted:
        failures.append("quality-oracle")
    if not resource_admission.accepted:
        failures.append("hardware-envelope")
    if not performance_gate_passed:
        failures.append("performance-gate")
    return QuantizationAdmission(
        accepted=not failures,
        failures=tuple(failures),
    )
