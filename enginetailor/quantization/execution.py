"""Backend-neutral selection of quantized execution implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from enginetailor.quantization.contract import QuantArtifact
from enginetailor.quantization.hardware import HardwareEnvelope


class ExecutionCompatibilityError(ValueError):
    """No registered execution implementation can consume an artifact."""


@dataclass(frozen=True)
class ExecutionAdapter:
    adapter_id: str
    platform: str
    implementation: str
    artifact_formats: frozenset[str]
    weight_dtypes: frozenset[str]
    weight_schemes: frozenset[str]
    activation_dtypes: frozenset[str]
    required_features: frozenset[str]

    def incompatibilities(
        self,
        artifact: QuantArtifact,
        envelope: HardwareEnvelope,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        weight = artifact.quantization.weights
        activation = artifact.quantization.activations
        if self.platform != envelope.platform:
            reasons.append(
                f"platform {envelope.platform!r} != required {self.platform!r}"
            )
        if artifact.format not in self.artifact_formats:
            reasons.append(f"artifact format {artifact.format!r} is unsupported")
        if weight.dtype not in self.weight_dtypes:
            reasons.append(f"weight dtype {weight.dtype!r} is unsupported")
        if weight.scheme not in self.weight_schemes:
            reasons.append(f"weight scheme {weight.scheme!r} is unsupported")
        if activation.dtype not in self.activation_dtypes:
            reasons.append(f"activation dtype {activation.dtype!r} is unsupported")
        missing_features = self.required_features - envelope.features
        if missing_features:
            reasons.append(
                "missing hardware/runtime features: "
                + ", ".join(sorted(missing_features))
            )
        return tuple(reasons)


BUILTIN_EXECUTION_ADAPTERS = (
    ExecutionAdapter(
        adapter_id="cuda-torch-fp8",
        platform="cuda",
        implementation="enginetailor.backends.fp8_gemm",
        artifact_formats=frozenset({"derived-ptq"}),
        weight_dtypes=frozenset({"fp8_e4m3"}),
        weight_schemes=frozenset({"per-output-channel"}),
        activation_dtypes=frozenset({"fp8_e4m3"}),
        required_features=frozenset({"cuda", "fp8_tensor_core"}),
    ),
    ExecutionAdapter(
        adapter_id="metal-mlx-w8-scoped-lmhead",
        platform="metal",
        implementation=(
            "enginetailor.models.mlx.runner:_install_scoped_w8_projections"
            "+_install_w8_lmhead_table"
        ),
        artifact_formats=frozenset({"derived-ptq"}),
        weight_dtypes=frozenset({"int8"}),
        weight_schemes=frozenset({"affine"}),
        activation_dtypes=frozenset({"bf16"}),
        required_features=frozenset({"metal", "mlx_quantized_matmul"}),
    ),
)


def select_execution_adapter(
    artifact: QuantArtifact,
    envelope: HardwareEnvelope,
    *,
    adapters: Iterable[ExecutionAdapter] = BUILTIN_EXECUTION_ADAPTERS,
) -> ExecutionAdapter:
    """Select a compatible registered implementation or fail closed."""

    considered: list[str] = []
    for adapter in adapters:
        reasons = adapter.incompatibilities(artifact, envelope)
        if not reasons:
            return adapter
        considered.append(f"{adapter.adapter_id}: {'; '.join(reasons)}")
    detail = " | ".join(considered) if considered else "registry is empty"
    raise ExecutionCompatibilityError(
        f"no execution adapter accepts artifact {artifact.artifact_id!r}: {detail}"
    )
