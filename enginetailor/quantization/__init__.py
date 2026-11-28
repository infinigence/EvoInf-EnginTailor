"""Training-free quantization contracts shared by CUDA and Metal paths."""

from enginetailor.quantization.admission import (
    QuantizationAdmission,
    admit_quantization,
)
from enginetailor.quantization.contract import (
    ComputeSpec,
    QuantArtifact,
    QuantMethod,
    QuantizationSpec,
    QuantizationContractError,
    ScopeSpec,
    SUPPORTED_ARTIFACT_FORMATS,
    TensorQuantSpec,
    load_quant_artifact,
)
from enginetailor.quantization.hardware import (
    HardwareEnvelope,
    ResourceAdmission,
    admit_peak_memory,
    detect_cuda_envelope,
    detect_metal_envelope,
)
from enginetailor.quantization.execution import (
    BUILTIN_EXECUTION_ADAPTERS,
    ExecutionAdapter,
    ExecutionCompatibilityError,
    select_execution_adapter,
)
from enginetailor.quantization.quality import (
    QualityContract,
    QualityFailure,
    QualityLimit,
    QualityVerdict,
    evaluate_quality,
    load_quality_contract,
)
from enginetailor.quantization.weights import (
    HuggingFaceSnapshotDownloader,
    SnapshotDownloader,
    SnapshotFile,
    SnapshotReceipt,
    ensure_artifact_snapshot,
)

__all__ = [
    "ComputeSpec",
    "BUILTIN_EXECUTION_ADAPTERS",
    "ExecutionAdapter",
    "ExecutionCompatibilityError",
    "HardwareEnvelope",
    "HuggingFaceSnapshotDownloader",
    "QuantArtifact",
    "QuantizationAdmission",
    "QuantMethod",
    "QuantizationContractError",
    "QuantizationSpec",
    "QualityContract",
    "QualityFailure",
    "QualityLimit",
    "QualityVerdict",
    "ResourceAdmission",
    "ScopeSpec",
    "SnapshotDownloader",
    "SnapshotFile",
    "SnapshotReceipt",
    "SUPPORTED_ARTIFACT_FORMATS",
    "TensorQuantSpec",
    "admit_peak_memory",
    "admit_quantization",
    "detect_cuda_envelope",
    "detect_metal_envelope",
    "evaluate_quality",
    "ensure_artifact_snapshot",
    "load_quant_artifact",
    "load_quality_contract",
    "select_execution_adapter",
]
