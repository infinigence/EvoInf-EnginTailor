"""Immutable description of one training-free quantized model artifact.

The artifact format and the execution backend are deliberately independent:
the same AWQ/GPTQ/GGUF/MLX/FP8 artifact may have multiple compatible runtime
implementations, and a runtime implementation may consume multiple formats.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

SUPPORTED_ARTIFACT_FORMATS = frozenset(
    {
        "awq",
        "gptq",
        "gguf",
        "mlx-packed",
        "fp8-safetensors",
        "derived-ptq",
    }
)


class QuantizationContractError(ValueError):
    """A quantization artifact is incomplete or violates the project contract."""


@dataclass(frozen=True)
class TensorQuantSpec:
    dtype: str
    bits: int | None = None
    scheme: str | None = None
    group_size: int | None = None


@dataclass(frozen=True)
class ComputeSpec:
    input_dtype: str
    accumulator_dtype: str
    output_dtype: str


@dataclass(frozen=True)
class ScopeSpec:
    include_roles: tuple[str, ...]
    exclude_roles: tuple[str, ...]
    dispatch: Mapping[str, Any]


@dataclass(frozen=True)
class QuantMethod:
    name: str
    training_free: bool
    uses_gradients: bool
    optimizer_steps: int
    calibration: Mapping[str, Any]
    search: Mapping[str, Any]


@dataclass(frozen=True)
class QuantizationSpec:
    weights: TensorQuantSpec
    activations: TensorQuantSpec
    kv_cache: TensorQuantSpec
    compute: ComputeSpec
    scope: ScopeSpec


@dataclass(frozen=True)
class QuantArtifact:
    schema_version: int
    artifact_id: str
    format: str
    source: Mapping[str, Any]
    method: QuantMethod
    quantization: QuantizationSpec


def _tensor_spec(value: Mapping[str, Any]) -> TensorQuantSpec:
    return TensorQuantSpec(
        dtype=str(value["dtype"]),
        bits=int(value["bits"]) if value.get("bits") is not None else None,
        scheme=str(value["scheme"]) if value.get("scheme") is not None else None,
        group_size=(
            int(value["group_size"])
            if value.get("group_size") is not None
            else None
        ),
    )


def _is_immutable_revision(value: str) -> bool:
    return (
        len(value) == 40
        and all(character in "0123456789abcdef" for character in value)
    ) or (
        value.startswith("sha256:")
        and len(value) == len("sha256:") + 64
        and all(
            character in "0123456789abcdef"
            for character in value[len("sha256:") :]
        )
    )


def _from_mapping(data: Mapping[str, Any]) -> QuantArtifact:
    try:
        quantization = data["quantization"]
        compute = quantization["compute"]
        scope = quantization["scope"]
        method = data["method"]
        source = data["source"]
        source_model = str(source.get("model", "")).strip()
        source_revision = str(source.get("revision", "")).strip()
        if not source_model or not _is_immutable_revision(source_revision):
            raise QuantizationContractError(
                "artifact source requires a model and immutable 40-hex commit "
                "or sha256:<digest> revision"
            )
        if source.get("base_model") or source.get("base_revision"):
            base_model = str(source.get("base_model", "")).strip()
            base_revision = str(source.get("base_revision", "")).strip()
            if not base_model or not _is_immutable_revision(base_revision):
                raise QuantizationContractError(
                    "artifact base source requires both base_model and an "
                    "immutable base_revision"
                )
        artifact_format = str(data["format"]).lower()
        if artifact_format not in SUPPORTED_ARTIFACT_FORMATS:
            raise QuantizationContractError(
                f"unsupported artifact format {artifact_format!r}; expected one of "
                f"{sorted(SUPPORTED_ARTIFACT_FORMATS)}"
            )
        if (
            method.get("training_free") is not True
            or method.get("uses_gradients") is not False
            or method.get("optimizer_steps") != 0
            or (
                isinstance(method.get("search"), Mapping)
                and method["search"].get("uses_backward") is True
            )
        ):
            raise QuantizationContractError(
                "only training-free quantization is allowed: training_free=true, "
                "uses_gradients=false, optimizer_steps=0"
            )
        return QuantArtifact(
            schema_version=int(data["schema_version"]),
            artifact_id=str(data["artifact_id"]),
            format=artifact_format,
            source=dict(source),
            method=QuantMethod(
                name=str(method["name"]),
                training_free=True,
                uses_gradients=False,
                optimizer_steps=0,
                calibration=(
                    dict(method["calibration"])
                    if isinstance(method.get("calibration"), Mapping)
                    else {}
                ),
                search=(
                    dict(method["search"])
                    if isinstance(method.get("search"), Mapping)
                    else {}
                ),
            ),
            quantization=QuantizationSpec(
                weights=_tensor_spec(quantization["weights"]),
                activations=_tensor_spec(quantization["activations"]),
                kv_cache=_tensor_spec(quantization["kv_cache"]),
                compute=ComputeSpec(
                    input_dtype=str(compute["input_dtype"]),
                    accumulator_dtype=str(compute["accumulator_dtype"]),
                    output_dtype=str(compute["output_dtype"]),
                ),
                scope=ScopeSpec(
                    include_roles=tuple(str(item) for item in scope["include_roles"]),
                    exclude_roles=tuple(str(item) for item in scope["exclude_roles"]),
                    dispatch=(
                        dict(scope["dispatch"])
                        if isinstance(scope.get("dispatch"), Mapping)
                        else {}
                    ),
                ),
            ),
        )
    except QuantizationContractError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise QuantizationContractError(
            f"invalid quantization artifact structure: {exc}"
        ) from exc


def load_quant_artifact(path: str | Path) -> QuantArtifact:
    """Load a JSON quantization artifact into its immutable public contract."""

    artifact_path = Path(path).expanduser()
    try:
        data = json.loads(artifact_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise QuantizationContractError(
            f"cannot read quantization artifact {artifact_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise QuantizationContractError("quantization artifact must be a JSON object")
    return _from_mapping(data)
