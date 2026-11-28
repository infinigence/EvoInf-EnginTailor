"""Llama-specific model-plan schema and deterministic binding policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    PlanError,
    _boolean,
    _decode_graph_enabled,
    _field,
    _reject_unknown_fields,
    _string,
)


@dataclass(frozen=True)
class LlamaModelPlan:
    kind: str = field(default="llama", init=False)
    norm_backend: str = "torch_fused"
    decode_graph: bool = True
    prefill_lm_head_slice: bool = True
    prefill_rope_fused: bool = True
    batch_rope_fused: bool = True
    decode_gemm_fp8: bool = True
    decode_fp8_backend: str = "deepgemm"
    decode_nongemm_fusion: bool = True
    nongemm_combined_kv: bool = True
    nongemm_swiglu: bool = False
    nongemm_add_norm: bool = True
    options: RuntimeOptions = field(default_factory=RuntimeOptions)

    def __post_init__(self) -> None:
        if not isinstance(self.norm_backend, str):
            raise PlanError("Llama norm backend must be a string")
        if not isinstance(self.decode_fp8_backend, str):
            raise PlanError("Llama decode fp8 backend must be a string")
        if self.norm_backend not in {"reference", "torch_fused", "flashinfer"}:
            raise PlanError(f"invalid Llama norm backend {self.norm_backend!r}")
        if self.decode_fp8_backend not in {"deepgemm", "rowwise"}:
            raise PlanError(
                f"invalid Llama decode fp8 backend {self.decode_fp8_backend!r}"
            )
        for name in (
            "decode_graph",
            "prefill_lm_head_slice",
            "prefill_rope_fused",
            "batch_rope_fused",
            "decode_gemm_fp8",
            "decode_nongemm_fusion",
            "nongemm_combined_kv",
            "nongemm_swiglu",
            "nongemm_add_norm",
        ):
            if not isinstance(getattr(self, name), bool):
                raise PlanError(f"Llama {name} must be a boolean")
        if not isinstance(self.options, RuntimeOptions):
            raise PlanError("Llama options must be RuntimeOptions")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "norm_backend": self.norm_backend,
            "decode_graph": self.decode_graph,
            "prefill_lm_head_slice": self.prefill_lm_head_slice,
            "prefill_rope_fused": self.prefill_rope_fused,
            "batch_rope_fused": self.batch_rope_fused,
            "decode_gemm_fp8": self.decode_gemm_fp8,
            "decode_fp8_backend": self.decode_fp8_backend,
            "decode_nongemm_fusion": self.decode_nongemm_fusion,
            "nongemm_combined_kv": self.nongemm_combined_kv,
            "nongemm_swiglu": self.nongemm_swiglu,
            "nongemm_add_norm": self.nongemm_add_norm,
            "runtime_options": self.options.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LlamaModelPlan:
        if not isinstance(value, Mapping):
            raise PlanError("Llama model plan must be an object")
        _reject_unknown_fields(
            value,
            {
                "kind",
                "norm_backend",
                "decode_graph",
                "prefill_lm_head_slice",
                "prefill_rope_fused",
                "batch_rope_fused",
                "decode_gemm_fp8",
                "decode_fp8_backend",
                "decode_nongemm_fusion",
                "nongemm_combined_kv",
                "nongemm_swiglu",
                "nongemm_add_norm",
                "runtime_options",
            },
            owner="model",
        )
        if value.get("kind") != "llama":
            raise PlanError("Llama model plan has the wrong kind")
        return cls(
            norm_backend=_string(
                _field(value, "norm_backend", owner="model"),
                "model.norm_backend",
            ),
            decode_graph=_boolean(
                _field(value, "decode_graph", owner="model"),
                "model.decode_graph",
            ),
            prefill_lm_head_slice=_boolean(
                _field(value, "prefill_lm_head_slice", owner="model"),
                "model.prefill_lm_head_slice",
            ),
            prefill_rope_fused=_boolean(
                _field(value, "prefill_rope_fused", owner="model"),
                "model.prefill_rope_fused",
            ),
            batch_rope_fused=_boolean(
                _field(value, "batch_rope_fused", owner="model"),
                "model.batch_rope_fused",
            ),
            decode_gemm_fp8=_boolean(
                _field(value, "decode_gemm_fp8", owner="model"),
                "model.decode_gemm_fp8",
            ),
            decode_fp8_backend=_string(
                _field(value, "decode_fp8_backend", owner="model"),
                "model.decode_fp8_backend",
            ),
            decode_nongemm_fusion=_boolean(
                _field(value, "decode_nongemm_fusion", owner="model"),
                "model.decode_nongemm_fusion",
            ),
            nongemm_combined_kv=_boolean(
                _field(value, "nongemm_combined_kv", owner="model"),
                "model.nongemm_combined_kv",
            ),
            nongemm_swiglu=_boolean(
                _field(value, "nongemm_swiglu", owner="model"),
                "model.nongemm_swiglu",
            ),
            nongemm_add_norm=_boolean(
                _field(value, "nongemm_add_norm", owner="model"),
                "model.nongemm_add_norm",
            ),
            options=RuntimeOptions.from_dict(
                _field(
                    value,
                    "runtime_options",
                    owner="model",
                    default={},
                )
            ),
        )


def compile_llama_model_plan(
    *,
    capabilities: CapabilitySnapshot,
    options: RuntimeOptions,
    precision: str = "bf16",
) -> LlamaModelPlan:
    """Bind Llama model implementations from capabilities and validated input."""
    if precision not in {"bf16", "fp8"}:
        raise PlanError(f"unsupported Llama target precision {precision!r}")
    cuda = capabilities.device_kind == "cuda"
    default_norm = "flashinfer" if capabilities.flashinfer and cuda else "torch_fused"
    nongemm = options.enabled("ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION", True)
    norm = options.choice(
        "ENGINETAILOR_LLAMA_NORM",
        default_norm,
        {"reference", "torch_fused", "flashinfer"},
    )
    if norm == "flashinfer" and not capabilities.flashinfer:
        raise PlanError("Llama plan selects FlashInfer without that capability")
    default_fp8_backend = "deepgemm" if capabilities.deepgemm else "rowwise"
    fp8_backend = options.choice(
        "ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND",
        default_fp8_backend,
        {"deepgemm", "rowwise"},
        aliases={
            "dg": "deepgemm",
            "blockscale": "deepgemm",
            "block-scale": "deepgemm",
            "auto": default_fp8_backend,
            "": default_fp8_backend,
            "scaled_mm": "rowwise",
            "smm": "rowwise",
            "torch": "rowwise",
        },
    )
    if fp8_backend == "deepgemm" and not capabilities.deepgemm:
        raise PlanError("Llama plan selects DeepGEMM without that capability")
    decode_gemm_fp8 = options.enabled(
        "ENGINETAILOR_LLAMA_DECODE_GEMM_FP8",
        precision == "fp8",
    )
    if decode_gemm_fp8 != (precision == "fp8"):
        raise PlanError(
            f"TargetSpec precision={precision} conflicts with "
            f"ENGINETAILOR_LLAMA_DECODE_GEMM_FP8={options.get('ENGINETAILOR_LLAMA_DECODE_GEMM_FP8')}"
        )
    prefill_lm_head_slice = options.enabled("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE", True)
    prefill_rope_fused = options.enabled("ENGINETAILOR_LLAMA_PP_ROPE_FUSED", True)
    batch_rope_fused = options.enabled("ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED", True)
    nongemm_combined_kv = nongemm and options.enabled("ENGINETAILOR_NGF_KV", True)
    nongemm_swiglu = nongemm and options.enabled("ENGINETAILOR_NGF_SWIGLU", False)
    nongemm_add_norm = nongemm and options.enabled("ENGINETAILOR_NGF_ADDNORM", True)

    # Several retained Llama backends still read their historical selectors.
    # Materialize every typed Llama decision into the compatibility snapshot so
    # a plan does not depend on a backend's ambient/default interpretation. The
    # projection is temporary; these keys disappear as each backend accepts the
    # typed model plan directly.
    resolved_options = options.to_dict()
    resolved_options.update(
        {
            "ENGINETAILOR_LLAMA_NORM": norm,
            "ENGINETAILOR_LLAMA_DECODE": "graph" if _decode_graph_enabled(options) else "eager",
            "ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE": "1" if prefill_lm_head_slice else "0",
            "ENGINETAILOR_LLAMA_PP_ROPE_FUSED": "1" if prefill_rope_fused else "0",
            "ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED": "1" if batch_rope_fused else "0",
            "ENGINETAILOR_LLAMA_DECODE_GEMM_FP8": "1" if decode_gemm_fp8 else "0",
            "ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND": fp8_backend,
            "ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION": "1" if nongemm else "0",
            "ENGINETAILOR_NGF_KV": "1" if nongemm_combined_kv else "0",
            "ENGINETAILOR_NGF_SWIGLU": "1" if nongemm_swiglu else "0",
            "ENGINETAILOR_NGF_ADDNORM": "1" if nongemm_add_norm else "0",
        }
    )
    return LlamaModelPlan(
        norm_backend=norm,
        decode_graph=_decode_graph_enabled(options),
        prefill_lm_head_slice=prefill_lm_head_slice,
        prefill_rope_fused=prefill_rope_fused,
        batch_rope_fused=batch_rope_fused,
        decode_gemm_fp8=decode_gemm_fp8,
        decode_fp8_backend=fp8_backend,
        decode_nongemm_fusion=nongemm,
        nongemm_combined_kv=nongemm_combined_kv,
        nongemm_swiglu=nongemm_swiglu,
        nongemm_add_norm=nongemm_add_norm,
        options=RuntimeOptions.from_dict(resolved_options),
    )
