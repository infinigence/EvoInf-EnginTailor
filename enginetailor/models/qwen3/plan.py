"""Qwen3-specific model-plan schema and deterministic binding policy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from enginetailor.engine_plan import (
    DEEPGEMM_FP8_FEATURE,
    DEEPGEMM_SOURCE_SWIGLU_FEATURE,
    CapabilitySnapshot,
    RuntimeOptions,
    PlanError,
    _field,
    _integer,
    _number_value,
    _reject_unknown_fields,
    _string,
    deepgemm_feature_available,
)

_QWEN_BOOLEAN_OPTIONS = frozenset(
    {
        "ENGINETAILOR_B1_FUSED_NORM_QUANT",
        "ENGINETAILOR_B1_QK_FUSE",
        "ENGINETAILOR_BATCHED_PREFILL",
        "ENGINETAILOR_BATCHED_PREFILL_GRAPH",
        "ENGINETAILOR_BATCHED_SWIGLU",
        "ENGINETAILOR_BP_FUSED_NORM_QUANT",
        "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT",
        "ENGINETAILOR_BP_KV_OVERLAP",
        "ENGINETAILOR_BP_MERGED_QKV",
        "ENGINETAILOR_BP_SGL_ADD_NORM",
        "ENGINETAILOR_BP_SGL_FP8",
        "ENGINETAILOR_BP_SGL_QK_FUSE",
        "ENGINETAILOR_BP_SGL_QK_ROPE_STORE",
        "ENGINETAILOR_BP_SGL_REF_RESIDUAL",
        "ENGINETAILOR_BP_SPLIT_QKV",
        "ENGINETAILOR_BP_SRC_SWIGLU",
        "ENGINETAILOR_DECODE_BUCKETS",
        "ENGINETAILOR_DECODE_EXACT",
        "ENGINETAILOR_FP8_GEMM_STRICT",
        "ENGINETAILOR_IDENTICAL_BATCH_FASTPATH",
        "ENGINETAILOR_KV_COMBINED",
        "ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE",
        "ENGINETAILOR_OVERLAP_DEBUG",
        "ENGINETAILOR_PP_SRC_SWIGLU",
        "ENGINETAILOR_PREFILL_EAGER",
        "ENGINETAILOR_PREFILL_FP8_KV",
        "ENGINETAILOR_PREFILL_FP8_LM_HEAD",
        "ENGINETAILOR_PREFILL_ORACLE",
        "ENGINETAILOR_SERVE_BATCHED_PREFILL",
        "ENGINETAILOR_SERVE_CBATCH",
        "ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP",
        "ENGINETAILOR_SERVE_PAD_BUCKET",
        "ENGINETAILOR_SERVE_SSE_ASYNC_DELIVERY",
        "ENGINETAILOR_UNIFORM_INDEX",
        "ENGINETAILOR_KVSTORE_NATIVE",
        "ENGINETAILOR_QKNORM_NATIVE",
        "ENGINETAILOR_RMSNORM_NATIVE_A",
        "ENGINETAILOR_RMSNORM_NATIVE_B",
        "ENGINETAILOR_ROPE_STORE_NATIVE",
        "ENGINETAILOR_SGL_JIT_AOT",
    }
)

_QWEN_SGL_JIT_OPTIONS = frozenset(
    {
        "ENGINETAILOR_BP_SGL_ADD_NORM",
        "ENGINETAILOR_BP_SGL_FP8",
        "ENGINETAILOR_BP_SGL_QK_FUSE",
        "ENGINETAILOR_BP_SGL_QK_ROPE_STORE",
        "ENGINETAILOR_BP_SGL_REF_RESIDUAL",
    }
)

_LLAMA_ONLY_OPTIONS = frozenset(
    {
        "ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED",
        "ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND",
        "ENGINETAILOR_LLAMA_DECODE_GEMM_FP8",
        "ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION",
        "ENGINETAILOR_LLAMA_NORM",
        "ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE",
        "ENGINETAILOR_LLAMA_PP_ROPE_FUSED",
        "ENGINETAILOR_LLAMA_PP_SRC_SWIGLU",
        "ENGINETAILOR_NGF_ADDNORM",
        "ENGINETAILOR_NGF_KV",
        "ENGINETAILOR_NGF_SWIGLU",
        "ENGINETAILOR_SERVE_LLAMA_G1_PREFILL",
    }
)

_B1_ROLES = frozenset({"qkv", "q", "o", "gate_up", "down", "all", "attn", "mlp"})
_B1_DISABLED = frozenset({"0", "off", "none", "no", "false", "rowwise"})

# These selectors are still consumed by the plan-aware Qwen model or by one of
# its backend compatibility seams.  Freeze their effective defaults in the plan
# instead of letting a later model.py/backend edit silently change an existing
# canonical plan's behaviour.
_QWEN_RESIDUAL_BOOLEAN_DEFAULTS = {
    "ENGINETAILOR_BP_KV_OVERLAP": False,
    "ENGINETAILOR_BP_MERGED_QKV": True,
    "ENGINETAILOR_BP_SGL_REF_RESIDUAL": False,
    "ENGINETAILOR_BP_SPLIT_QKV": True,
    "ENGINETAILOR_PREFILL_FP8_KV": True,
    "ENGINETAILOR_PREFILL_FP8_LM_HEAD": True,
    "ENGINETAILOR_PP_SRC_SWIGLU": True,
    "ENGINETAILOR_B1_FUSED_NORM_QUANT": False,
    "ENGINETAILOR_KVSTORE_NATIVE": False,
    "ENGINETAILOR_QKNORM_NATIVE": False,
    "ENGINETAILOR_RMSNORM_NATIVE_A": False,
    "ENGINETAILOR_RMSNORM_NATIVE_B": False,
    "ENGINETAILOR_ROPE_STORE_NATIVE": False,
    "ENGINETAILOR_SGL_JIT_AOT": False,
}
_QWEN_SGL_JIT_DEFAULT_ON_OPTIONS = frozenset(
    {
        "ENGINETAILOR_BP_MERGED_QKV",
        "ENGINETAILOR_BP_SGL_ADD_NORM",
        "ENGINETAILOR_BP_SGL_FP8",
        "ENGINETAILOR_BP_SGL_QK_FUSE",
        "ENGINETAILOR_BP_SGL_QK_ROPE_STORE",
    }
)
_QWEN_UNMODELED_FALLBACK_OPTIONS = frozenset(
    {
        "ENGINETAILOR_KVSTORE_NATIVE",
        "ENGINETAILOR_QKNORM_NATIVE",
        "ENGINETAILOR_RMSNORM_NATIVE_A",
        "ENGINETAILOR_RMSNORM_NATIVE_B",
        "ENGINETAILOR_ROPE_STORE_NATIVE",
        "ENGINETAILOR_SGL_JIT_AOT",
    }
)
_QWEN_EXTERNAL_PATH_OPTIONS = frozenset(
    {
        "ENGINETAILOR_KVSTORE_NATIVE_SO",
        "ENGINETAILOR_QKNORM_NATIVE_SO",
        "ENGINETAILOR_RMSNORM_NATIVE_A_SO",
        "ENGINETAILOR_ROPE_STORE_NATIVE_SO",
        "ENGINETAILOR_SGL_JIT_AOT_SO",
        "ENGINETAILOR_SGL_JIT_ROOT",
        "ENGINETAILOR_SWIGLU_NATIVE_SO",
    }
)


def _materialize_residual_options(
    options: RuntimeOptions,
    *,
    capabilities: CapabilitySnapshot,
    prefill_gemm: str,
    norm_backend: str,
    prefill_fp8_gemm_backend: str,
    fp8_act_quant_backend: str,
    source_swiglu_enabled: bool,
    source_swiglu_impl: int,
) -> RuntimeOptions:
    """Freeze compatibility-seam defaults after capability/precision binding."""
    values = options.to_dict()
    cuda = capabilities.device_kind == "cuda"
    sglang_jit = cuda and capabilities.sglang_jit
    has_bf16_shape = prefill_gemm in {"bf16", "auto"}
    has_fp8_shape = prefill_gemm in {"fp8", "auto"}
    sgl_mode = options.get("ENGINETAILOR_BP_SGL_MODE", "auto")
    b1_dg_roles = _validate_b1_roles(options)
    boolean_defaults = dict(_QWEN_RESIDUAL_BOOLEAN_DEFAULTS)
    boolean_defaults["ENGINETAILOR_BATCHED_SWIGLU"] = cuda and capabilities.flashinfer
    for name in _QWEN_SGL_JIT_DEFAULT_ON_OPTIONS:
        boolean_defaults[name] = sglang_jit

    # Resolve prerequisites before their dependants.  An implicit dependant
    # follows an explicitly disabled prerequisite, while an explicit ON must
    # fail during compilation instead of becoming plan-ON/runtime-OFF.
    rope_store = options.enabled("ENGINETAILOR_BP_SGL_QK_ROPE_STORE", sglang_jit)
    split_qkv = options.enabled("ENGINETAILOR_BP_SPLIT_QKV", True)
    prefill_fp8_kv = options.enabled("ENGINETAILOR_PREFILL_FP8_KV", True)

    boolean_defaults["ENGINETAILOR_B1_QK_FUSE"] = (
        sglang_jit and prefill_gemm == "bf16"
    )
    sgl_add_norm_available = (
        sglang_jit
        and has_bf16_shape
        and norm_backend == "flashinfer"
    )
    if (
        options.explicit("ENGINETAILOR_BP_SGL_ADD_NORM")
        and options.enabled("ENGINETAILOR_BP_SGL_ADD_NORM", False)
        and not sgl_add_norm_available
    ):
        raise PlanError(
            "ENGINETAILOR_BP_SGL_ADD_NORM=1 requires a bf16 prefill shape, "
            "norm_backend=flashinfer, and the sglang-jit capability"
        )
    boolean_defaults["ENGINETAILOR_BP_SGL_ADD_NORM"] = sgl_add_norm_available

    merged_qkv_available = (
        sglang_jit and has_bf16_shape and rope_store
    )
    if (
        options.explicit("ENGINETAILOR_BP_MERGED_QKV")
        and options.enabled("ENGINETAILOR_BP_MERGED_QKV", False)
        and not merged_qkv_available
    ):
        raise PlanError(
            "ENGINETAILOR_BP_MERGED_QKV=1 requires "
            "ENGINETAILOR_BP_SGL_QK_ROPE_STORE=1, a bf16 prefill shape, and the "
            "sglang-jit capability"
        )
    boolean_defaults["ENGINETAILOR_BP_MERGED_QKV"] = merged_qkv_available

    qk_fuse_available = (
        merged_qkv_available and sgl_mode in {"auto", "full"}
    )
    if (
        options.explicit("ENGINETAILOR_BP_SGL_QK_FUSE")
        and options.enabled("ENGINETAILOR_BP_SGL_QK_FUSE", False)
        and not qk_fuse_available
    ):
        raise PlanError(
            "ENGINETAILOR_BP_SGL_QK_FUSE=1 requires "
            "ENGINETAILOR_BP_SGL_QK_ROPE_STORE=1, an effective full-mode bf16 "
            "prefill shape, and the sglang-jit capability"
        )
    boolean_defaults["ENGINETAILOR_BP_SGL_QK_FUSE"] = qk_fuse_available

    fused_norm_quant_available = (
        has_fp8_shape
        and prefill_fp8_gemm_backend == "deepgemm"
        and sglang_jit
    )
    for name in ("ENGINETAILOR_BP_FUSED_NORM_QUANT", "ENGINETAILOR_B1_FUSED_NORM_QUANT"):
        if (
            options.explicit(name)
            and options.enabled(name, False)
            and not fused_norm_quant_available
        ):
            raise PlanError(
                f"{name}=1 requires an fp8 prefill shape with "
                "prefill_fp8_gemm_backend=deepgemm and the sglang-jit "
                "capability"
            )
    fused_norm_quant_dependencies = split_qkv and prefill_fp8_kv
    if (
        options.explicit("ENGINETAILOR_BP_FUSED_NORM_QUANT")
        and options.enabled("ENGINETAILOR_BP_FUSED_NORM_QUANT", False)
        and not fused_norm_quant_dependencies
    ):
        raise PlanError(
            "ENGINETAILOR_BP_FUSED_NORM_QUANT=1 requires "
            "ENGINETAILOR_PREFILL_FP8_KV=1 and ENGINETAILOR_BP_SPLIT_QKV=1"
        )
    boolean_defaults["ENGINETAILOR_BP_FUSED_NORM_QUANT"] = (
        fused_norm_quant_available and fused_norm_quant_dependencies
    )
    if (
        options.explicit("ENGINETAILOR_B1_FUSED_NORM_QUANT")
        and options.enabled("ENGINETAILOR_B1_FUSED_NORM_QUANT", False)
    ):
        consumers = b1_dg_roles & {"qkv", "gate_up"}
        if not consumers:
            raise PlanError(
                "ENGINETAILOR_B1_FUSED_NORM_QUANT=1 requires a qkv or gate_up "
                "ENGINETAILOR_B1_FP8_DG_ROLES consumer"
            )
        if "qkv" in consumers and not prefill_fp8_kv:
            raise PlanError(
                "ENGINETAILOR_B1_FUSED_NORM_QUANT=1 with the qkv DeepGEMM role "
                "requires ENGINETAILOR_PREFILL_FP8_KV=1"
            )
    fused_swiglu_quant_available = (
        has_fp8_shape
        and prefill_fp8_gemm_backend == "rowwise"
        and fp8_act_quant_backend == "triton"
    )
    if (
        options.explicit("ENGINETAILOR_BP_FUSED_SWIGLU_QUANT")
        and options.enabled("ENGINETAILOR_BP_FUSED_SWIGLU_QUANT", False)
        and not fused_swiglu_quant_available
    ):
        raise PlanError(
            "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT=1 requires an fp8 prefill shape with "
            "prefill_fp8_gemm_backend=rowwise and ENGINETAILOR_FP8_ACT_QUANT=triton"
        )
    boolean_defaults["ENGINETAILOR_BP_FUSED_SWIGLU_QUANT"] = (
        fused_swiglu_quant_available
    )

    for name, default in boolean_defaults.items():
        values[name] = "1" if options.enabled(name, default) else "0"

    # This is a shape-dependent policy, not a fixed FP8 value: an fp8/auto
    # target uses `full` below the fp8 token threshold and `rope_store` once the
    # fp8 path activates. Freeze that policy as `auto` in the plan rather than
    # materializing the long-shape arm for every request shape.
    values.setdefault("ENGINETAILOR_BP_SGL_MODE", "auto")
    values.setdefault("ENGINETAILOR_B1_FP8_DG_ROLES", "down")
    values.setdefault("ENGINETAILOR_B1_FP8_DG_LAYERS", "")

    # dg_swiglu has two remaining environment-facing compatibility checks.
    # Project the already-resolved typed choices back to those seams.
    values["ENGINETAILOR_BP_SRC_SWIGLU"] = "1" if source_swiglu_enabled else "0"
    values["ENGINETAILOR_BP_SRC_SWIGLU_IMPL"] = str(source_swiglu_impl)
    return RuntimeOptions.from_dict(values)


def _validate_layer_band(value: str, name: str) -> None:
    if not value:
        return
    if value.count(":") != 1:
        raise PlanError(f"{name} must be a closed lo:hi layer range")
    lower, upper = value.split(":", 1)
    if not lower or not upper:
        raise PlanError(f"{name} must use explicit closed lo:hi bounds")
    try:
        lo = int(lower)
        hi = int(upper)
    except ValueError as exc:
        raise PlanError(f"{name} must contain integer lo:hi bounds") from exc
    if lo < 0 or hi <= lo:
        raise PlanError(f"{name} must satisfy 0 <= lo < hi")


def _validate_b1_roles(options: RuntimeOptions) -> frozenset[str]:
    if options.explicit("ENGINETAILOR_B1_FP8_DG_LAYERS"):
        _validate_layer_band(
            options.get("ENGINETAILOR_B1_FP8_DG_LAYERS").strip(),
            "ENGINETAILOR_B1_FP8_DG_LAYERS",
        )
    raw = options.get("ENGINETAILOR_B1_FP8_DG_ROLES", "down").strip().lower()
    if raw in _B1_DISABLED:
        return frozenset()
    if not raw:
        raise PlanError("ENGINETAILOR_B1_FP8_DG_ROLES must not be empty")
    roles: set[str] = set()
    for token in raw.replace(";", ",").split(","):
        token = token.strip()
        if not token or token in _B1_DISABLED:
            raise PlanError(
                "ENGINETAILOR_B1_FP8_DG_ROLES disable aliases cannot be mixed with roles"
            )
        if token.count("@") > 1:
            raise PlanError(f"ENGINETAILOR_B1_FP8_DG_ROLES has invalid token {token!r}")
        role, separator, band = token.partition("@")
        if role not in _B1_ROLES:
            raise PlanError(f"ENGINETAILOR_B1_FP8_DG_ROLES has unknown role {role!r}")
        if separator:
            _validate_layer_band(band, "ENGINETAILOR_B1_FP8_DG_ROLES")
        if role == "all":
            roles.update({"qkv", "o", "gate_up", "down"})
        elif role == "attn":
            roles.update({"qkv", "o"})
        elif role == "mlp":
            roles.update({"gate_up", "down"})
        else:
            roles.add("qkv" if role == "q" else role)
    return frozenset(roles)


def _validate_qwen3_runtime_options(
    options: RuntimeOptions,
    *,
    capabilities: CapabilitySnapshot,
    precision: str,
) -> None:
    """Validate every Qwen selector, including conditionally inactive arms."""
    for name in sorted(_LLAMA_ONLY_OPTIONS):
        if options.explicit(name):
            raise PlanError(f"{name} is Llama-only and cannot configure Qwen3")

    for name in sorted(_QWEN_BOOLEAN_OPTIONS):
        if options.explicit(name):
            options.enabled(name, False)

    for name in sorted(_QWEN_UNMODELED_FALLBACK_OPTIONS):
        if options.explicit(name) and options.enabled(name, False):
            raise PlanError(
                f"plan-aware Qwen3 cannot enable {name} until "
                "CapabilitySnapshot represents that fallback backend"
            )
    for name in sorted(_QWEN_EXTERNAL_PATH_OPTIONS):
        if options.explicit(name):
            raise PlanError(
                f"plan-aware Qwen3 cannot bind external path {name}; "
                "the artifact is absent from CapabilitySnapshot"
            )

    if (
        options.explicit("ENGINETAILOR_PREFILL_ORACLE")
        and options.enabled("ENGINETAILOR_PREFILL_ORACLE", False)
        and options.explicit("ENGINETAILOR_PREFILL_EAGER")
        and options.enabled("ENGINETAILOR_PREFILL_EAGER", False)
    ):
        raise PlanError(
            "ENGINETAILOR_PREFILL_ORACLE and ENGINETAILOR_PREFILL_EAGER cannot both be enabled"
        )

    if options.explicit("ENGINETAILOR_BP_SGL_MODE"):
        raw_mode = options.get("ENGINETAILOR_BP_SGL_MODE")
        if raw_mode not in {
            "auto",
            "full",
            "qknorm",
            "rope",
            "store",
            "rope_store",
        }:
            raise PlanError(
                "ENGINETAILOR_BP_SGL_MODE must be one of "
                "auto|full|qknorm|rope|store|rope_store"
            )

    source_impl = options.integer("ENGINETAILOR_BP_SRC_SWIGLU_IMPL", 2)
    if source_impl not in {0, 1, 2}:
        raise PlanError("ENGINETAILOR_BP_SRC_SWIGLU_IMPL must be one of 0|1|2")

    act_quant = options.choice(
        "ENGINETAILOR_FP8_ACT_QUANT",
        "auto",
        {"auto", "sgl", "triton", "torch"},
        aliases={"fallback": "torch", "0": "torch", "off": "torch"},
    )
    if precision == "fp8" and act_quant == "sgl" and not capabilities.sgl_kernel:
        raise PlanError("ENGINETAILOR_FP8_ACT_QUANT=sgl requires the sgl-kernel capability")
    if precision == "fp8" and act_quant == "triton" and not capabilities.triton:
        raise PlanError("ENGINETAILOR_FP8_ACT_QUANT=triton requires the Triton capability")

    fp8_gemm = options.choice(
        "ENGINETAILOR_FP8_GEMM",
        "auto",
        {"auto", "deepgemm", "rowwise"},
        aliases={
            "": "auto",
            "dg": "deepgemm",
            "1": "deepgemm",
            "on": "deepgemm",
            "true": "deepgemm",
            "yes": "deepgemm",
            "0": "rowwise",
            "off": "rowwise",
            "false": "rowwise",
            "no": "rowwise",
            "scaled_mm": "rowwise",
            "smm": "rowwise",
            "torch": "rowwise",
        },
    )
    if (
        precision == "fp8"
        and fp8_gemm == "deepgemm"
        and not deepgemm_feature_available(capabilities, DEEPGEMM_FP8_FEATURE)
    ):
        raise PlanError(
            "ENGINETAILOR_FP8_GEMM=deepgemm requires the DeepGEMM capability for FP8"
        )

    options.number("ENGINETAILOR_FP8_DG_MIN_FREE_GB", 12.0, minimum=0.0)
    _validate_b1_roles(options)

    for name in sorted(_QWEN_SGL_JIT_OPTIONS):
        if (
            options.explicit(name)
            and options.enabled(name, False)
            and not capabilities.sglang_jit
        ):
            raise PlanError(f"{name}=1 requires the sglang-jit capability")
    if (
        options.explicit("ENGINETAILOR_BATCHED_SWIGLU")
        and options.enabled("ENGINETAILOR_BATCHED_SWIGLU", False)
        and not capabilities.flashinfer
    ):
        raise PlanError(
            "Qwen3 model slice: ENGINETAILOR_BATCHED_SWIGLU=1 requires "
            "the FlashInfer capability"
        )
    if (
        precision == "fp8"
        and options.explicit("ENGINETAILOR_B1_QK_FUSE")
        and options.enabled("ENGINETAILOR_B1_QK_FUSE", False)
    ):
        raise PlanError("ENGINETAILOR_B1_QK_FUSE cannot be enabled for Qwen3 fp8")


@dataclass(frozen=True)
class Qwen3ModelPlan:
    kind: str = field(default="qwen3", init=False)
    attention_backend: str = "sdpa"
    norm_backend: str = "reference"
    rope_backend: str = "reference"
    qk_backend: str = "separate"
    gemm_backend: str = "torch"
    mlp_backend: str = "torch"
    prefill_mlp_backend: str = "torch"
    prefill_gemm: str = "bf16"
    prefill_fp8_min_tokens: int = 1024
    prefill_fp8_gemm_backend: str = "disabled"
    fp8_act_quant_backend: str = "disabled"
    deepgemm_min_free_gb: float = 12.0
    source_swiglu_enabled: bool = False
    source_swiglu_impl: int = 2
    source_swiglu_min_tokens: int = 2048
    source_swiglu_shape_fallback: bool = True
    options: RuntimeOptions = field(default_factory=RuntimeOptions)

    def __post_init__(self) -> None:
        choices = {
            "attention_backend": {"sdpa", "flashinfer"},
            "norm_backend": {"reference", "torch_fused", "flashinfer"},
            "rope_backend": {"reference", "flashinfer"},
            "qk_backend": {"separate", "sgl-fused"},
            "gemm_backend": {"torch", "torch-out", "tinygemm-narrow"},
            "mlp_backend": {
                "torch",
                "sgl-swiglu",
                "flashinfer-swiglu",
                "native-swiglu",
            },
            "prefill_mlp_backend": {
                "torch",
                "sgl-swiglu",
                "flashinfer-swiglu",
                "native-swiglu",
            },
            "prefill_gemm": {"bf16", "fp8", "auto"},
            "prefill_fp8_gemm_backend": {
                "disabled",
                "deepgemm",
                "rowwise",
            },
            "fp8_act_quant_backend": {
                "disabled",
                "sgl",
                "triton",
                "torch",
            },
        }
        for field_name, allowed in choices.items():
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise PlanError(f"Qwen3 {field_name} must be a string")
            if value not in allowed:
                raise PlanError(
                    f"invalid Qwen3 {field_name} {value!r}; "
                    f"expected one of {', '.join(sorted(allowed))}"
                )
        if self.qk_backend == "sgl-fused" and self.rope_backend != "flashinfer":
            raise PlanError(
                "Qwen3 qk_backend=sgl-fused requires rope_backend=flashinfer"
            )
        native_swiglu_fields = [
            field_name
            for field_name in ("mlp_backend", "prefill_mlp_backend")
            if getattr(self, field_name) == "native-swiglu"
        ]
        if native_swiglu_fields:
            raise PlanError(
                "plan-aware Qwen3 cannot select native-swiglu until "
                "CapabilitySnapshot represents that backend; rejected "
                + ", ".join(native_swiglu_fields)
            )
        if isinstance(self.prefill_fp8_min_tokens, bool) or not isinstance(
            self.prefill_fp8_min_tokens, int
        ):
            raise PlanError("prefill_fp8_min_tokens must be an integer")
        if self.prefill_fp8_min_tokens < 0:
            raise PlanError("prefill_fp8_min_tokens must be >= 0")
        if (
            isinstance(self.deepgemm_min_free_gb, bool)
            or not isinstance(self.deepgemm_min_free_gb, (int, float))
            or not math.isfinite(float(self.deepgemm_min_free_gb))
            or self.deepgemm_min_free_gb < 0
        ):
            raise PlanError("deepgemm_min_free_gb must be a finite non-negative number")
        if not isinstance(self.source_swiglu_enabled, bool):
            raise PlanError("source_swiglu_enabled must be a boolean")
        if (
            isinstance(self.source_swiglu_impl, bool)
            or not isinstance(self.source_swiglu_impl, int)
            or self.source_swiglu_impl not in {0, 1, 2}
        ):
            raise PlanError("source_swiglu_impl must be one of 0|1|2")
        if (
            isinstance(self.source_swiglu_min_tokens, bool)
            or not isinstance(self.source_swiglu_min_tokens, int)
            or self.source_swiglu_min_tokens < 1
        ):
            raise PlanError("source_swiglu_min_tokens must be a positive integer")
        if not isinstance(self.source_swiglu_shape_fallback, bool):
            raise PlanError("source_swiglu_shape_fallback must be a boolean")
        if not isinstance(self.options, RuntimeOptions):
            raise PlanError("Qwen3 options must be RuntimeOptions")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "attention_backend": self.attention_backend,
            "norm_backend": self.norm_backend,
            "rope_backend": self.rope_backend,
            "qk_backend": self.qk_backend,
            "gemm_backend": self.gemm_backend,
            "mlp_backend": self.mlp_backend,
            "prefill_mlp_backend": self.prefill_mlp_backend,
            "prefill_gemm": self.prefill_gemm,
            "prefill_fp8_min_tokens": self.prefill_fp8_min_tokens,
            "prefill_fp8_gemm_backend": self.prefill_fp8_gemm_backend,
            "fp8_act_quant_backend": self.fp8_act_quant_backend,
            "deepgemm_min_free_gb": float(self.deepgemm_min_free_gb),
            "source_swiglu_enabled": self.source_swiglu_enabled,
            "source_swiglu_impl": self.source_swiglu_impl,
            "source_swiglu_min_tokens": self.source_swiglu_min_tokens,
            "source_swiglu_shape_fallback": self.source_swiglu_shape_fallback,
            "runtime_options": self.options.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Qwen3ModelPlan:
        if not isinstance(value, Mapping):
            raise PlanError("Qwen3 model plan must be an object")
        _reject_unknown_fields(
            value,
            {
                "kind",
                "attention_backend",
                "norm_backend",
                "rope_backend",
                "qk_backend",
                "gemm_backend",
                "mlp_backend",
                "prefill_mlp_backend",
                "prefill_gemm",
                "prefill_fp8_min_tokens",
                "prefill_fp8_gemm_backend",
                "fp8_act_quant_backend",
                "deepgemm_min_free_gb",
                "source_swiglu_enabled",
                "source_swiglu_impl",
                "source_swiglu_min_tokens",
                "source_swiglu_shape_fallback",
                "runtime_options",
            },
            owner="model",
        )
        if value.get("kind") != "qwen3":
            raise PlanError("Qwen3 model plan has the wrong kind")
        return cls(
            attention_backend=_string(
                _field(value, "attention_backend", owner="model"),
                "model.attention_backend",
            ),
            norm_backend=_string(
                _field(value, "norm_backend", owner="model"),
                "model.norm_backend",
            ),
            rope_backend=_string(
                _field(value, "rope_backend", owner="model"),
                "model.rope_backend",
            ),
            qk_backend=_string(
                _field(value, "qk_backend", owner="model"),
                "model.qk_backend",
            ),
            gemm_backend=_string(
                _field(value, "gemm_backend", owner="model"),
                "model.gemm_backend",
            ),
            mlp_backend=_string(
                _field(value, "mlp_backend", owner="model"),
                "model.mlp_backend",
            ),
            prefill_mlp_backend=_string(
                _field(value, "prefill_mlp_backend", owner="model"),
                "model.prefill_mlp_backend",
            ),
            prefill_gemm=_string(
                _field(value, "prefill_gemm", owner="model"),
                "model.prefill_gemm",
            ),
            prefill_fp8_min_tokens=_integer(
                _field(value, "prefill_fp8_min_tokens", owner="model"),
                "model.prefill_fp8_min_tokens",
            ),
            prefill_fp8_gemm_backend=_string(
                _field(value, "prefill_fp8_gemm_backend", owner="model"),
                "model.prefill_fp8_gemm_backend",
            ),
            fp8_act_quant_backend=_string(
                _field(value, "fp8_act_quant_backend", owner="model"),
                "model.fp8_act_quant_backend",
            ),
            deepgemm_min_free_gb=_number_value(
                _field(value, "deepgemm_min_free_gb", owner="model"),
                "model.deepgemm_min_free_gb",
            ),
            source_swiglu_enabled=_field(
                value,
                "source_swiglu_enabled",
                owner="model",
            ),
            source_swiglu_impl=_integer(
                _field(value, "source_swiglu_impl", owner="model"),
                "model.source_swiglu_impl",
            ),
            source_swiglu_min_tokens=_integer(
                _field(
                    value,
                    "source_swiglu_min_tokens",
                    owner="model",
                    default=2048,
                ),
                "model.source_swiglu_min_tokens",
            ),
            source_swiglu_shape_fallback=_field(
                value,
                "source_swiglu_shape_fallback",
                owner="model",
                default=True,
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


def compile_qwen3_model_plan(
    *,
    capabilities: CapabilitySnapshot,
    options: RuntimeOptions,
    precision: str = "bf16",
) -> Qwen3ModelPlan:
    """Bind Qwen3 model implementations from capabilities and validated input."""
    if precision not in {"bf16", "fp8"}:
        raise PlanError(f"unsupported Qwen3 target precision {precision!r}")
    _validate_qwen3_runtime_options(
        options,
        capabilities=capabilities,
        precision=precision,
    )
    deepgemm_fp8_available = deepgemm_feature_available(
        capabilities,
        DEEPGEMM_FP8_FEATURE,
    )
    deepgemm_source_swiglu_available = deepgemm_feature_available(
        capabilities,
        DEEPGEMM_SOURCE_SWIGLU_FEATURE,
    )
    cuda = capabilities.device_kind == "cuda"
    default_norm = "flashinfer" if capabilities.flashinfer and cuda else "reference"
    default_rope = "flashinfer" if capabilities.flashinfer and cuda else "reference"
    rope = options.choice(
        "ENGINETAILOR_ROPE_BACKEND",
        default_rope,
        {"reference", "flashinfer"},
    )
    default_qk = (
        "sgl-fused"
        if capabilities.sgl_kernel and rope == "flashinfer" and cuda
        else "separate"
    )
    default_mlp = "flashinfer-swiglu" if capabilities.flashinfer and cuda else "torch"
    attention = options.choice("ENGINETAILOR_ATTN_BACKEND", "sdpa", {"sdpa", "flashinfer"})
    norm = options.choice(
        "ENGINETAILOR_NORM_BACKEND",
        default_norm,
        {"reference", "torch_fused", "flashinfer"},
    )
    qk = options.choice("ENGINETAILOR_QK_BACKEND", default_qk, {"separate", "sgl-fused"})
    gemm = options.choice(
        "ENGINETAILOR_GEMM_BACKEND",
        "torch",
        {"torch", "torch-out", "tinygemm-narrow"},
    )
    mlp = options.choice(
        "ENGINETAILOR_MLP_BACKEND",
        default_mlp,
        {
            "torch",
            "sgl-swiglu",
            "flashinfer-swiglu",
            "native-swiglu",
        },
    )
    prefill_mlp = options.choice(
        "ENGINETAILOR_PREFILL_MLP_BACKEND",
        default_mlp,
        {
            "torch",
            "sgl-swiglu",
            "flashinfer-swiglu",
            "native-swiglu",
        },
    )
    native_swiglu_fields = [
        name
        for name, selected in (
            ("ENGINETAILOR_MLP_BACKEND", mlp),
            ("ENGINETAILOR_PREFILL_MLP_BACKEND", prefill_mlp),
        )
        if selected == "native-swiglu"
    ]
    if native_swiglu_fields:
        raise PlanError(
            "plan-aware Qwen3 cannot select native-swiglu until "
            "CapabilitySnapshot represents that backend; rejected "
            + ", ".join(native_swiglu_fields)
        )
    if (
        attention == "flashinfer"
        or norm == "flashinfer"
        or rope == "flashinfer"
        or gemm == "tinygemm-narrow"
        or mlp == "flashinfer-swiglu"
        or prefill_mlp == "flashinfer-swiglu"
    ) and not capabilities.flashinfer:
        raise PlanError("Qwen3 plan selects FlashInfer without that capability")
    if (
        qk == "sgl-fused" or mlp == "sgl-swiglu" or prefill_mlp == "sgl-swiglu"
    ) and not capabilities.sgl_kernel:
        raise PlanError("Qwen3 plan selects sgl-kernel without that capability")
    if qk == "sgl-fused" and rope != "flashinfer":
        raise PlanError(
            "ENGINETAILOR_QK_BACKEND=sgl-fused requires ENGINETAILOR_ROPE_BACKEND=flashinfer"
        )
    prefill_gemm = options.choice(
        "ENGINETAILOR_PREFILL_GEMM", precision, {"bf16", "fp8", "auto"}
    )
    if precision == "bf16" and prefill_gemm != "bf16":
        raise PlanError(
            f"TargetSpec precision=bf16 conflicts with ENGINETAILOR_PREFILL_GEMM={prefill_gemm}"
        )
    if precision == "fp8" and prefill_gemm not in {"fp8", "auto"}:
        raise PlanError(
            f"TargetSpec precision=fp8 conflicts with ENGINETAILOR_PREFILL_GEMM={prefill_gemm}"
        )

    fp8_gemm_request = options.choice(
        "ENGINETAILOR_FP8_GEMM",
        "auto",
        {"auto", "deepgemm", "rowwise"},
        aliases={
            "": "auto",
            "dg": "deepgemm",
            "1": "deepgemm",
            "on": "deepgemm",
            "true": "deepgemm",
            "yes": "deepgemm",
            "0": "rowwise",
            "off": "rowwise",
            "false": "rowwise",
            "no": "rowwise",
            "scaled_mm": "rowwise",
            "smm": "rowwise",
            "torch": "rowwise",
        },
    )
    act_quant_request = options.choice(
        "ENGINETAILOR_FP8_ACT_QUANT",
        "auto",
        {"auto", "sgl", "triton", "torch"},
        aliases={"fallback": "torch", "0": "torch", "off": "torch"},
    )
    if precision == "fp8":
        fp8_gemm_backend = (
            ("deepgemm" if deepgemm_fp8_available else "rowwise")
            if fp8_gemm_request == "auto"
            else fp8_gemm_request
        )
        fp8_act_quant_backend = (
            (
                "sgl"
                if capabilities.sgl_kernel
                else ("triton" if capabilities.triton else "torch")
            )
            if act_quant_request == "auto"
            else act_quant_request
        )
    else:
        fp8_gemm_backend = "disabled"
        fp8_act_quant_backend = "disabled"

    prefill_fp8_min_tokens = options.integer(
        "ENGINETAILOR_PREFILL_FP8_MIN_T",
        1024,
        minimum=0,
    )
    source_swiglu_min_tokens = 2048
    has_source_swiglu_shape = (
        prefill_gemm == "bf16"
        or (
            prefill_gemm == "auto"
            and prefill_fp8_min_tokens > source_swiglu_min_tokens
        )
    )
    source_swiglu_requested = options.enabled("ENGINETAILOR_BP_SRC_SWIGLU", True)
    if (
        has_source_swiglu_shape
        and source_swiglu_requested
        and options.explicit("ENGINETAILOR_BP_SRC_SWIGLU")
        and not deepgemm_source_swiglu_available
    ):
        raise PlanError(
            "ENGINETAILOR_BP_SRC_SWIGLU=1 requires the DeepGEMM capability "
            "for source-SwiGLU"
    )
    if (
        not has_source_swiglu_shape
        and source_swiglu_requested
        and options.explicit("ENGINETAILOR_BP_SRC_SWIGLU")
    ):
        raise PlanError(
            "ENGINETAILOR_BP_SRC_SWIGLU=1 requires a reachable bf16 prefill shape at "
            "or above the source-SwiGLU minimum token count"
        )
    source_swiglu_enabled = (
        has_source_swiglu_shape
        and source_swiglu_requested
        and deepgemm_source_swiglu_available
    )
    source_swiglu_impl = options.integer(
        "ENGINETAILOR_BP_SRC_SWIGLU_IMPL",
        2,
        minimum=0,
    )
    effective_options = _materialize_residual_options(
        options,
        capabilities=capabilities,
        prefill_gemm=prefill_gemm,
        norm_backend=norm,
        prefill_fp8_gemm_backend=fp8_gemm_backend,
        fp8_act_quant_backend=fp8_act_quant_backend,
        source_swiglu_enabled=source_swiglu_enabled,
        source_swiglu_impl=source_swiglu_impl,
    )

    return Qwen3ModelPlan(
        attention_backend=attention,
        norm_backend=norm,
        rope_backend=rope,
        qk_backend=qk,
        gemm_backend=gemm,
        mlp_backend=mlp,
        prefill_mlp_backend=prefill_mlp,
        prefill_gemm=prefill_gemm,
        prefill_fp8_min_tokens=prefill_fp8_min_tokens,
        prefill_fp8_gemm_backend=fp8_gemm_backend,
        fp8_act_quant_backend=fp8_act_quant_backend,
        deepgemm_min_free_gb=options.number(
            "ENGINETAILOR_FP8_DG_MIN_FREE_GB",
            12.0,
            minimum=0.0,
        ),
        source_swiglu_enabled=source_swiglu_enabled,
        source_swiglu_impl=source_swiglu_impl,
        source_swiglu_min_tokens=source_swiglu_min_tokens,
        source_swiglu_shape_fallback=True,
        options=effective_options,
    )
