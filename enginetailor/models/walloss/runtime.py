"""Public Wall-OSS candidate dispatch and live instrumentation state.

Execution lives in flow; reversible native swaps live in swiglu. Re-exports
retain callable identity and source visibility. The implementations resolve
helper overrides here at call time, so profiler hooks retain their old scope.
External Wall-X imports remain lazy and the frozen oracle stays in model.py.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from enginetailor.backends import native_swiglu
from .contracts import (
    ACCEPTED_EXECUTOR_ATTRIBUTE,
    CANDIDATE_EXECUTOR_ATTRIBUTE,
    EXPECTED_SWAP_SITES,
    SCOPE_CONTRACTS,
    CandidateResult,
    ScopeContract,
    SwiGLUSwapRecord,
    _MISSING,
)

LAST_CONTEXT_STATS: dict[str, Any] | None = None

from .swiglu import (  # noqa: E402 — state exists before implementation import
    NativeWallOSSSwiGLUMLP,
    _replace_swiglu,
    restore_native_walloss_swiglus,
    install_native_walloss_swiglus,
    _warm_native_specializations,
    _set_or_delete,
    native_walloss_swiglus,
)
from .flow import (  # noqa: E402
    _prepare_context,
    official_eager,
    _prepare_candidate_context,
    _finalize_candidate_result,
    fused_rmsnorm,
    fixed_index_capture,
    fixed_index_capture_sdpa,
    fixed_index_capture_native_gqa,
    fixed_index_capture_native_gqa_swiglu,
    fixed_index_flat_outer,
    fixed_index_flat_outer_vision_graph,
    fixed_index_flat_outer_vision_graph_prepared,
    cuda_graph_replay,
)

CANDIDATE_VARIANTS: dict[str, Callable[..., CandidateResult]] = {
    "cuda_graph_replay": cuda_graph_replay,
    "fixed_index_capture": fixed_index_capture,
    "fixed_index_capture_native_gqa": fixed_index_capture_native_gqa,
    "fixed_index_capture_native_gqa_swiglu": (fixed_index_capture_native_gqa_swiglu),
    "fixed_index_capture_sdpa": fixed_index_capture_sdpa,
    "fixed_index_flat_outer": fixed_index_flat_outer,
    "fixed_index_flat_outer_vision_graph": fixed_index_flat_outer_vision_graph,
    "fixed_index_flat_outer_vision_graph_prepared": (
        fixed_index_flat_outer_vision_graph_prepared
    ),
    "fused_rmsnorm": fused_rmsnorm,
    "official_eager": official_eager,
}


def select_variant(
    variant: str | None = None,
) -> tuple[str, Callable[..., CandidateResult]]:
    """Resolve a variant; set ``ENGINETAILOR_WALLOSS_VARIANT=fixed_index_capture_native_gqa``
    to restore the accepted pre-SwiGLU rollback.
    """

    name = variant or os.environ.get(
        "ENGINETAILOR_WALLOSS_VARIANT",
        "fixed_index_capture_native_gqa_swiglu",
    )
    try:
        implementation = CANDIDATE_VARIANTS[name]
    except KeyError as exc:
        available = ", ".join(sorted(CANDIDATE_VARIANTS))
        raise ValueError(
            f"unknown Wall-OSS candidate {name!r}; available: {available}"
        ) from exc
    return name, implementation


def run_candidate(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    variant: str | None = None,
    negative_control: bool = False,
) -> CandidateResult:
    """Run one selected Wall-OSS candidate."""

    name, implementation = select_variant(variant)
    result = implementation(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
    )
    if result.path.split(":", 1)[0] != name:
        raise RuntimeError(
            f"candidate {name!r} returned inconsistent path {result.path!r}"
        )
    return result
