"""Candidate preparation, flow execution and finalization.

Functions are re-exported unchanged by runtime, which owns the only dispatch
registry. Runtime helper lookups deliberately preserve the established live
profiler/override seam; this module never imports the frozen model oracle.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any

from .contracts import CandidateResult


def _prepare_context(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
) -> dict[str, Any]:
    """Call the official input-preparation stage with its public-call defaults."""

    supplied = dict(model_inputs)
    supplied.update(
        {
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "num_inference_timesteps": int(num_flow_steps),
            # Private Wall-X prepared fields are never caller-controlled.
            "prepared_action_interval": None,
            "prepared_padding_action": None,
        }
    )

    # ``generate_flow_action`` spells out this private method's arguments and
    # passes None for every omitted public-call option.  Deriving the names from
    # the bound signature keeps this adapter aligned with the pinned Wall-X
    # source without importing or copying that implementation.
    signature = inspect.signature(model._prepare_flow_action_inputs)
    kwargs = {name: supplied.get(name) for name in signature.parameters}
    return model._prepare_flow_action_inputs(**kwargs)


def official_eager(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED (ENABLE, not a speedup): factor the official prepare → execute → finalize flow path without changing its math; the Wall-OSS family gate measured rel-L2 0.0, cosine 1.0, and exact `(1,32,26)` output against the public oracle, while the skipped-final-update control was rejected at rel-L2 0.2173 / cosine 0.9782; retained as the faithful candidate seam and negative control."""

    from . import runtime as _runtime

    ctx, path = _runtime._prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="official_eager",
    )
    action_trajectory, _attention_maps = model._execute_flow_action(ctx)
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def _prepare_candidate_context(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool,
    path: str,
) -> tuple[dict[str, Any], str]:
    from . import runtime as _runtime

    ctx = _runtime._prepare_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
    )

    if negative_control:
        # A shallow context copy is sufficient: the only deliberate change is a
        # new view of the immutable timestep schedule.  The model, its weights,
        # the caller's inputs, and the original context are never modified.
        ctx = copy.copy(ctx)
        times = ctx["times"]
        if len(times) < 3:
            raise ValueError(
                "skip-final-update control needs at least two flow updates"
            )
        ctx["times"] = times[:-1]
        path += ":skip_final_update"
    return ctx, path


def _finalize_candidate_result(
    model: Any,
    ctx: dict[str, Any],
    action_trajectory: Any,
    path: str,
) -> CandidateResult:
    normalized_actions = action_trajectory[-1]
    finalized = model._finalize_flow_action_output(action_trajectory, ctx)
    actions = finalized["predict_action"]
    return CandidateResult(
        normalized_actions=normalized_actions,
        actions=actions,
        path=path,
    )


def fused_rmsnorm(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED: temporarily swap exactly the 73 ordinary action-expert RMSNorm modules to a public `torch.nn.functional.rms_norm` wrapper that preserves Wall-X FP32 variance, FP32 weight, BF16 output, and `(tensor, None)` API; this redispatch gate_walloss PASSed at rel-L2 7.173054e-04 / cosine 0.999999762, CONTROL PASS still rejected skipped-update at rel-L2 0.2172822 / cosine 0.978198886, archived clean launch census showed RMSNorm 5,840→2,190 launches and total 25,886→22,236, and same-run median-5 e2e improved 595.250→543.195 ms (-8.75%), clearing the 5% bar."""

    from . import runtime as _runtime

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _runtime._prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fused_rmsnorm",
    )
    with fused_action_rmsnorms(model):
        action_trajectory, _attention_maps = model._execute_flow_action(ctx)
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — KEPT/default-off: retain the original environment-selected fixed-index suffix composition and its SM100 experiment history; on Thor its pre-repair native-GQA default failed before capture, while the separately named `fixed_index_capture_sdpa` passed the repaired gate and won 606.693→340.845 ms (-43.82%), so legacy selection remains explicit rather than sharing the accepted SDPA executor."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _runtime._prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_capture",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [execute_fixed_index_action(model, ctx)]
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture_sdpa(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — KEPT/default-off rollback: restore official post-cache projection-dtype Q/K/V ordering and source-select the retained repeated-K/V PyTorch-SDPA suffix graph without environment mutation; it remains the explicit rollback after native GQA passed the Thor gate/control and lowered the same-process median-5 action latency 340.177→292.656 ms (-13.97%), outside the 6.804 ms noise threshold."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _runtime._prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_capture_sdpa",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [
                execute_fixed_index_action(
                    model,
                    ctx,
                    attention_mode="sdpa",
                )
            ]
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture_native_gqa(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED/explicit rollback: source-select the inherited ordinary FlashAttention-2 native-GQA suffix graph with repaired post-cache Q/K/V dtype parity and storage distinct from SDPA; on Thor it passed gate/control at rel-L2 7.048976e-4 / cosine 0.999999762 and lowered same-process median-5 latency 340.177→292.656 ms (-13.97%), then remained the zero-native-call `ENGINETAILOR_WALLOSS_VARIANT=fixed_index_capture_native_gqa` kill switch after the separately gated SM110 SwiGLU composition won 292.327→278.899 ms (-13.428 ms)."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _runtime._prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_capture_native_gqa",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [
                execute_fixed_index_action(
                    model,
                    ctx,
                    attention_mode="native_gqa",
                )
            ]
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture_native_gqa_swiglu(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED/default-on: replace exactly the measured 32 vision, 36 prefix-expert, and 36 action-expert `silu(gate) * up` fragments with the source-built SM110 standalone native SwiGLU kernel while retaining every official projection and the accepted native-GQA fixed-index flow; the corrected one-shot control proved 395 shortened-path calls, the faithful gate passed at rel-L2 3.492546e-03 / cosine 0.999993801, and one-resident-model opposite-order median-5 improved explicit `fixed_index_capture_native_gqa` 292.327→278.899 ms (-13.428 ms, -4.594%), beyond the 5.847 ms noise threshold, with one capture, nine replays, stable pointers, cold/warm dispatch deltas 287/107, no fallback, and zero native calls through the explicit rollback."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    with _runtime.native_walloss_swiglus(
        model,
        negative_control=negative_control,
    ):
        ctx, path = _runtime._prepare_candidate_context(
            model,
            model_inputs,
            action_horizon=action_horizon,
            action_dim=action_dim,
            num_flow_steps=num_flow_steps,
            negative_control=negative_control,
            path="fixed_index_capture_native_gqa_swiglu",
        )
        with fused_action_rmsnorms(model):
            if negative_control:
                action_trajectory, _attention_maps = model._execute_flow_action(ctx)
            else:
                action_trajectory = [
                    execute_fixed_index_action(
                        model,
                        ctx,
                        attention_mode="native_gqa",
                    )
                ]
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_flat_outer(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — EXPERIMENTAL/default-off: directly capture the pinned 638-token full prefill, all 36 persistent 606-token prefix K/V writes, first Euler update, and nine remaining postfix/Euler updates in exactly one flat CUDA graph; this source-only R7 implementation has not run its leased-SM100 Phase-A numerical gate or paired benchmark yet and therefore requires explicit `ENGINETAILOR_WALLOSS_VARIANT=fixed_index_flat_outer` opt-in."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _runtime._prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_flat_outer",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [execute_fixed_index_flat_outer_action(model, ctx)]
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_flat_outer_vision_graph(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — EXPERIMENTAL/default-off: capture the pinned fixed-shape two-camera vision tower as one direct CUDA graph, then execute the independently accepted and unchanged R7 single flat action graph; Phase-A and the paired benchmark remain mandatory before this path can be considered a win."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )
    from vendor.walloss_vision_graph import scoped_vision_graph_forward

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    with scoped_vision_graph_forward(model) as vision_patch:
        ctx, path = _runtime._prepare_candidate_context(
            model,
            model_inputs,
            action_horizon=action_horizon,
            action_dim=action_dim,
            num_flow_steps=num_flow_steps,
            negative_control=negative_control,
            path="fixed_index_flat_outer_vision_graph",
        )
        vision_patch.assert_complete()

    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [execute_fixed_index_flat_outer_action(model, ctx)]
    return _runtime._finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_flat_outer_vision_graph_prepared(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — EXPERIMENTAL/default-off: reproduce the certified fixed request around one unchanged R9 vision graph and one unchanged R7 action graph, using the separately accepted Wall-X fixed action-interval/padding API, one single-use R7 admission token, and exact full-width finalization to remove pre-action CUDA D2H waits; Phase A, mutation testing, profiling, fresh-process validation, gate/control, and paired timing remain mandatory, while R9 stays the rollback."""

    from . import runtime as _runtime

    from vendor.walloss_fixed_index import (
        EXPECTED_ACTION_DIM,
        EXPECTED_ACTION_HORIZON,
        EXPECTED_FLOW_STEPS,
    )
    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )
    from vendor.walloss_prepared_inputs import (
        PREPARED_INPUTS_MODEL_ATTRIBUTE,
        PreparedInputsContractError,
        PreparedInputsExecutor,
    )
    from vendor.walloss_vision_graph import scoped_vision_graph_forward

    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms

    if (
        int(action_horizon) != EXPECTED_ACTION_HORIZON
        or int(action_dim) != EXPECTED_ACTION_DIM
        or int(num_flow_steps) != EXPECTED_FLOW_STEPS
    ):
        raise PreparedInputsContractError(
            "R11 requires action_horizon=32, action_dim=26, num_flow_steps=10"
        )

    path = "fixed_index_flat_outer_vision_graph_prepared"

    def execute_and_finalize(
        ctx: dict[str, Any],
        *,
        prepared_executor: PreparedInputsExecutor | None = None,
    ) -> CandidateResult:
        candidate_path = path
        if negative_control:
            ctx = copy.copy(ctx)
            times = ctx["times"]
            if len(times) < 3:
                raise ValueError(
                    "skip-final-update control needs at least two flow updates"
                )
            ctx["times"] = times[:-1]
            candidate_path += ":skip_final_update"

        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            admission = (
                None
                if prepared_executor is None
                else prepared_executor.issue_action_admission(ctx)
            )
            if admission is None:
                action = execute_fixed_index_flat_outer_action(model, ctx)
            else:
                action = execute_fixed_index_flat_outer_action(
                    model,
                    ctx,
                    certified_admission=admission,
                )
            action_trajectory = [action]
        if prepared_executor is not None and not negative_control:
            normalized_actions = action_trajectory[-1]
            actions = prepared_executor.finalize_full_width_actions(
                action_trajectory,
                ctx,
            )
            return CandidateResult(
                normalized_actions=normalized_actions,
                actions=actions,
                path=candidate_path,
            )
        return _runtime._finalize_candidate_result(
            model,
            ctx,
            action_trajectory,
            candidate_path,
        )

    executor = getattr(model, PREPARED_INPUTS_MODEL_ATTRIBUTE, None)
    if executor is None:
        with scoped_vision_graph_forward(model) as vision_patch:
            ctx = _runtime._prepare_context(
                model,
                model_inputs,
                action_horizon=action_horizon,
                action_dim=action_dim,
                num_flow_steps=num_flow_steps,
            )
            vision_patch.assert_complete()
        candidate = PreparedInputsExecutor.bind_from_official(
            model,
            model_inputs,
            ctx,
        )
        with fused_action_rmsnorms(model) as fused_records:
            result = execute_and_finalize(ctx)
        if not negative_control:
            # Retain and cold-validate the exact wrapper objects whose
            # parameter topology the accepted R7 graph captured.
            candidate.bind_fused_records(fused_records)
            candidate.seal()
            setattr(model, PREPARED_INPUTS_MODEL_ATTRIBUTE, candidate)
        return result

    if not isinstance(executor, PreparedInputsExecutor):
        raise PreparedInputsContractError(
            "model prepared-input executor attribute has an unexpected type"
        )
    with executor.hot_context(
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        expect_action_replay=not negative_control,
    ) as ctx:
        # Keep the executor-owned single-writer lock through both graph
        # execution and official finalization.
        return execute_and_finalize(
            ctx,
            prepared_executor=executor,
        )


def cuda_graph_replay(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — REJECTED: the profile showed 684.920 ms wall versus 98.434 ms summed kernel time and 25,886 launches, so fixed-shape action CUDA-graph replay was the correct high-headroom hypothesis; the first trial stopped on an overly strict DOF-mask guard, then two corrected capture trials failed before numerical comparison (the first explicitly at stream-capture-unsupported dynamic boolean indexing and the bounded fixed-index retry still invalidated capture), so no performance number is admissible; default-off and deliberately non-runnable until Wall-X exposes a capture-safe fixed-index execution API, at which point the direction may be reopened and re-gated."""

    del (
        model,
        model_inputs,
        action_horizon,
        action_dim,
        num_flow_steps,
        negative_control,
    )
    raise RuntimeError(
        "cuda_graph_replay is REJECTED/default-off: official Wall-X action "
        "execution is not CUDA-capture-safe; see the variant VERDICT"
    )
