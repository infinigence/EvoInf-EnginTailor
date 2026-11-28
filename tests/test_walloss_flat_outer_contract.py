from __future__ import annotations

import ast
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import (
    PINNED_MODEL_REVISION,
    PINNED_WALL_X_REVISION,
    FixedContractError,
    _cache_pairs,
    _python_boundaries,
    build_fixed_index_layout,
)
from vendor.walloss_fixed_index.flat_outer import (
    EXPECTED_CUDA_CAPABILITY,
    EXPECTED_FULL_SEQUENCE,
    EXPECTED_PREFIX_LENGTH,
    FLAT_OUTER_CAPTURED_UPDATES,
    FLAT_OUTER_GRAPH_FIELDS,
    FlatOuterActionExecutor,
    FlatOuterPhaseAOutputs,
    FlatPrefixCache,
    build_flat_outer_invariant_fingerprints,
    materialize_flat_outer_metadata,
    run_flat_outer_phase_a_eager,
    validate_flat_outer_context_shapes,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor" / "walloss_fixed_index" / "flat_outer.py"
ACTION_HORIZON = 32
ACTION_DIM = 26
MODEL_HIDDEN = 2048
NUM_LAYERS = 36
KV_HEADS = 2
HEAD_DIM = 128


def _pinned_dof_mask() -> torch.Tensor:
    dof = torch.zeros((1, ACTION_HORIZON, ACTION_DIM), dtype=torch.float32)
    dof[..., 0:9] = 1.0
    dof[..., 10:20] = 1.0
    return dof


def _cpu_context(
    *,
    positional_masks: Any = None,
) -> dict[str, Any]:
    input_ids = torch.zeros((1, EXPECTED_FULL_SEQUENCE), dtype=torch.long)
    input_ids[:, EXPECTED_PREFIX_LENGTH:] = 17
    flow_action_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    flow_action_mask[:, EXPECTED_PREFIX_LENGTH:] = True
    moe_token_types = flow_action_mask.to(torch.long)
    position_ids = (
        torch.arange(
            EXPECTED_FULL_SEQUENCE,
            dtype=torch.long,
        )
        .view(1, 1, -1)
        .expand(3, 1, -1)
        .clone()
    )
    return {
        "batch_size": 1,
        "action_horizon": ACTION_HORIZON,
        "action_dim": ACTION_DIM,
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": torch.ones_like(input_ids),
        "moe_token_types": moe_token_types,
        "flow_action_mask": flow_action_mask,
        "inputs_embeds": torch.zeros(
            (1, EXPECTED_FULL_SEQUENCE, MODEL_HIDDEN),
            dtype=torch.bfloat16,
        ),
        "noisy_action": torch.zeros(
            (1, ACTION_HORIZON, ACTION_DIM),
            dtype=torch.float32,
        ),
        "dof_mask": _pinned_dof_mask(),
        "padding_action": torch.zeros((1, ACTION_DIM), dtype=torch.float32),
        "times": torch.linspace(0.0, 1.0, 11, dtype=torch.float32) * 0.999,
        "prefix_length": EXPECTED_PREFIX_LENGTH,
        "positional_masks": positional_masks,
        "output_attentions": False,
        "adarms_cond": None,
    }


def _layout(ctx: dict[str, Any]):
    return build_fixed_index_layout(
        ctx["flow_action_mask"],
        ctx["moe_token_types"],
        ctx["times"],
        ctx["noisy_action"],
        model_revision=PINNED_MODEL_REVISION,
        wall_x_revision=PINNED_WALL_X_REVISION,
    )


class _MetadataTransformer:
    def __init__(self, *, shift_full_positions: bool = False):
        self.shift_full_positions = shift_full_positions

    def _update_position_ids(
        self,
        position_ids: torch.Tensor,
        moe_token_types: torch.Tensor,
        positional_masks: Any,
    ) -> torch.Tensor:
        del moe_token_types
        if self.shift_full_positions and positional_masks is not None:
            return position_ids + 1000
        return position_ids

    def _update_joint_attention_mask_2d(
        self,
        *,
        attention_mask: torch.Tensor,
        moe_token_types: torch.Tensor,
        positional_masks: Any,
    ) -> torch.Tensor:
        del attention_mask, positional_masks
        return torch.tril(
            torch.ones(
                (
                    moe_token_types.shape[0],
                    EXPECTED_FULL_SEQUENCE,
                    EXPECTED_FULL_SEQUENCE,
                ),
                dtype=torch.bfloat16,
            )
        )


class _MetadataModel:
    def __init__(
        self,
        *,
        shift_full_positions: bool = False,
        shift_postfix_positions: bool = False,
    ):
        self.model = _MetadataTransformer(shift_full_positions=shift_full_positions)
        self.shift_postfix_positions = shift_postfix_positions

    def _prepare_flow_postfix(
        self,
        ctx: dict[str, Any],
        prefix_kv_cache: Any,
    ) -> tuple[Any, ...]:
        assert prefix_kv_cache is None
        position_ids = ctx["position_ids"][:, :, EXPECTED_PREFIX_LENGTH:]
        if self.shift_postfix_positions:
            position_ids = position_ids + 1
        inputs_embeds = ctx["inputs_embeds"][
            :,
            EXPECTED_PREFIX_LENGTH:,
            :,
        ].contiguous()
        attention_mask = torch.ones(
            (1, ACTION_HORIZON, EXPECTED_FULL_SEQUENCE),
            dtype=torch.bool,
        )
        token_types = ctx["moe_token_types"][
            :,
            EXPECTED_PREFIX_LENGTH:,
        ].contiguous()
        input_ids = ctx["input_ids"][
            :,
            EXPECTED_PREFIX_LENGTH:,
        ].contiguous()
        return (
            position_ids,
            inputs_embeds,
            attention_mask,
            token_types,
            input_ids,
            None,
            None,
            None,
        )


def _function_source(name: str) -> str:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            )
            and node.name == name
        ):
            return (
                ast.get_source_segment(
                    SOURCE.read_text(encoding="utf-8"),
                    node,
                )
                or ""
            )
    raise AssertionError(f"missing function {name}")


def test_flat_outer_source_has_one_graph_constructor_and_one_replay_site() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    graph_constructors = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "CUDAGraph"
    ]
    replay_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "replay"
    ]

    assert len(graph_constructors) == 1
    assert len(replay_calls) == 1
    assert FLAT_OUTER_GRAPH_FIELDS == ("outer_graph",)
    assert FlatOuterActionExecutor.graph_object_fields == ("outer_graph",)
    assert FlatOuterActionExecutor.uses_nested_graphs is False
    assert EXPECTED_CUDA_CAPABILITY == (10, 0)
    assert FLAT_OUTER_CAPTURED_UPDATES == 10
    assert FlatOuterActionExecutor.captured_flow_updates == 10

    forbidden = {
        "FixedIndexActionExecutor",
        "execute_fixed_index_action",
        "_enginetailor_fixed_index_executor",
    }
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert not forbidden.intersection(names | attributes)


def test_flat_body_orders_full_prefill_first_euler_then_nine_direct_steps() -> None:
    body = _function_source("_flat_body")
    full_index = body.index("_fixed_full_transformer_hidden")
    first_index = body.index("_first_euler_from_hidden")
    loop_index = body.index("range(1, EXPECTED_FLOW_STEPS)")
    postfix_index = body.index("_postfix_body_direct")
    assert full_index < first_index < loop_index < postfix_index
    assert ".replay(" not in body


def test_request_entries_refresh_once_immediately_before_the_only_replay() -> None:
    ensure = _function_source("ensure_captured")
    run = _function_source("run")
    assert "refresh_request_inputs" not in ensure
    assert run.count("refresh_request_inputs") == 1
    assert run.count(".replay()") == 1
    assert ensure.count("_assert_materialized_metadata") == 3
    assert run.count("_assert_materialized_metadata") == 1
    assert run.index("_assert_materialized_metadata") < run.index(".replay()")
    assert run.index("refresh_request_inputs") < run.index(".replay()")


def test_prefix_kv_write_is_after_rope_and_before_repeat() -> None:
    body = _function_source("_fixed_full_attention_forward")
    rope_index = body.index("_apply_rotary_pos_embed")
    key_write_index = body.index("prefix_key.copy_")
    value_write_index = body.index("prefix_value.copy_")
    repeat_index = body.index("_repeat_kv_heads")
    assert rope_index < key_write_index < repeat_index
    assert rope_index < value_write_index < repeat_index


def test_flat_context_accepts_only_pinned_shape_dtype_and_padding_broadcast() -> None:
    ctx = _cpu_context()
    validate_flat_outer_context_shapes(ctx)

    bad_prefix = dict(ctx, prefix_length=605)
    with pytest.raises(FixedContractError, match="prefix_length"):
        validate_flat_outer_context_shapes(bad_prefix)

    bad_inputs = dict(
        ctx,
        inputs_embeds=ctx["inputs_embeds"].to(torch.float32),
    )
    with pytest.raises(FixedContractError, match="bfloat16"):
        validate_flat_outer_context_shapes(bad_inputs)

    bad_padding = dict(
        ctx,
        padding_action=torch.zeros((2, ACTION_DIM), dtype=torch.float32),
    )
    with pytest.raises(FixedContractError, match="broadcast"):
        validate_flat_outer_context_shapes(bad_padding)


def test_materialized_metadata_collapses_raw_and_full_positions_without_masks() -> None:
    ctx = _cpu_context()
    metadata = materialize_flat_outer_metadata(
        _MetadataModel(),
        ctx,
        _layout(ctx),
    )
    assert tuple(metadata.full_position_ids.shape) == (
        3,
        1,
        EXPECTED_FULL_SEQUENCE,
    )
    assert tuple(metadata.full_attention_mask.shape) == (
        1,
        EXPECTED_FULL_SEQUENCE,
        EXPECTED_FULL_SEQUENCE,
    )
    assert metadata.full_attention_mask.dtype == torch.bfloat16
    assert torch.equal(
        metadata.postfix.position_ids,
        metadata.full_position_ids[:, :, EXPECTED_PREFIX_LENGTH:],
    )


def test_materialized_metadata_preserves_official_masked_full_raw_postfix_split() -> (
    None
):
    positional_masks = {
        "ar_predict_token_positions": torch.zeros(
            (1, EXPECTED_FULL_SEQUENCE),
            dtype=torch.bool,
        )
    }
    ctx = _cpu_context(positional_masks=positional_masks)
    metadata = materialize_flat_outer_metadata(
        _MetadataModel(shift_full_positions=True),
        ctx,
        _layout(ctx),
    )
    assert torch.equal(
        metadata.postfix.position_ids,
        ctx["position_ids"][:, :, EXPECTED_PREFIX_LENGTH:],
    )
    assert not torch.equal(
        metadata.postfix.position_ids,
        metadata.full_position_ids[:, :, EXPECTED_PREFIX_LENGTH:],
    )


def test_materialized_metadata_rejects_postfix_position_helper_drift() -> None:
    ctx = _cpu_context()
    with pytest.raises(FixedContractError, match="raw context suffix"):
        materialize_flat_outer_metadata(
            _MetadataModel(shift_postfix_positions=True),
            ctx,
            _layout(ctx),
        )


def test_invariant_fingerprint_ignores_entry_contents_but_detects_mask_drift() -> None:
    ctx = _cpu_context()
    expected = build_flat_outer_invariant_fingerprints(ctx)
    changed_entry = dict(
        ctx,
        inputs_embeds=torch.ones_like(ctx["inputs_embeds"]),
        noisy_action=torch.ones_like(ctx["noisy_action"]),
        padding_action=torch.ones_like(ctx["padding_action"]),
    )
    assert build_flat_outer_invariant_fingerprints(changed_entry) == expected

    changed_mask = dict(ctx)
    changed_mask["attention_mask"] = ctx["attention_mask"].clone()
    changed_mask["attention_mask"][0, 0] = 0
    assert build_flat_outer_invariant_fingerprints(changed_mask) != expected


def test_materialized_metadata_version_fast_path_fails_closed_on_mutation() -> None:
    executor = object.__new__(FlatOuterActionExecutor)
    executor.full_position_ids = torch.arange(6).view(1, 1, 6)
    executor.full_attention_mask = torch.ones((1, 6, 6), dtype=torch.bfloat16)
    executor.postfix_position_ids = torch.arange(3).view(1, 1, 3)
    executor.postfix_attention_mask = torch.ones((1, 3, 6), dtype=torch.bool)
    executor.materialized_fingerprints = executor._materialized_content_fingerprints()
    executor._materialized_versions = executor._materialized_version_snapshot()

    executor._assert_materialized_metadata(stage="unit replay")
    executor.full_position_ids.add_(1)
    with pytest.raises(
        FixedContractError,
        match=r"full_position_ids.*content=\['full_position_ids'\]",
    ):
        executor._assert_materialized_metadata(stage="unit replay")


def _mock_pointer_executor() -> FlatOuterActionExecutor:
    executor = object.__new__(FlatOuterActionExecutor)
    processor = SimpleNamespace(
        w1=torch.nn.Linear(2, 2),
        w2=torch.nn.Linear(2, 2),
        w3=torch.nn.Linear(2, 2),
        action_proj_back=torch.nn.Linear(2, 2),
    )
    executor.model = SimpleNamespace(
        model=torch.nn.Sequential(torch.nn.Linear(2, 2)),
        action_preprocessor=processor,
    )
    for name in (
        "full_inputs_static",
        "entry_noise_static",
        "padding_action_static",
        "full_position_ids",
        "full_attention_mask",
        "postfix_position_ids",
        "postfix_attention_mask",
        "postfix_cache_position",
        "time_embeddings",
        "dts",
        "dof_mask",
        "one_minus_dof",
        "masked_action_static",
        "concat_static",
        "postfix_inputs_static",
    ):
        setattr(executor, name, torch.empty(1))
    action = SimpleNamespace(device_indices=torch.arange(2))
    experts = SimpleNamespace(
        permutation_indices=torch.arange(2),
        inverse_permutation_indices=torch.arange(2),
    )
    executor.layout = SimpleNamespace(action=action, experts=experts)
    executor.postfix_action = action
    executor.postfix_experts = experts
    executor.prefix_cache = FlatPrefixCache(
        [torch.empty(1) for _ in range(NUM_LAYERS)],
        [torch.empty(1) for _ in range(NUM_LAYERS)],
    )
    executor.outer_graph = None
    executor.final_state_static = None
    executor._static_ptrs = executor._pointer_snapshot(include_output=False)
    return executor


def test_captured_model_parameter_pointer_replacement_fails_closed() -> None:
    executor = _mock_pointer_executor()
    assert "captured_transformer_parameter:0.weight" in executor._static_ptrs
    assert "captured_action_w1_parameter:weight" in executor._static_ptrs

    layer = executor.model.model[0]
    layer.weight = torch.nn.Parameter(layer.weight.detach().clone())
    with pytest.raises(
        FixedContractError,
        match=r"captured_transformer_parameter:0\.weight",
    ):
        executor._assert_static_pointers()


@dataclass(frozen=True)
class _OfficialPhaseA:
    full_hidden: torch.Tensor
    action_hidden: torch.Tensor
    action_prediction: torch.Tensor
    prefix_keys: tuple[torch.Tensor, ...]
    prefix_values: tuple[torch.Tensor, ...]
    first_state: torch.Tensor


def _official_phase_a(model: Any, ctx: dict[str, Any]) -> _OfficialPhaseA:
    layout = _layout(ctx)
    starts, ends = _python_boundaries(layout.experts)
    output = model.model(
        input_ids=None,
        attention_mask=ctx["attention_mask"],
        position_ids=ctx["position_ids"],
        past_key_values=None,
        inputs_embeds=ctx["inputs_embeds"],
        moe_token_types=ctx["moe_token_types"],
        start_indices=starts,
        end_indices=ends,
        positional_masks=ctx["positional_masks"],
        use_cache=True,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
        adarms_conds=[None, None],
    )
    full_hidden = output.last_hidden_state
    action_hidden = (
        full_hidden.reshape(-1, MODEL_HIDDEN)
        .index_select(
            0,
            layout.action.device_indices,
        )
        .to(torch.float32)
    )
    action_prediction = model.action_preprocessor.action_proj_back(
        action_hidden[:, :1024]
    ).reshape((1, ACTION_HORIZON, ACTION_DIM))
    entry = ctx["noisy_action"]
    v_padding = ctx["padding_action"] - entry
    velocity = v_padding * (1.0 - ctx["dof_mask"]) + action_prediction * ctx["dof_mask"]
    first_state = entry + (layout.times[1] - layout.times[0]) * velocity
    cache_pairs = _cache_pairs(output.past_key_values)
    return _OfficialPhaseA(
        full_hidden=full_hidden,
        action_hidden=action_hidden,
        action_prediction=action_prediction,
        prefix_keys=tuple(
            key[:, :, :EXPECTED_PREFIX_LENGTH, :] for key, _value in cache_pairs
        ),
        prefix_values=tuple(
            value[:, :, :EXPECTED_PREFIX_LENGTH, :] for _key, value in cache_pairs
        ),
        first_state=first_state,
    )


def _assert_phase_a_exact(
    reference: _OfficialPhaseA,
    candidate: FlatOuterPhaseAOutputs,
) -> None:
    assert len(reference.prefix_keys) == len(candidate.prefix_keys) == NUM_LAYERS
    assert len(reference.prefix_values) == len(candidate.prefix_values) == NUM_LAYERS

    # First assertion by contract: layer-0 K after RoPE and before KV repeat.
    torch.testing.assert_close(
        candidate.prefix_keys[0],
        reference.prefix_keys[0],
        rtol=0.0,
        atol=0.0,
    )
    for layer in range(NUM_LAYERS):
        expected_shape = (1, KV_HEADS, EXPECTED_PREFIX_LENGTH, HEAD_DIM)
        assert tuple(candidate.prefix_keys[layer].shape) == expected_shape
        assert tuple(candidate.prefix_values[layer].shape) == expected_shape
        torch.testing.assert_close(
            candidate.prefix_keys[layer],
            reference.prefix_keys[layer],
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            candidate.prefix_values[layer],
            reference.prefix_values[layer],
            rtol=0.0,
            atol=0.0,
        )
    for name in (
        "full_hidden",
        "action_hidden",
        "action_prediction",
        "first_state",
    ):
        torch.testing.assert_close(
            getattr(candidate, name),
            getattr(reference, name),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.skipif(
    os.environ.get("ENGINETAILOR_RUN_WALLOSS_FLAT_PHASE_A") != "1",
    reason="leased-GPU Phase A is explicit and must run before graph timing",
)
def test_gpu_phase_a_full_hidden_action_all_kv_and_first_state() -> None:
    if not torch.cuda.is_available():
        pytest.fail("ENGINETAILOR_RUN_WALLOSS_FLAT_PHASE_A=1 requires the leased SM100")

    from enginetailor.models.walloss.loader import load_walloss, make_seeded_inputs
    from enginetailor.models.walloss.model import configure_runtime, reset_rngs
    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms
    from enginetailor.models.walloss.runtime import _prepare_context

    configure_runtime()
    bundle = load_walloss()
    model = bundle.adapter._model
    assert model.training is False

    # Keep the gate/benchmark's default seed-0 observation and token metadata
    # fixed.  Vary only the flow RNG so the two requests have distinct entry
    # noise without changing the single 638-token graph bucket.
    fixed_inputs = make_seeded_inputs(bundle)
    entry_noises: list[torch.Tensor] = []
    layout_fingerprints: list[str] = []
    invariant_fingerprints = []
    for rng_seed in (0, 1):
        reset_rngs(rng_seed)
        ctx = _prepare_context(
            model,
            fixed_inputs.model_inputs,
            action_horizon=bundle.action_horizon,
            action_dim=bundle.action_dim,
            num_flow_steps=bundle.num_flow_steps,
        )
        assert tuple(ctx["input_ids"].shape) == (1, EXPECTED_FULL_SEQUENCE)
        assert int(ctx["prefix_length"]) == EXPECTED_PREFIX_LENGTH
        entry_noises.append(ctx["noisy_action"].detach().clone())
        layout_fingerprints.append(_layout(ctx).fingerprint)
        invariant_fingerprints.append(build_flat_outer_invariant_fingerprints(ctx))
        with torch.no_grad(), fused_action_rmsnorms(model):
            reference = _official_phase_a(model, ctx)
            cold = run_flat_outer_phase_a_eager(model, ctx)
            warm = run_flat_outer_phase_a_eager(model, ctx)
        _assert_phase_a_exact(reference, cold)
        _assert_phase_a_exact(reference, warm)
        _assert_phase_a_exact(
            _OfficialPhaseA(
                full_hidden=cold.full_hidden,
                action_hidden=cold.action_hidden,
                action_prediction=cold.action_prediction,
                prefix_keys=cold.prefix_keys,
                prefix_values=cold.prefix_values,
                first_state=cold.first_state,
            ),
            warm,
        )
        print(
            "PHASE_A_EXACT "
            f"rng_seed={rng_seed} seq={EXPECTED_FULL_SEQUENCE} "
            f"prefix={EXPECTED_PREFIX_LENGTH} layers={NUM_LAYERS} "
            "cold=true warm=true"
        )

    assert not torch.equal(entry_noises[0], entry_noises[1])
    assert layout_fingerprints[0] == layout_fingerprints[1]
    assert invariant_fingerprints[0] == invariant_fingerprints[1]
    noise_max_abs = (
        (entry_noises[0].float() - entry_noises[1].float()).abs().max().item()
    )
    print(
        "PHASE_A_FRESHNESS "
        "same_layout=true same_invariants=true noise_equal=false "
        f"noise_max_abs={noise_max_abs:.9e} "
        f"layout_fingerprint={layout_fingerprints[0]}"
    )

    # A different observation seed changes normalized proprioception text and
    # can therefore produce a different token bucket.  Preserve proof that the
    # 638/606 candidate rejects that request instead of silently replaying the
    # wrong graph.
    variable_inputs = make_seeded_inputs(bundle, seed=1)
    reset_rngs(variable_inputs.seed)
    variable_ctx = _prepare_context(
        model,
        variable_inputs.model_inputs,
        action_horizon=bundle.action_horizon,
        action_dim=bundle.action_dim,
        num_flow_steps=bundle.num_flow_steps,
    )
    assert tuple(variable_ctx["input_ids"].shape) == (1, 636)
    assert int(variable_ctx["prefix_length"]) == 604
    with pytest.raises(FixedContractError, match="prefix_length=604"):
        validate_flat_outer_context_shapes(variable_ctx)
    print(
        "PHASE_A_FAIL_CLOSED observation_seed=1 seq=636 prefix=604 "
        "expected_seq=638 expected_prefix=606"
    )


def _pointer_census(snapshot: dict[str, int]) -> dict[str, Any]:
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    return {
        "count": len(snapshot),
        "parameter_count": sum("_parameter:" in name for name in snapshot),
        "buffer_count": sum("_buffer:" in name for name in snapshot),
        "prefix_cache_count": sum(name.startswith("prefix_") for name in snapshot),
        "digest": hashlib.sha256(encoded).hexdigest(),
        "names": sorted(snapshot),
    }


@pytest.mark.skipif(
    os.environ.get("ENGINETAILOR_RUN_WALLOSS_FLAT_GRAPH_PROBE") != "1",
    reason="leased-GPU flat graph probe is explicit and runs only after Phase A",
)
def test_gpu_flat_outer_graph_capture_freshness_and_lifetime() -> None:
    if not torch.cuda.is_available():
        pytest.fail("ENGINETAILOR_RUN_WALLOSS_FLAT_GRAPH_PROBE=1 requires the leased SM100")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "2"
    assert torch.cuda.get_device_capability() == EXPECTED_CUDA_CAPABILITY

    from enginetailor.models.walloss.loader import load_walloss, make_seeded_inputs
    from enginetailor.models.walloss.model import configure_runtime, reset_rngs
    from enginetailor.ops.walloss_rmsnorm import fused_action_rmsnorms
    from enginetailor.models.walloss.runtime import _prepare_context
    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )

    configure_runtime()
    bundle = load_walloss()
    model = bundle.adapter._model
    fixed_inputs = make_seeded_inputs(bundle)

    def fresh_context(rng_seed: int) -> dict[str, Any]:
        reset_rngs(rng_seed)
        result = _prepare_context(
            model,
            fixed_inputs.model_inputs,
            action_horizon=bundle.action_horizon,
            action_dim=bundle.action_dim,
            num_flow_steps=bundle.num_flow_steps,
        )
        assert tuple(result["input_ids"].shape) == (1, EXPECTED_FULL_SEQUENCE)
        assert int(result["prefix_length"]) == EXPECTED_PREFIX_LENGTH
        return result

    rows: list[dict[str, Any]] = []
    candidate_outputs: list[torch.Tensor] = []
    pointer_snapshots: list[dict[str, int]] = []
    metadata_versions: list[dict[str, int]] = []
    graph_states: list[dict[str, Any]] = []
    with torch.no_grad(), fused_action_rmsnorms(model):
        for replay_index, rng_seed in enumerate((0, 1), start=1):
            reference_ctx = fresh_context(rng_seed)
            reference_trajectory, _attention_maps = model._execute_flow_action(
                reference_ctx
            )
            reference = reference_trajectory[-1].detach().clone()
            del reference_trajectory, _attention_maps

            candidate_ctx = fresh_context(rng_seed)
            entry_object = candidate_ctx["noisy_action"]
            entry_contents = entry_object.detach().clone()
            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            candidate = execute_fixed_index_flat_outer_action(
                model,
                candidate_ctx,
            )
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - started) * 1000.0
            peak_allocated = torch.cuda.max_memory_allocated()

            executor = model._enginetailor_flat_outer_executor
            graph_state = executor.graph_state()
            assert graph_state["graph_object_count"] == 1
            assert graph_state["capture_count"] == 1
            assert graph_state["replay_count"] == replay_index
            assert graph_state["refresh_count"] == replay_index
            assert graph_state["uses_nested_graphs"] is False
            assert graph_state["captured_flow_updates"] == 10
            assert candidate_ctx["noisy_action"] is entry_object
            assert torch.equal(candidate_ctx["noisy_action"], entry_contents)
            torch.testing.assert_close(
                candidate,
                reference,
                rtol=0.0,
                atol=0.0,
            )

            snapshot = executor._pointer_snapshot(include_output=True)
            executor._assert_static_pointers()
            observed_versions = executor._materialized_version_snapshot()
            executor._assert_materialized_metadata(stage="probe replay")
            assert observed_versions == executor._materialized_versions
            pointer_snapshots.append(snapshot)
            metadata_versions.append(observed_versions)
            graph_states.append(graph_state)
            candidate_outputs.append(candidate.detach().clone())
            rows.append(
                {
                    "rng_seed": rng_seed,
                    "replay_index": replay_index,
                    "wall_ms": wall_ms,
                    "allocated_before_bytes": allocated_before,
                    "peak_allocated_bytes": peak_allocated,
                    "peak_increment_bytes": peak_allocated - allocated_before,
                    "reference_candidate_exact": torch.equal(candidate, reference),
                    "reference_candidate_max_abs": (
                        candidate.float() - reference.float()
                    )
                    .abs()
                    .max()
                    .item(),
                    "noisy_action_identity_restored": (
                        candidate_ctx["noisy_action"] is entry_object
                    ),
                    "noisy_action_content_restored": torch.equal(
                        candidate_ctx["noisy_action"],
                        entry_contents,
                    ),
                    "graph_state": graph_state,
                    "pointer_census": _pointer_census(snapshot),
                    "metadata_versions": observed_versions,
                }
            )

    assert pointer_snapshots[0] == pointer_snapshots[1]
    assert metadata_versions[0] == metadata_versions[1]
    assert not torch.equal(candidate_outputs[0], candidate_outputs[1])
    output_max_abs = (
        (candidate_outputs[0].float() - candidate_outputs[1].float()).abs().max().item()
    )

    evidence = {
        "status": "PASS",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sequence_length": EXPECTED_FULL_SEQUENCE,
        "prefix_length": EXPECTED_PREFIX_LENGTH,
        "flow_rng_seeds": [0, 1],
        "candidate_outputs_differ": True,
        "candidate_output_max_abs": output_max_abs,
        "pointer_snapshots_stable": True,
        "metadata_versions_stable": True,
        "graph_states": graph_states,
        "rows": rows,
    }
    output_path = Path(
        os.environ.get(
            "ENGINETAILOR_WALLOSS_FLAT_GRAPH_PROBE_JSON",
            ROOT / "runs" / "walloss05-sm100-flat-outer-graph-r7" / "graph_probe.json",
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "GRAPH_PROBE_PASS "
        f"capture_wall_ms={rows[0]['wall_ms']:.6f} "
        f"replay2_wall_ms={rows[1]['wall_ms']:.6f} "
        f"peak_capture_bytes={rows[0]['peak_allocated_bytes']} "
        f"peak_capture_increment_bytes={rows[0]['peak_increment_bytes']} "
        f"pointer_count={rows[0]['pointer_census']['count']} "
        f"pointer_digest={rows[0]['pointer_census']['digest']} "
        f"noise_output_max_abs={output_max_abs:.9e} "
        f"json={output_path}"
    )
