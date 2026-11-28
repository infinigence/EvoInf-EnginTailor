from __future__ import annotations

import inspect
from dataclasses import replace

import pytest
import torch

from enginetailor.models.walloss.runtime import CANDIDATE_VARIANTS, select_variant
import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import (
    ATTENTION_MODE_NATIVE_GQA,
    ATTENTION_MODE_SDPA,
    EXPECTED_EXPERT_WIDTHS,
    PINNED_CONTRACT,
    PINNED_MODEL_REVISION,
    PINNED_WALL_X_REVISION,
    FixedContractError,
    _coerce_attention_triplet,
    _fixed_attention_forward,
    _fixed_permute,
    _fixed_unpermute,
    _postfix_inputs,
    _prepare_post_cache_attention_triplet,
    _repeat_kv_heads,
    build_action_indices,
    build_expert_index_layout,
    build_fixed_index_layout,
    execute_fixed_index_action,
    flat_outer,
    restore_noisy_action_entry,
    save_noisy_action_entry,
    validate_fixed_index_layout,
    validate_pinned_contract,
    validate_time_schedule,
)


def _schedule() -> torch.Tensor:
    return torch.linspace(0.0, 1.0, 11, dtype=torch.float32) * 0.999


def _mask(sequence: int = 40, start: int = 5) -> torch.Tensor:
    mask = torch.zeros((1, sequence), dtype=torch.bool)
    mask[:, start : start + 32] = True
    return mask


def _layout_inputs(
    sequence: int = 40, start: int = 5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = _mask(sequence, start)
    token_types = mask.to(torch.long)
    times = _schedule()
    noisy_action = torch.randn((1, 32, 26), dtype=torch.float32)
    return mask, token_types, times, noisy_action


def _build_layout(
    mask: torch.Tensor,
    token_types: torch.Tensor,
    times: torch.Tensor,
    noisy_action: torch.Tensor,
):
    return build_fixed_index_layout(
        mask,
        token_types,
        times,
        noisy_action,
        model_revision=PINNED_MODEL_REVISION,
        wall_x_revision=PINNED_WALL_X_REVISION,
    )


def test_pinned_wall_x_revision_is_authorized_rot_pos_repair() -> None:
    assert (
        PINNED_WALL_X_REVISION
        == "334c872832e3a10332054b6044b8a7127194f68e"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_revision", "wrong-model"),
        ("wall_x_revision", "wrong-wall-x"),
        ("batch_size", 2),
        ("action_horizon", 31),
        ("action_dim", 25),
        ("flow_steps", 9),
        ("schedule_scale", 1.0),
        ("expert_widths", (2048, 2048)),
    ],
)
def test_pinned_contract_rejects_every_drift(field: str, value: object) -> None:
    with pytest.raises(FixedContractError, match=field):
        validate_pinned_contract(replace(PINNED_CONTRACT, **{field: value}))


def test_contiguous_action_mask_builds_matching_cpu_and_device_indices() -> None:
    mask = _mask(sequence=43, start=7)
    indices = build_action_indices(mask)

    assert indices.mask_shape == (1, 43)
    assert indices.start == 7
    assert indices.stop == 39
    assert indices.action_slice == slice(7, 39)
    assert indices.cpu_indices.device.type == "cpu"
    assert indices.device_indices.device == mask.device
    assert indices.cpu_indices.dtype == torch.long
    assert indices.device_indices.dtype == torch.long
    assert torch.equal(indices.cpu_indices, torch.arange(7, 39))
    assert torch.equal(indices.device_indices.cpu(), indices.cpu_indices)

    # The fixed row gather is structurally equivalent to Wall-X's boolean path.
    hidden = torch.randn((1, 43, 17))
    dynamic = hidden[mask]
    fixed = hidden.reshape(-1, hidden.shape[-1]).index_select(
        0, indices.device_indices
    )
    assert torch.equal(fixed, dynamic)


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (torch.ones((1, 32), dtype=torch.long), "must be bool"),
        (torch.ones(32, dtype=torch.bool), "shape \\[1, sequence\\]"),
        (torch.ones((2, 32), dtype=torch.bool), "shape \\[1, sequence\\]"),
        (torch.ones((1, 31), dtype=torch.bool), "selects 31"),
        (torch.ones((1, 33), dtype=torch.bool), "selects 33"),
    ],
)
def test_action_mask_rejects_dtype_shape_and_count(
    mask: torch.Tensor, message: str
) -> None:
    with pytest.raises(FixedContractError, match=message):
        build_action_indices(mask)


def test_action_mask_rejects_holes_and_noncontiguous_storage() -> None:
    with_hole = _mask()
    with_hole[0, 20] = False
    with_hole[0, 39] = True
    with pytest.raises(FixedContractError, match="one contiguous"):
        build_action_indices(with_hole)

    backing = torch.zeros((40, 2), dtype=torch.bool)
    backing[4:36, 0] = True
    noncontiguous = backing[:, 0].unsqueeze(0)
    assert not noncontiguous.is_contiguous()
    with pytest.raises(FixedContractError, match="contiguous fixed layout"):
        build_action_indices(noncontiguous)


@pytest.mark.parametrize("token_dtype", [torch.bool, torch.long])
def test_two_expert_boundaries_keep_unequal_widths_and_fixed_permutation(
    token_dtype: torch.dtype,
) -> None:
    mask = _mask(sequence=40, start=5)
    action = build_action_indices(mask)
    experts = build_expert_index_layout(mask.to(token_dtype), action)

    assert [(span.start, span.end, span.hidden_width) for span in experts.boundaries] == [
        (0, 8, 2048),
        (8, 40, 1024),
    ]
    assert torch.equal(experts.start_indices, torch.tensor([0, 8]))
    assert torch.equal(experts.end_indices, torch.tensor([8, 40]))
    assert experts.start_indices.device.type == "cpu"
    assert experts.end_indices.device.type == "cpu"

    values = torch.arange(40)
    permuted = values.index_select(0, experts.permutation_indices)
    restored = permuted.index_select(0, experts.inverse_permutation_indices)
    assert torch.equal(restored, values)
    assert torch.equal(
        experts.permutation_indices[:8],
        torch.tensor([0, 1, 2, 3, 4, 37, 38, 39]),
    )


def test_fixed_route_helpers_match_stable_sort_and_restore_exactly() -> None:
    mask = _mask(sequence=40, start=5)
    experts = build_expert_index_layout(mask.to(torch.long), build_action_indices(mask))
    tokens = torch.arange(40 * 3).reshape(40, 3)
    expected = tokens.index_select(
        0, torch.argsort(mask.to(torch.long).reshape(-1), stable=True)
    )

    permuted = _fixed_permute(tokens, experts)
    assert torch.equal(permuted, expected)
    assert torch.equal(_fixed_unpermute(permuted, experts), tokens)


def test_repeat_kv_heads_matches_repeat_interleave() -> None:
    states = torch.arange(2 * 2 * 3 * 4).reshape(2, 2, 3, 4)
    repeated = _repeat_kv_heads(states, 4)

    assert repeated.shape == (2, 8, 3, 4)
    assert torch.equal(repeated, torch.repeat_interleave(states, 4, dim=1))


@pytest.mark.parametrize(
    ("attention_mode", "expected_query_shape", "expected_kv_shape"),
    [
        (ATTENTION_MODE_SDPA, (1, 4, 2, 3), (1, 4, 7, 3)),
        (ATTENTION_MODE_NATIVE_GQA, (1, 2, 4, 3), (1, 7, 2, 3)),
    ],
)
def test_post_cache_triplet_coerces_fp32_prefix_to_projection_bf16(
    attention_mode: str,
    expected_query_shape: tuple[int, ...],
    expected_kv_shape: tuple[int, ...],
) -> None:
    query = torch.randn((1, 2, 4, 3), dtype=torch.bfloat16)
    key = torch.randn((1, 2, 2, 3), dtype=torch.bfloat16)
    value = torch.randn_like(key)
    past_key = torch.randn((1, 2, 5, 3), dtype=torch.float32)
    past_value = torch.randn_like(past_key)

    final_query, final_key, final_value = (
        _prepare_post_cache_attention_triplet(
            query,
            key,
            value,
            past_key,
            past_value,
            target_dtype=torch.bfloat16,
            attention_mode=attention_mode,
            num_key_value_groups=2,
        )
    )

    assert tuple(final_query.shape) == expected_query_shape
    assert tuple(final_key.shape) == expected_kv_shape
    assert tuple(final_value.shape) == expected_kv_shape
    assert {
        final_query.dtype,
        final_key.dtype,
        final_value.dtype,
    } == {torch.bfloat16}


def test_same_dtype_triplet_coercion_preserves_tensor_objects() -> None:
    query = torch.randn((1, 2, 4, 3), dtype=torch.bfloat16)
    key = torch.randn((1, 7, 2, 3), dtype=torch.bfloat16)
    value = torch.randn_like(key)

    observed = _coerce_attention_triplet(
        query,
        key,
        value,
        torch.bfloat16,
    )

    assert all(
        actual is expected
        for actual, expected in zip(observed, (query, key, value))
    )


def test_attention_source_orders_cache_repeat_cast_and_backends() -> None:
    prepare_source = inspect.getsource(_prepare_post_cache_attention_triplet)
    first_cat = prepare_source.index("torch.cat")
    last_cat = prepare_source.rindex("torch.cat")
    repeat = prepare_source.index("_repeat_kv_heads")
    coerce = prepare_source.index("_coerce_attention_triplet")
    assert first_cat < coerce
    assert last_cat < repeat < coerce

    forward_source = inspect.getsource(_fixed_attention_forward)
    prepare = forward_source.index("_prepare_post_cache_attention_triplet")
    native_call = forward_source.index("native_gqa.flash_causal_gqa")
    sdpa_call = forward_source.index("scaled_dot_product_attention")
    assert prepare < native_call
    assert prepare < sdpa_call


def test_explicit_attention_modes_own_distinct_fail_closed_executors() -> None:
    source = inspect.getsource(execute_fixed_index_action)

    assert '"_enginetailor_fixed_index_executor_sdpa"' in source
    assert '"_enginetailor_fixed_index_executor_native_gqa"' in source
    assert "executor.attention_mode != attention_mode" in source


def test_postfix_position_ids_accept_fixed_dense_suffix_view_only() -> None:
    backing = torch.arange(3 * 638).reshape(3, 1, 638)
    position_ids = backing[:, :, -32:]
    assert position_ids.stride() == (638, 638, 1)
    common = (
        torch.zeros((1, 32, 2048)),
        torch.ones((1, 32, 638), dtype=torch.bool),
        torch.ones((1, 32), dtype=torch.long),
        torch.ones((1, 32), dtype=torch.long),
        None,
        None,
        None,
    )

    postfix = _postfix_inputs((position_ids, *common))
    assert postfix.position_ids is position_ids

    non_dense = backing[:, :, -64::2]
    assert non_dense.shape == position_ids.shape
    with pytest.raises(FixedContractError, match="dense last dimension"):
        _postfix_inputs((non_dense, *common))


def test_expert_layout_allows_empty_expert_zero_for_action_only_postfix() -> None:
    mask = torch.ones((1, 32), dtype=torch.bool)
    action = build_action_indices(mask)
    experts = build_expert_index_layout(mask, action)

    assert experts.boundaries[0].token_count == 0
    assert experts.boundaries[1].token_count == 32
    assert torch.equal(experts.start_indices, torch.tensor([0, 0]))
    assert torch.equal(experts.end_indices, torch.tensor([0, 32]))


def test_expert_layout_fails_closed_on_map_shape_values_alignment_and_widths() -> None:
    mask = _mask()
    action = build_action_indices(mask)

    with pytest.raises(FixedContractError, match="bool or int64"):
        build_expert_index_layout(mask.to(torch.int32), action)
    with pytest.raises(FixedContractError, match="does not match"):
        build_expert_index_layout(torch.zeros((1, 41), dtype=torch.long), action)

    invalid_value = mask.to(torch.long)
    invalid_value[0, 0] = 2
    with pytest.raises(FixedContractError, match="only.*0/1"):
        build_expert_index_layout(invalid_value, action)

    shifted = _mask(start=6).to(torch.long)
    with pytest.raises(FixedContractError, match="exactly equal"):
        build_expert_index_layout(shifted, action)

    with pytest.raises(FixedContractError, match="unequal widths"):
        build_expert_index_layout(
            mask.to(torch.long), action, expert_widths=(2048, 2048)
        )


def test_exact_ten_step_schedule_and_rejections() -> None:
    fingerprint = validate_time_schedule(_schedule())
    assert len(fingerprint) == 64

    with pytest.raises(FixedContractError, match="float32"):
        validate_time_schedule(_schedule().to(torch.float64))
    with pytest.raises(FixedContractError, match="\\(11,\\)"):
        validate_time_schedule(_schedule()[:-1])

    drifted = _schedule()
    drifted[5] = torch.nextafter(
        drifted[5], torch.tensor(float("inf"), dtype=drifted.dtype)
    )
    with pytest.raises(FixedContractError, match="exactly match"):
        validate_time_schedule(drifted)

    nonfinite = _schedule()
    nonfinite[3] = float("nan")
    with pytest.raises(FixedContractError, match="finite"):
        validate_time_schedule(nonfinite)


def test_fixed_layout_fingerprint_is_stable_and_validates_future_context() -> None:
    inputs = _layout_inputs()
    layout = _build_layout(*inputs)
    cloned = tuple(tensor.clone() for tensor in inputs)
    same_layout = _build_layout(*cloned)

    assert layout.fingerprint == same_layout.fingerprint
    assert layout.contract.action_shape == (1, 32, 26)
    assert layout.contract.flow_steps == 10
    assert layout.contract.expert_widths == EXPECTED_EXPERT_WIDTHS
    validate_fixed_index_layout(
        layout,
        *cloned,
        model_revision=PINNED_MODEL_REVISION,
        wall_x_revision=PINNED_WALL_X_REVISION,
    )


def test_fixed_layout_rejects_revision_shape_mask_schedule_and_layout_drift() -> None:
    inputs = _layout_inputs()
    layout = _build_layout(*inputs)

    with pytest.raises(FixedContractError, match="model_revision"):
        build_fixed_index_layout(
            *inputs,
            model_revision="wrong",
            wall_x_revision=PINNED_WALL_X_REVISION,
        )

    wrong_noise = torch.zeros((1, 32, 25), dtype=torch.float32)
    with pytest.raises(FixedContractError, match="noisy_action shape"):
        _build_layout(inputs[0], inputs[1], inputs[2], wrong_noise)

    shifted_mask = _mask(start=6)
    shifted_types = shifted_mask.to(torch.long)
    with pytest.raises(FixedContractError, match="fingerprint changed"):
        validate_fixed_index_layout(
            layout,
            shifted_mask,
            shifted_types,
            inputs[2],
            inputs[3],
            model_revision=PINNED_MODEL_REVISION,
            wall_x_revision=PINNED_WALL_X_REVISION,
        )

    changed_schedule = inputs[2].clone()
    changed_schedule[1] = torch.nextafter(
        changed_schedule[1],
        torch.tensor(float("inf"), dtype=changed_schedule.dtype),
    )
    with pytest.raises(FixedContractError, match="exactly match"):
        validate_fixed_index_layout(
            layout,
            inputs[0],
            inputs[1],
            changed_schedule,
            inputs[3],
            model_revision=PINNED_MODEL_REVISION,
            wall_x_revision=PINNED_WALL_X_REVISION,
        )

    # Same logical values in a different storage layout are not silently reused.
    storage = torch.zeros((40, 2), dtype=torch.long)
    storage[5:37, 0] = 1
    noncontiguous_types = storage[:, 0].unsqueeze(0)
    assert not noncontiguous_types.is_contiguous()
    with pytest.raises(FixedContractError, match="contiguous fixed layout"):
        _build_layout(inputs[0], noncontiguous_types, inputs[2], inputs[3])


def test_fixed_layout_detects_mutated_cached_index_tensors() -> None:
    inputs = _layout_inputs()
    layout = _build_layout(*inputs)
    layout.action.device_indices[0] = 1

    with pytest.raises(FixedContractError, match="device action indices were mutated"):
        validate_fixed_index_layout(
            layout,
            *inputs,
            model_revision=PINNED_MODEL_REVISION,
            wall_x_revision=PINNED_WALL_X_REVISION,
        )


def test_noisy_action_restore_recovers_original_reference_and_contents_twice() -> None:
    original = torch.randn((1, 32, 26), dtype=torch.float32)
    expected = original.clone()
    ctx = {"noisy_action": original}
    state = save_noisy_action_entry(ctx)

    original.add_(10)
    captured_final = torch.full_like(original, 99)
    ctx["noisy_action"] = captured_final
    restored = restore_noisy_action_entry(ctx, state)
    assert restored is original
    assert ctx["noisy_action"] is original
    assert torch.equal(original, expected)
    assert torch.equal(captured_final, torch.full_like(captured_final, 99))

    # A second replay cannot seed itself from either the first final state or a
    # rebound context tensor.
    original.mul_(0)
    ctx["noisy_action"] = torch.full_like(original, -7)
    restore_noisy_action_entry(ctx, state)
    assert ctx["noisy_action"] is original
    assert torch.equal(original, expected)


def test_noisy_action_entry_fails_closed_on_missing_shape_dtype_and_bad_state() -> None:
    with pytest.raises(FixedContractError, match="missing"):
        save_noisy_action_entry({})
    with pytest.raises(FixedContractError, match="shape"):
        save_noisy_action_entry(
            {"noisy_action": torch.zeros((1, 31, 26), dtype=torch.float32)}
        )
    with pytest.raises(FixedContractError, match="float32"):
        save_noisy_action_entry(
            {"noisy_action": torch.zeros((1, 32, 26), dtype=torch.float64)}
        )

    original = torch.zeros((1, 32, 26), dtype=torch.float32)
    state = save_noisy_action_entry({"noisy_action": original})
    state.initial_contents.resize_(1)
    with pytest.raises(FixedContractError, match="contents buffer is invalid"):
        restore_noisy_action_entry({"noisy_action": original}, state)


def test_certified_context_guard_distinguishes_static_and_dynamic_tensors() -> None:
    static = torch.zeros((2, 3), dtype=torch.float32)
    static_guard = flat_outer._CertifiedContextGuard("static", static)
    static_guard.assert_live(static)
    static.add_(1)
    with pytest.raises(FixedContractError, match="version"):
        static_guard.assert_live(static)

    dynamic = torch.zeros((2, 3), dtype=torch.float32)
    dynamic_guard = flat_outer._CertifiedContextGuard(
        "dynamic",
        dynamic,
        dynamic=True,
    )
    dynamic_guard.assert_live(dynamic.clone())
    with pytest.raises(FixedContractError, match="descriptor"):
        dynamic_guard.assert_live(torch.zeros((3, 2), dtype=torch.float32))


def test_certified_flat_entry_is_single_use_and_keeps_ordinary_validation() -> None:
    signature = inspect.signature(
        flat_outer.execute_fixed_index_flat_outer_action
    )
    parameter = signature.parameters["certified_admission"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None

    ordinary_source = inspect.getsource(
        flat_outer.execute_fixed_index_flat_outer_action
    )
    assert ordinary_source.index("if certified_admission is not None:") < (
        ordinary_source.index("_validate_model_and_context(model, ctx)")
    )
    assert "build_fixed_index_layout(" in ordinary_source

    certified_source = inspect.getsource(
        flat_outer.FlatOuterActionExecutor.run_certified
    )
    for forbidden in (
        "_validate_model_and_context",
        "build_fixed_index_layout",
        "validate_fixed_index_layout",
        "build_flat_outer_invariant_fingerprints",
        "torch.equal",
        ".cpu(",
        ".item(",
        ".tolist(",
    ):
        assert forbidden not in certified_source
    assert "admission.assert_consumed_for(self, ctx)" in certified_source
    assert "self._replay_outer_graph()" in certified_source
    assert "admission.assert_cached_static_pointers_for(self, ctx)" in (
        certified_source
    )
    assert "_assert_static_pointers" not in certified_source

    authority_source = inspect.getsource(
        flat_outer.FlatOuterCertifiedAuthority._assert_common
    )
    assert "_assert_static_pointers" not in authority_source
    assert "self._assert_cached_static_pointers()" in authority_source
    cached_source = inspect.getsource(
        flat_outer.FlatOuterCertifiedAuthority._assert_cached_static_pointers
    )
    assert "expected_pointer" in cached_source
    assert "_static_ptrs" not in cached_source
    issue_source = inspect.getsource(
        flat_outer.FlatOuterCertifiedAuthority.issue
    )
    assert issue_source.index("claim(self, ctx)") < issue_source.index(
        "self._assert_common(owner, ctx)"
    )


def test_runtime_registry_retains_variants_verdicts_and_qualified_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = {
        "cuda_graph_replay",
        "fixed_index_capture",
        "fixed_index_capture_native_gqa",
        "fixed_index_capture_native_gqa_swiglu",
        "fixed_index_capture_sdpa",
        "fixed_index_flat_outer",
        "fixed_index_flat_outer_vision_graph",
        "fixed_index_flat_outer_vision_graph_prepared",
        "fused_rmsnorm",
        "official_eager",
    }
    assert set(CANDIDATE_VARIANTS) == expected
    for implementation in CANDIDATE_VARIANTS.values():
        assert "VERDICT" in (inspect.getdoc(implementation) or "")

    monkeypatch.delenv("ENGINETAILOR_WALLOSS_VARIANT", raising=False)
    name, implementation = select_variant()
    assert name == "fixed_index_capture_native_gqa_swiglu"
    assert implementation is CANDIDATE_VARIANTS[name]

    monkeypatch.setenv("ENGINETAILOR_WALLOSS_VARIANT", "official_eager")
    assert select_variant()[0] == "official_eager"
    assert select_variant("fused_rmsnorm")[0] == "fused_rmsnorm"
    assert select_variant("fixed_index_capture")[0] == "fixed_index_capture"
    assert (
        select_variant("fixed_index_capture_native_gqa")[0]
        == "fixed_index_capture_native_gqa"
    )
    assert (
        select_variant("fixed_index_capture_native_gqa_swiglu")[0]
        == "fixed_index_capture_native_gqa_swiglu"
    )
    assert (
        select_variant("fixed_index_capture_sdpa")[0]
        == "fixed_index_capture_sdpa"
    )
    assert (
        select_variant("fixed_index_flat_outer")[0]
        == "fixed_index_flat_outer"
    )
    assert (
        select_variant("fixed_index_flat_outer_vision_graph")[0]
        == "fixed_index_flat_outer_vision_graph"
    )
    assert (
        select_variant("fixed_index_flat_outer_vision_graph_prepared")[0]
        == "fixed_index_flat_outer_vision_graph_prepared"
    )
    with pytest.raises(ValueError, match="unknown Wall-OSS candidate"):
        select_variant("not-a-variant")
