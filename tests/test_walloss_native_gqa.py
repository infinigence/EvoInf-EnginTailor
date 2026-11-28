from __future__ import annotations

import inspect

import pytest
import torch

from enginetailor.models.walloss import runtime as walloss_runtime
import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import native_gqa


def _bottom_right_causal(query_length: int, key_length: int) -> torch.Tensor:
    row = torch.arange(query_length).view(1, 1, query_length, 1)
    col = torch.arange(key_length).view(1, 1, 1, key_length)
    return col <= (row + (key_length - query_length))


def test_mask_guard_accepts_full_causal_mask() -> None:
    mask = _bottom_right_causal(638, 638).squeeze(1).to(torch.bfloat16)
    assert native_gqa.mask_is_bottom_right_causal(
        mask,
        query_length=638,
        key_length=638,
    )


def test_mask_guard_accepts_postfix_bottom_right_causal_mask() -> None:
    mask = _bottom_right_causal(32, 638).squeeze(1)
    assert native_gqa.mask_is_bottom_right_causal(
        mask,
        query_length=32,
        key_length=638,
    )


def test_mask_guard_rejects_weakened_mask() -> None:
    mask = _bottom_right_causal(32, 638).squeeze(1)
    mask[..., 0, 606] = False
    assert not native_gqa.mask_is_bottom_right_causal(
        mask,
        query_length=32,
        key_length=638,
    )


def test_named_attention_compositions_are_source_visible_and_isolated() -> None:
    sdpa_source = inspect.getsource(walloss_runtime.fixed_index_capture_sdpa)
    native_source = inspect.getsource(
        walloss_runtime.fixed_index_capture_native_gqa
    )

    assert 'attention_mode="sdpa"' in sdpa_source
    assert 'attention_mode="native_gqa"' in native_source
    assert "os.environ" not in sdpa_source
    assert "os.environ" not in native_source


def test_native_gqa_swiglu_is_default_and_sdpa_remains_explicit_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENGINETAILOR_WALLOSS_VARIANT", raising=False)
    name, implementation = walloss_runtime.select_variant()
    assert name == "fixed_index_capture_native_gqa_swiglu"
    assert implementation is walloss_runtime.fixed_index_capture_native_gqa_swiglu

    rollback_name, rollback = walloss_runtime.select_variant(
        "fixed_index_capture_sdpa"
    )
    assert rollback_name == "fixed_index_capture_sdpa"
    assert rollback is walloss_runtime.fixed_index_capture_sdpa
