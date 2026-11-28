from __future__ import annotations

import torch

import pytest

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import (
    _fixed_attention_forward,
    _fixed_permute,
    _fixed_unpermute,
    build_action_indices,
    build_expert_index_layout,
)
from vendor.walloss_fixed_index import layout_glue


def _postfix_experts():
    mask = torch.ones((1, 32), dtype=torch.bool)
    return build_expert_index_layout(mask, build_action_indices(mask))


def test_layout_glue_identity_contract_and_kill_switch(monkeypatch) -> None:
    experts = _postfix_experts()

    monkeypatch.setenv(layout_glue.ENV, "1")
    assert layout_glue.is_single_expert_identity(experts, 32)

    monkeypatch.setenv(layout_glue.ENV, "0")
    assert not layout_glue.is_single_expert_identity(experts, 32)


def test_layout_glue_returns_alias_only_for_certified_identity(monkeypatch) -> None:
    monkeypatch.setenv(layout_glue.ENV, "1")
    experts = _postfix_experts()
    tokens = torch.randn((32, 17))

    permuted = _fixed_permute(tokens, experts)
    restored = _fixed_unpermute(permuted, experts)
    assert permuted is tokens
    assert restored is tokens

    mixed_mask = torch.zeros((1, 40), dtype=torch.bool)
    mixed_mask[:, 5:37] = True
    mixed = build_expert_index_layout(
        mixed_mask,
        build_action_indices(mixed_mask),
    )
    mixed_tokens = torch.randn((40, 17))
    mixed_permuted = _fixed_permute(mixed_tokens, mixed)
    assert mixed_permuted is not mixed_tokens
    assert torch.equal(_fixed_unpermute(mixed_permuted, mixed), mixed_tokens)


class _PrefixCache:
    def __init__(self) -> None:
        self.key_cache = [
            torch.randn((1, 1, 3, 4), dtype=torch.float32) for _ in range(36)
        ]
        self.value_cache = [
            torch.randn((1, 1, 3, 4), dtype=torch.float32) for _ in range(36)
        ]


class _Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_heads = 2
        self.num_key_value_heads = 1
        self.num_key_value_groups = 2
        self.head_dim = 4
        self.layer_idx = 0
        self.qkv_proj_experts = torch.nn.ModuleList(
            [torch.nn.Linear(8, 16), torch.nn.Linear(8, 16)]
        )
        self.o_proj_experts = torch.nn.ModuleList(
            [torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)]
        )

    @staticmethod
    def _apply_rotary_pos_embed(query, key, cos, sin, unsqueeze_dim=2):
        del cos, sin, unsqueeze_dim
        return query.contiguous(), key.contiguous()


def test_single_expert_attention_matches_generic_bitwise(monkeypatch) -> None:
    torch.manual_seed(0)
    attention = _Attention().eval()
    hidden = torch.randn((32, 8), dtype=torch.float32)
    experts = _postfix_experts()
    attention_mask = torch.ones((1, 32, 35), dtype=torch.bool)
    position_embeddings = (torch.empty(0), torch.empty(0))
    prefix = _PrefixCache()

    monkeypatch.setenv("ENGINETAILOR_WALLOSS_NATIVE_GQA", "0")
    monkeypatch.setenv(layout_glue.ENV, "0")
    expected = _fixed_attention_forward(
        attention,
        hidden,
        attention_mask=attention_mask,
        position_embeddings=position_embeddings,
        prefix_cache=prefix,
        cache_position=torch.arange(3, 35),
        experts=experts,
    )

    monkeypatch.setenv(layout_glue.ENV, "1")
    observed = _fixed_attention_forward(
        attention,
        hidden,
        attention_mask=attention_mask,
        position_embeddings=position_embeddings,
        prefix_cache=prefix,
        cache_position=torch.arange(3, 35),
        experts=experts,
    )
    assert torch.equal(observed, expected)
