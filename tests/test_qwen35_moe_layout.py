"""CPU checks for native MoE ownership and existing graph consumers."""

import torch
import pytest

from enginetailor.models.qwen35 import model_moe, state_moe
from enginetailor.models.qwen35.graph_decode_moe import Qwen35StateSnapshot, state_sha256


def test_public_state_and_weight_imports_are_identical():
    assert model_moe.Qwen35State is state_moe.Qwen35State
    assert model_moe.Qwen35Weights is state_moe.Qwen35Weights
    tensors = {"embedding": torch.ones(2, 3)}
    weights = model_moe.Qwen35Weights(tensors, (), 24)
    assert weights.tensors is tensors
    assert weights.experts == ()
    assert weights.loaded_nbytes == 24


def test_native_layout_without_allocating_full_model_buffers():
    state = state_moe.Qwen35State(2, 17, device="meta")
    assert state.k.shape == state.v.shape == (12, 2, 17, 2, 256)
    assert state.conv.shape == (36, 2, 12288, 4)
    assert state.recurrent.shape == (36, 2, 64, 128, 128)
    assert all(t.dtype == torch.bfloat16 for t in (state.k, state.v, state.conv, state.recurrent))
    state.length = 15
    state.assert_room(2)
    with pytest.raises(ValueError, match="state overflow: 15\\+3>17"):
        state.assert_room(3)
    state.reset()
    assert state.length == 0


def _small_state():
    # Exercise unchanged snapshot consumers with small CPU buffers, avoiding
    # the fixed 122B model's full-size recurrent-state allocation.
    state = object.__new__(state_moe.Qwen35State)
    state.batch_size, state.max_context, state.length = 1, 5, 2
    state.device = torch.device("cpu")
    state.k = torch.arange(20, dtype=torch.bfloat16).reshape(1, 1, 5, 2, 2)
    state.v = state.k.clone() + 1
    state.conv = torch.ones(1, 1, 2, 4, dtype=torch.bfloat16)
    state.recurrent = torch.ones(1, 1, 2, 2, 2, dtype=torch.bfloat16)
    return state


def test_reset_preserves_addresses_and_snapshot_restores_populated_state():
    state = _small_state()
    buffers = (state.k, state.v, state.conv, state.recurrent)
    pointers = [t.data_ptr() for t in buffers]
    snapshot = Qwen35StateSnapshot.capture(state)
    digest = state_sha256(state)
    original_k = state.k.clone()
    state.reset()
    assert state.length == 0
    assert torch.equal(state.k, original_k)  # KV outside live length is retained.
    assert torch.count_nonzero(state.conv) == torch.count_nonzero(state.recurrent) == 0
    state.k.fill_(-1)
    state.v.fill_(-1)
    snapshot.restore(state)
    assert state.length == 2
    assert state_sha256(state) == digest
    assert [t.data_ptr() for t in buffers] == pointers
    assert torch.all(state.k[:, :, 2:] == -1)  # Restore touches only populated KV.


def test_requests_do_not_share_mutable_buffers():
    first, second = _small_state(), _small_state()
    first.reset()
    assert second.length == 2
    assert torch.all(second.conv == 1)
    assert first.conv.data_ptr() != second.conv.data_ptr()
