"""Static-address CUDA-graph rollout for the fixed Qwen3.5-MoE workload.

One graph contains all 128 decode steps.  The greedy token stays on device and
is copied directly into the next step's static input, so replay has no per-step
host synchronization.  The post-prefill state snapshot lives on CPU because a
second B32 32K CUDA state would violate the conservative capacity ledger.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from enginetailor.models.qwen35.model_moe import Qwen35Moe, Qwen35State


def _update_digest(digest, name: str, tensor: torch.Tensor) -> None:
    digest.update(name.encode("utf-8"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(str(tensor.dtype).encode("ascii"))
    array = tensor.contiguous().view(torch.uint8).numpy()
    view = memoryview(array).cast("B")
    chunk = 256 * 2**20
    for offset in range(0, len(view), chunk):
        digest.update(view[offset : offset + chunk])


@dataclass
class Qwen35StateSnapshot:
    """Exact CPU copy of every populated mutable state byte."""

    length: int
    k: torch.Tensor
    v: torch.Tensor
    conv: torch.Tensor
    recurrent: torch.Tensor

    @classmethod
    @torch.inference_mode()
    def capture(cls, state: Qwen35State) -> "Qwen35StateSnapshot":
        if state.length <= 0:
            raise ValueError("synthetic empty state is forbidden")
        return cls(
            state.length,
            state.k[:, :, : state.length].to(device="cpu", copy=True),
            state.v[:, :, : state.length].to(device="cpu", copy=True),
            state.conv.to(device="cpu", copy=True),
            state.recurrent.to(device="cpu", copy=True),
        )

    @torch.inference_mode()
    def restore(self, state: Qwen35State) -> None:
        if state.batch_size != self.k.shape[1] or state.max_context < self.length:
            raise ValueError("snapshot/state shape mismatch")
        state.k[:, :, : self.length].copy_(self.k)
        state.v[:, :, : self.length].copy_(self.v)
        state.conv.copy_(self.conv)
        state.recurrent.copy_(self.recurrent)
        state.length = self.length

    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(str(self.length).encode("ascii"))
        for name, tensor in (
            ("k", self.k),
            ("v", self.v),
            ("conv", self.conv),
            ("recurrent", self.recurrent),
        ):
            for layer in range(tensor.shape[0]):
                _update_digest(digest, f"{name}.{layer}", tensor[layer])
        return digest.hexdigest()


@torch.inference_mode()
def state_sha256(state: Qwen35State) -> str:
    """Hash populated device state a bounded tensor slice at a time."""
    if state.length <= 0:
        raise ValueError("cannot hash empty state")
    digest = hashlib.sha256(str(state.length).encode("ascii"))
    for name, tensor in (
        ("k", state.k[:, :, : state.length]),
        ("v", state.v[:, :, : state.length]),
        ("conv", state.conv),
        ("recurrent", state.recurrent),
    ):
        # Layer-major chunks bound host scratch while hashing every byte.
        for layer in range(tensor.shape[0]):
            _update_digest(digest, f"{name}.{layer}", tensor[layer].cpu())
    return digest.hexdigest()


@torch.inference_mode()
def deterministic_prompt(batch_size: int, context: int, vocab_size: int, device="cuda"):
    """Create distinct, reproducible rows without tokenizer or host feedback."""
    if batch_size not in (1, 16, 32) or context <= 0:
        raise ValueError("supported batches are 1, 16, and 32 with positive context")
    positions = torch.arange(context, dtype=torch.int64, device=device)
    rows = torch.arange(batch_size, dtype=torch.int64, device=device)[:, None]
    # Values avoid special high-ID sentinels and differ at every row's prefix.
    return (17 + positions[None, :] * 104729 + rows * 15485863) % (vocab_size - 1024)


@torch.inference_mode()
def eager_greedy_rollout(
    model: Qwen35Moe,
    state: Qwen35State,
    first_token: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    token = first_token.reshape(state.batch_size, 1)
    outputs = []
    for _ in range(steps):
        logits = model.forward(token, state)
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        outputs.append(token[:, 0])
    return torch.stack(outputs)


class Qwen35GraphDecoder:
    """One replay performs the complete fixed 128-step greedy rollout.

    VERDICT (STAGE-1 REQUIRED): this is the sole B16/B32 decode candidate.
    It is eligible only when the faithful gate proves graph/eager tokens and
    post-32K reset/replay state; no performance claim is attached in Stage 1.
    """

    def __init__(
        self,
        model: Qwen35Moe,
        state: Qwen35State,
        snapshot: Qwen35StateSnapshot,
        *,
        steps: int = 128,
    ):
        if steps != 128:
            raise ValueError("the frozen workload requires exactly 128 decode steps")
        if state.batch_size not in (16, 32):
            raise ValueError("the frozen graph path supports exactly B16 and B32")
        if snapshot.length != 32768:
            raise ValueError("graph capture requires a real post-32768 state")
        if state.max_context < snapshot.length + steps:
            raise ValueError("state has no room for the frozen decode rollout")
        self.model = model
        self.state = state
        self.snapshot = snapshot
        self.steps = steps
        self.base_length = snapshot.length
        self.input_ids = torch.empty(
            (state.batch_size, 1), dtype=torch.int64, device=state.device
        )
        self.output_ids = torch.empty(
            (steps, state.batch_size), dtype=torch.int64, device=state.device
        )
        self.graph: torch.cuda.CUDAGraph | None = None

    def _body(self) -> None:
        token = self.input_ids
        for step in range(self.steps):
            logits = self.model.forward(token, self.state)
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            self.output_ids[step].copy_(token[:, 0])

    @torch.inference_mode()
    def capture(self, first_token: torch.Tensor) -> None:
        """Warm every fixed position, restore, then capture static addresses."""
        self.snapshot.restore(self.state)
        self.input_ids.copy_(first_token.reshape_as(self.input_ids))
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            self._body()
        torch.cuda.current_stream().wait_stream(warm_stream)
        self.snapshot.restore(self.state)
        self.input_ids.copy_(first_token.reshape_as(self.input_ids))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()
        # Capture records the Python-side positions once; every replay writes
        # those same rows, so reset the host counter to the snapshot contract.
        self.state.length = self.base_length
        self.snapshot.restore(self.state)

    @torch.inference_mode()
    def replay(self, first_token: torch.Tensor) -> torch.Tensor:
        if self.graph is None:
            raise RuntimeError("capture() must complete before replay()")
        if self.state.length != self.base_length:
            raise RuntimeError("restore the exact post-prefill state before replay")
        self.input_ids.copy_(first_token.reshape_as(self.input_ids))
        self.graph.replay()
        self.state.length = self.base_length + self.steps
        return self.output_ids

    @torch.inference_mode()
    def restore(self) -> None:
        self.snapshot.restore(self.state)
