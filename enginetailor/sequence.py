"""Shared contiguous-request lifetime and greedy autoregressive generation.

Used by the Llama and Qwen3 single-request targets. The owner supplies immutable
weights, vocabulary size, prefill/decode and request construction; this module
owns no model math, serving scheduler, or backend-selection policy. Graph outputs
are borrowed and the last emitted token may remain outside the committed cache.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import torch


def _signature(cache):
    return tuple(
        (id(t), t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)
        for t in (*cache.k, *cache.v)
    )


class RequestState:
    def __init__(self, engine, cache, *, borrowed=False):
        self._engine = weakref.ref(engine)
        self._cache = weakref.ref(cache) if borrowed else cache
        self.borrowed = borrowed
        self.signature = _signature(cache)
        self.capacity = cache.k[0].shape[0]
        self.graph = None
        self.valid = True
        self.closed = False
        self.stream = (
            torch.cuda.current_stream(engine.weights.device)
            if engine.weights.device.type == "cuda"
            else None
        )

    @property
    def cache(self):
        if self.closed or self._cache is None:
            raise RuntimeError("request cache is closed or no longer alive")
        cache = self._cache() if self.borrowed else self._cache
        if cache is None:
            raise RuntimeError("request cache is closed or no longer alive")
        return cache

    def close(self):
        """Release only after completion; a failed close retains ownership.

        The caller can retry cleanup after a synchronization error, but the
        request is invalid for further execution and still occupies its engine.
        """
        if self.closed:
            return
        try:
            if self.stream is not None:
                self.stream.synchronize()
            if self.graph is not None:
                self.graph.close()
        except BaseException:
            self.valid = False
            raise
        self.graph = None
        self._cache = None
        self.closed = True
        engine = self._engine()
        if (
            engine is not None
            and engine._active is not None
            and engine._active() is self
        ):
            engine._active = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc_value is None:
                raise
            # Keep the execution error primary; cleanup did not complete and
            # the state still retains its cache/graph for an explicit retry.
            exc_value.add_note(f"Request cleanup also failed: {cleanup_error!r}")
        return False


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int, ...]
    committed_tokens: int
    pending_token: int | None
    stopped_on_eos: bool


@torch.inference_mode()
def generate(engine, prompt_ids, *, max_new_tokens, capacity=None, eos_token_ids=()):
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    engine.validate_ids(prompt_ids)
    # One input validation sync, never a new per-step sync beyond greedy output.
    if bool((prompt_ids < 0).any()) or bool(
        (prompt_ids >= engine.weights.dims.vocab_size).any()
    ):
        raise ValueError("prompt token outside vocabulary")
    eos = frozenset(eos_token_ids)
    if any(
        type(t) is not int or not 0 <= t < engine.weights.dims.vocab_size for t in eos
    ):
        raise ValueError("EOS token outside vocabulary")
    required = prompt_ids.numel() + max(0, max_new_tokens - 1)
    if capacity is None:
        capacity = required
    if type(capacity) is not int or capacity < required:
        raise ValueError(
            "capacity cannot hold the prompt and consumed generated tokens"
        )
    if max_new_tokens == 0:
        return Generation((), 0, None, False)
    output = []
    stopped = False
    with engine.new_request(capacity) as state:
        logits = engine.prefill(prompt_ids, state)
        for step in range(max_new_tokens):
            pending = int(logits[-1].argmax().item())
            output.append(pending)
            stopped = pending in eos
            if stopped or step + 1 == max_new_tokens:
                break
            logits = engine.decode(
                torch.tensor([pending], device=prompt_ids.device, dtype=torch.long),
                state,
            )
        committed = state.cache.len
    return Generation(tuple(output), committed, pending, stopped)


cache_signature = _signature

__all__ = ["RequestState", "Generation", "generate", "cache_signature"]
