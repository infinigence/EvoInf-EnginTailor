"""One engine, one active standalone request, one authoritative cache length."""

from __future__ import annotations

import importlib
import threading
import weakref
from dataclasses import dataclass

import torch

from enginetailor.kv_cache import KVCache
from enginetailor.sequence import RequestState
from enginetailor.sequence import cache_signature as _signature

from . import forward
from .weights import PreparedWeights


@dataclass(frozen=True)
class Binding:
    norm: str = "reference"
    rope: str = "reference"
    qk: str = "separate"
    prefill_mlp: str = "torch"
    decode_mlp: str = "torch"
    prefill_qk_store: bool = False
    decode_graph: bool = False
    graph_warmup: int = 3

    def __post_init__(self):
        choices = {
            "norm": ("reference", "torch_fused", "flashinfer"),
            "rope": ("reference", "flashinfer"),
            "qk": ("separate", "sgl-fused"),
            "prefill_mlp": (
                "torch",
                "flashinfer-swiglu",
                "sgl-swiglu",
                "native-swiglu",
            ),
            "decode_mlp": ("torch", "flashinfer-swiglu", "sgl-swiglu", "native-swiglu"),
        }
        for name, supported in choices.items():
            if getattr(self, name) not in supported:
                raise ValueError(f"unsupported {name} binding")
        if self.qk == "sgl-fused" and self.rope != "flashinfer":
            raise ValueError("fused decode QK requires FlashInfer RoPE")
        for name in ("prefill_qk_store", "decode_graph"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if type(self.graph_warmup) is not int or self.graph_warmup < 0:
            raise ValueError("graph_warmup must be a nonnegative integer")


class Qwen3B1:
    def __init__(self, weights: PreparedWeights, binding: Binding = Binding()):
        self._weights, self._binding = weights, binding
        self._active = None
        self._call_lock = threading.Lock()
        from enginetailor.backends import mlp, norm, rope

        self._norm = norm.get(binding.norm)
        self._rope = rope.get(binding.rope)
        self._prefill_mlp = mlp.get(binding.prefill_mlp)
        self._decode_mlp = mlp.get(binding.decode_mlp)
        self._fused_add = None
        self._fused_qk = None
        self._qk_store = None
        self._rope_cache = None
        needs_cuda = (
            binding.norm == "flashinfer"
            or binding.rope == "flashinfer"
            or binding.qk == "sgl-fused"
            or binding.prefill_qk_store
            or binding.decode_graph
            or binding.prefill_mlp != "torch"
            or binding.decode_mlp != "torch"
        )
        if needs_cuda and weights.device.type != "cuda":
            raise ValueError("selected fused binding requires CUDA weights")
        if binding.norm == "flashinfer":
            self._fused_add = importlib.import_module(
                "flashinfer"
            ).norm.fused_add_rmsnorm
        if binding.qk == "sgl-fused":
            self._fused_qk = importlib.import_module("sgl_kernel").fused_qk_norm_rope
        if binding.prefill_qk_store:
            module = importlib.import_module(
                "enginetailor.backends.sgl_fused_qknorm_rope_store"
            )
            self._qk_store = module.apply_qknorm_rope_store

    @property
    def weights(self):
        return self._weights

    @property
    def binding(self):
        return self._binding

    @classmethod
    def load(cls, snapshot, *, binding, device="cuda"):
        from enginetailor.checkpoint import load_safetensors_checkpoint

        cfg, raw = load_safetensors_checkpoint(
            snapshot, device=device, dtype=torch.bfloat16
        )
        return cls(PreparedWeights.prepare(cfg, raw), binding)

    def norm(self, x, weight):
        return self._norm(x, weight, self.weights.dims.eps)

    def add_norm(self, delta, residual, weight):
        if self._fused_add is not None:
            self._fused_add(delta, residual, weight, self.weights.dims.eps)
            return delta, residual
        # Existing torch_fused choice also uses the reference add+norm path.
        from enginetailor.backends.norm import reference

        residual = residual + delta
        return reference(residual, weight, self.weights.dims.eps), residual

    def rope_cache(self, length):
        if self._rope_cache is None or self._rope_cache.shape[0] < length:
            pos = torch.arange(length, device=self.weights.device)
            f = pos[:, None].float() * self.weights.inv_freq[None, :]
            self._rope_cache = torch.cat((f.cos(), f.sin()), dim=-1).contiguous()
        return self._rope_cache

    def _validate_cache(self, cache):
        d = self.weights.dims
        if len(cache.k) != d.n_layers or len(cache.v) != d.n_layers:
            raise ValueError("cache layer count mismatch")
        capacity = cache.k[0].shape[0]
        for t in (*cache.k, *cache.v):
            if (
                t.shape != (capacity, d.n_kv, d.head_dim)
                or not t.is_contiguous()
                or t.dtype != self.weights.dtype
                or t.device != self.weights.device
            ):
                raise ValueError("cache layout/device/dtype mismatch")
        if type(cache.len) is not int or not 0 <= cache.len <= capacity:
            raise ValueError("invalid cache length")

    def new_request(self, capacity):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if (
            self._active is not None
            and self._active() is not None
            and not self._active().closed
        ):
            raise RuntimeError("close the active request before opening another")
        d = self.weights.dims
        state = RequestState(
            self,
            KVCache(
                d.n_layers,
                capacity,
                d.n_kv,
                d.head_dim,
                self.weights.device,
                self.weights.dtype,
            ),
        )
        self._active = weakref.ref(state)
        return state

    def borrow_request(self, cache):
        """Legacy adapter only: caller owns cache, calls remain serialized."""
        self._validate_cache(cache)
        return RequestState(self, cache, borrowed=True)

    def validate_ids(self, ids):
        if (
            not torch.is_tensor(ids)
            or ids.ndim != 1
            or ids.numel() == 0
            or ids.dtype != torch.long
            or ids.device != self.weights.device
        ):
            raise ValueError(
                "ids must be a nonempty 1D int64 tensor on the engine device"
            )
        # Avoid a host synchronization in each GPU decode. Public generation
        # validates user prompt before launch; embedding performs device bounds
        # checking for supplied device tokens.
        if ids.device.type == "cpu" and (
            bool((ids < 0).any()) or bool((ids >= self.weights.dims.vocab_size).any())
        ):
            raise ValueError("token outside vocabulary")

    def _check(self, ids, state):
        if state._engine() is not self or state.closed or not state.valid:
            raise RuntimeError(
                "request is closed, invalid or belongs to another engine"
            )
        if (
            state.stream is not None
            and torch.cuda.current_stream(self.weights.device) != state.stream
        ):
            raise RuntimeError("request calls must use their original CUDA stream")
        cache = state.cache
        if _signature(cache) != state.signature:
            state.valid = False
            raise RuntimeError("cache storage changed; request invalidated")
        if type(cache.len) is not int or not 0 <= cache.len <= state.capacity:
            state.valid = False
            raise RuntimeError("invalid cache length")
        self.validate_ids(ids)
        if cache.len + ids.numel() > state.capacity:
            raise ValueError("request capacity exceeded")
        return cache

    @torch.inference_mode()
    def _execute(self, ids, state, *, decode=False):
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError("concurrent calls on one engine are unsupported")
        try:
            cache = self._check(ids, state)
            try:
                if decode and self.binding.decode_graph:
                    if state.graph is None:
                        from enginetailor.backends.decode_graph import DecodeGraph

                        for k, v in zip(cache.k, cache.v):
                            k[cache.len :].zero_()
                            v[cache.len :].zero_()
                        token = torch.empty(
                            1, device=self.weights.device, dtype=torch.long
                        )
                        idx = torch.empty_like(token)
                        key_pos = torch.arange(
                            state.capacity, device=self.weights.device
                        )
                        k, v = tuple(cache.k), tuple(cache.v)
                        graph = DecodeGraph(
                            lambda: forward.static(self, token, idx, k, v, key_pos),
                            input_id=token,
                            position=idx,
                            capacity=state.capacity,
                            warmup=self.binding.graph_warmup,
                        )
                        state.graph = graph
                        graph.capture(
                            ids, position=cache.len, warmup_position=state.capacity - 1
                        )
                    logits = state.graph.replay(ids, position=cache.len)
                    cache.advance(1)
                    return logits
                if state.graph is not None:
                    state.graph.close()
                    state.graph = None
                if decode:
                    for k, v in zip(cache.k, cache.v):
                        k[cache.len :].zero_()
                        v[cache.len :].zero_()
                    idx = torch.tensor([cache.len], device=self.weights.device)
                    out = forward.static(
                        self,
                        ids,
                        idx,
                        cache.k,
                        cache.v,
                        torch.arange(state.capacity, device=self.weights.device),
                    )
                    cache.advance(1)
                    return out
                return forward.prefill(self, ids, cache)
            except Exception:
                state.valid = False
                raise
        finally:
            self._call_lock.release()

    def prefill(self, ids, state):
        if state.cache.len != 0:
            raise ValueError("prefill requires an empty request")
        return self._execute(ids, state)

    def extend(self, ids, state):
        return self._execute(ids, state)

    def decode(self, token, state):
        if token.numel() != 1 or state.cache.len == 0:
            raise ValueError("decode requires one token and a nonempty prefix")
        return self._execute(token, state, decode=True)
