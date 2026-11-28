"""One engine, one active standalone request, one authoritative cache length."""

from __future__ import annotations

import importlib
import threading
import weakref
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from enginetailor.kv_cache import KVCache
from enginetailor.sequence import RequestState
from enginetailor.sequence import cache_signature as _signature

from . import forward
from .weights import PreparedWeights


@dataclass(frozen=True)
class Binding:
    norm: str = "torch_fused"
    prefill_rope: bool = False
    source_swiglu: bool = False
    decode_graph: bool = False
    last_logits: bool = True
    graph_warmup: int = 3

    def __post_init__(self):
        if self.norm not in ("reference", "torch_fused", "flashinfer"):
            raise ValueError("unknown norm implementation")
        for name in ("prefill_rope", "source_swiglu", "decode_graph", "last_logits"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if type(self.graph_warmup) is not int or self.graph_warmup < 0:
            raise ValueError("graph_warmup must be a nonnegative integer")


class LlamaB1:
    def __init__(self, weights: PreparedWeights, binding: Binding = Binding()):
        self._weights, self._binding = weights, binding
        self._active = None
        self._call_lock = threading.Lock()
        self._norm = None
        self._rope = None
        self._dg = None
        self._permuted = None
        self._scratch = None
        self._shapes = {}
        self._probe_activation = None
        if binding.norm == "flashinfer" or binding.prefill_rope:
            fi = importlib.import_module("flashinfer")
            if weights.device.type != "cuda":
                raise ValueError("FlashInfer target bindings require CUDA")
            if binding.norm == "flashinfer":
                self._norm = fi.norm.rmsnorm
            if binding.prefill_rope:
                self._rope = fi.rope.apply_rope_with_cos_sin_cache
        if binding.source_swiglu:
            if (
                weights.device.type != "cuda"
                or 2 * weights.dims.intermediate_size not in (19456, 28672)
            ):
                raise ValueError(
                    "source SwiGLU requires CUDA and a compiled intermediate width"
                )
            # Already-installed extension only: no silent downloads/builds or
            # per-forward environment reads through dg_swiglu.load().
            self._dg = importlib.import_module("deep_gemm_enginetailor").bf16_gemm_nt
            fi = importlib.import_module("flashinfer.activation")
            self._probe_activation = fi.silu_and_mul
        if binding.decode_graph and weights.device.type != "cuda":
            raise ValueError("CUDA graph binding requires CUDA weights")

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
        eps = self.weights.dims.eps
        if self._norm is not None:
            return self._norm(x.reshape(-1, x.shape[-1]), weight, eps).reshape(x.shape)
        if self.binding.norm == "torch_fused":
            return F.rms_norm(x, (x.shape[-1],), weight, eps)
        fp = x.float()
        return (
            fp * torch.rsqrt(fp.pow(2).mean(dim=-1, keepdim=True) + eps) * weight
        ).to(x.dtype)

    def prepare_rope(self, cos, sin):
        if self._rope is None:
            return None
        half = self.weights.dims.head_dim // 2
        return (
            torch.arange(cos.shape[0], device=cos.device, dtype=torch.int64),
            torch.cat(
                (cos[:, :half].float(), sin[:, :half].float()), dim=-1
            ).contiguous(),
        )

    def rope(self, q, k, cos, sin, prepared):
        if self._rope is None:
            return forward.rotate(q, cos, sin), forward.rotate(k, cos, sin)
        pos, cache = prepared
        t, nh, d = q.shape
        nkv = k.shape[1]
        q, k = self._rope(
            pos,
            q.reshape(t, nh * d).contiguous(),
            k.reshape(t, nkv * d).contiguous(),
            d,
            cache,
            is_neox=True,
        )
        return q.view(t, nh, d), k.view(t, nkv, d)

    def _fused_mlp(self, x, weight):
        m, width = x.shape[0], weight.shape[0]
        intermediate = width // 2
        out = self._scratch[:m]
        self._dg(
            x, weight, out.as_strided((m, width), (intermediate, 1)), compiled_dims="n"
        )
        return out

    def mlp(self, layer, x):
        t = x.shape[0]
        if self._dg is not None and t >= 2048:
            if self._permuted is None:
                # Same 256-row tile packing as the accepted DeepGEMM kernel.
                self._permuted = tuple(
                    torch.cat(
                        [
                            g.reshape(-1, 128, g.shape[1]),
                            u.reshape(-1, 128, u.shape[1]),
                        ],
                        dim=1,
                    )
                    .reshape_as(w)
                    .contiguous()
                    for w in self.weights.gate_up
                    for g, u in [w.chunk(2, dim=0)]
                )
            dim = self.weights.dims.intermediate_size
            if self._scratch is None or self._scratch.shape[0] < t + 1:
                self._scratch = torch.empty(
                    (t + 1, dim), device=x.device, dtype=x.dtype
                )
            if t not in self._shapes:
                probe = torch.zeros(
                    (t, self.weights.dims.hidden_size), device=x.device, dtype=x.dtype
                ).normal_(0, 0.02)
                try:
                    got = self._fused_mlp(probe, self._permuted[0]).float()
                    want = self._probe_activation(
                        probe @ self.weights.gate_up[0].T
                    ).float()
                    self._shapes[t] = bool(
                        torch.allclose(got, want, rtol=2e-3, atol=1e-3)
                    )
                except Exception:
                    # The inherited shape-probe fallback is the only allowed
                    # fallback, recorded per shape on this instance.
                    self._shapes[t] = False
            if self._shapes[t]:
                return self._fused_mlp(x, self._permuted[layer])
        gate, up = (x @ self.weights.gate_up[layer].T).chunk(2, dim=-1)
        return F.silu(gate) * up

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

    def _execute(self, ids, state, *, decode=False, key_shift=0):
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
                return forward.eager(self, ids, cache, key_shift=key_shift)
            except Exception:
                state.valid = False
                raise
        finally:
            self._call_lock.release()

    def prefill(self, ids, state):
        if state.cache.len != 0:
            raise ValueError("prefill requires an empty request")
        return self._execute(ids, state)

    def extend(self, ids, state, *, key_shift=0):
        return self._execute(ids, state, key_shift=key_shift)

    def decode(self, token, state):
        if token.numel() != 1 or state.cache.len == 0:
            raise ValueError("decode requires one token and a nonempty prefix")
        return self._execute(token, state, decode=True)
