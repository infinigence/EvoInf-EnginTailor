"""Legacy candidate calls into the standalone target, never the reverse.

Trusted gates retain their externally owned KVCache and mutable legacy A/B
options. This boundary resolves those options into an immutable target binding;
the target forward reads no process-global selectors. One cache owns one weak
borrowed state. Batching remains the existing serial eager fallback.
"""

from __future__ import annotations

import os
from types import MappingProxyType

from .sm103_bf16_b1 import Binding, LlamaB1, PreparedWeights
from .sm103_bf16_b1.weights import Dimensions

_FALSE = frozenset(("0", "false", "off", "no"))


def _enabled(name, default="1"):
    return os.environ.get(name, default).strip().lower() not in _FALSE


def _binding(model, rows, *, eager=False):
    plan = model.model_plan
    cuda = model.w["model.embed_tokens.weight"].is_cuda
    from enginetailor.backends import dg_swiglu, rope

    rope_requested = (
        plan.prefill_rope_fused if plan is not None else rope.llama_pp_rope_enabled()
    )
    fused_rope = bool(cuda and rope_requested and rope.llama_pp_rope_available())
    graph = bool(
        cuda
        and not eager
        and (
            plan.decode_graph
            if plan is not None
            else os.environ.get("ENGINETAILOR_LLAMA_DECODE", "graph").strip().lower()
            not in (_FALSE | {"eager"})
        )
    )
    previous = getattr(model, "_standalone_b1_engine", None)
    # Preserve lazy preparation: short prompts must not initialize the 7-GiB
    # prefill packing. Once enabled, retaining the binding for short calls does
    # not use fusion (the target has the same T>=2048 rule).
    consider_source = rows >= 2048 or (
        previous is not None and previous.binding.source_swiglu
    )
    source = bool(
        consider_source
        and cuda
        and dg_swiglu.enabled()
        and _enabled("ENGINETAILOR_LLAMA_PP_SRC_SWIGLU")
        and dg_swiglu.llama_runtime()
        and dg_swiglu.supports_n(2 * model.intermediate_size)
        and dg_swiglu.available()
    )
    return Binding(
        norm=model.norm_backend,
        prefill_rope=fused_rope,
        source_swiglu=source,
        decode_graph=graph,
        last_logits=(
            plan.prefill_lm_head_slice
            if plan is not None
            else _enabled("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE")
        ),
    )


def _engine(model, binding):
    engine = getattr(model, "_standalone_b1_engine", None)
    if engine is None or engine.binding != binding:
        dims = Dimensions(
            model.n_layers,
            model.n_heads,
            model.n_kv,
            model.head_dim,
            model.hidden_size,
            model.intermediate_size,
            model.vocab_size,
            model.eps,
        )
        # The guard-frozen constructor already owns these prepared tensors.
        # Borrow them read-only instead of repacking or consuming its mapping.
        prepared = PreparedWeights(
            dims,
            MappingProxyType(dict(model.w)),
            tuple(model.qkv_w),
            tuple(model.gate_up_w),
            model.inv_freq,
        )
        engine = LlamaB1(prepared, binding)
        model._standalone_b1_engine = engine
    return engine


def _state(engine, cache):
    state = getattr(cache, "_standalone_llama_state", None)
    if state is not None and state._engine() is not engine:
        state.close()
        state = None
    if state is None:
        # Existing callers own cache lifetime and copy prefixes into it. The
        # borrowed state uses a weak reverse reference, avoiding a GC cycle.
        state = engine.borrow_request(cache)
        cache._standalone_llama_state = state
    return state


def forward(model, input_ids, cache, key_shift=0, *, eager=False):
    binding = _binding(model, input_ids.numel(), eager=eager or key_shift != 0)
    engine = _engine(model, binding)
    if not hasattr(cache, "k") or not hasattr(cache, "v"):
        # Paged serving owns its own storage and request lifecycle. It must
        # never be mistaken for a contiguous standalone request or graphed.
        from enginetailor.runtime.torch_paged_kv import TorchPagedKVCache

        if not isinstance(cache, TorchPagedKVCache) or binding.decode_graph:
            raise TypeError("unsupported cache for this candidate execution path")
        from .sm103_bf16_b1 import forward as target_forward

        if not engine._call_lock.acquire(blocking=False):
            raise RuntimeError("concurrent calls on one engine are unsupported")
        try:
            engine.validate_ids(input_ids)
            return target_forward.eager(engine, input_ids, cache, key_shift=key_shift)
        finally:
            engine._call_lock.release()
    state = _state(engine, cache)
    if (
        binding.decode_graph
        and input_ids.numel() == 1
        and cache.len > 0
        and key_shift == 0
        and not eager
    ):
        return engine.decode(input_ids, state)
    return engine.extend(input_ids, state, key_shift=key_shift)
