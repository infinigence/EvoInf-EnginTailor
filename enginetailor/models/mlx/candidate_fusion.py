"""MLX ``fusion``: explicit-state complete BF16 decoder blocks on Apple M4.

VERDICT (ENABLE: incremental synchronized B1/P512/O128 decode gain)
----------------------------------------------------------------
Against 17ad01c/fusion, five alternating AB/BA blocks have positive gains of
1.500697%, 3.068370%, 4.192200%, 2.095172% and 1.929423%. Median paired gain
is 2.095172%, clearing the prospective 1% ENABLE anchor. Median arm medians
are 19.169270 -> 18.722515 ms/token. Every unchanged bilingual gate arm holds
220/222, Chinese 108/109 and English 112/113. Peak MLX gate allocation is
1,798,520,916 -> 1,798,520,964 bytes; prefill determines that peak.

The installed compiler receives current hidden/full KV/index/table/weight
arrays and returns hidden plus full updated KV. Native allocation/growth and
Python offset publication surround the pure boundary. B1/L1/BF16/native
KVCache/None-mask calls with matching buffers and available capacity select
it; other shapes, masks and cache states use the captured accepted block.
Separate BF16 GEMMs, SwiGLU and ordered norm/RoPE arithmetic remain intact.
The inherited compiled parity seams keep their original instance ownership.

276 boundary/fallback cases and 6,216 real-reference-trajectory layer states
have byte-exact complete hidden/KV outputs. Capacity traces reuse moving
offsets; table growth, input embeddings, request release, independent runners
and exception cleanup are audited. Restoring the dispatch-base fusion file
rolls back this block boundary while retaining the compiled parity seams.
Qualification is scoped to synchronized M4 BF16 decode; existing public-to-
fusion gains are inherited. RESULT.md and runs/m4-decoder-block-compile bind
final committed-source gate/control, frozen-original review and raw samples.
"""

from __future__ import annotations

from typing import Any, Callable

CANDIDATE_VARIANT = "fusion"


def _norm_instances(model: Any) -> list[Any]:
    """The exact RMSNorm instances the accepted-public base patches.

    Mirrors ``MlxRunner._install_builtin_variant`` so this candidate overrides
    the same instances (final norm + per-layer input/post/q/k norms) rather than
    a different set.
    """

    norms = [model.model.norm]
    for layer in model.layers:
        norms.extend(
            (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.self_attn.q_norm,
                layer.self_attn.k_norm,
            )
        )
    return norms


def _rope_instances(model: Any) -> list[Any]:
    """The per-layer RoPE instances the accepted-public base patches."""

    return [layer.self_attn.rope for layer in model.layers]


def _decoder_block_body(heads, kv_heads, dims, norm_eps, scale):
    """Compile a pure decoder block with complete explicit array state.

    VERDICT: ENABLE, 2.095172% median paired synchronized M4 BF16 gain, 5/5
    positive blocks and unchanged 220/222 gate. Native allocation/growth and
    Python offsets remain outside; padded-capacity attention is byte-audited.
    """
    import mlx.core as mx
    from mlx_lm.models.activations import swiglu

    input_eps, q_eps, k_eps, post_eps = norm_eps

    def body(x, keys, values, index, cos, sin, ni, nq, nk, np,
             wq, wk, wv, wo, wg, wu, wd):
        def norm(y, weight, eps):
            f = y.astype(mx.float32)
            variance = mx.mean(mx.square(f), axis=-1, keepdims=True)
            return (f * mx.rsqrt(variance + eps) * weight).astype(y.dtype)

        n = norm(x, ni, input_eps)
        q = norm((n @ wq.T).reshape(1, 1, heads, dims), nq, q_eps)
        k = norm((n @ wk.T).reshape(1, 1, kv_heads, dims), nk, k_eps)
        q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
        v = (n @ wv.T).reshape(1, 1, kv_heads, dims).transpose(0, 2, 1, 3)

        def rotate(y):
            half = mx.concatenate((-y[..., dims // 2:], y[..., :dims // 2]), axis=-1)
            return y * cos + half * sin

        q, k = rotate(q), rotate(k)
        keys = mx.slice_update(keys, k, index, axes=(2,))
        values = mx.slice_update(values, v, index, axes=(2,))
        mask = (mx.arange(keys.shape[2]) <= index[0]).reshape(1, 1, 1, -1)
        y = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale,
                                                mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(1, 1, -1) @ wo.T
        h = x + y
        n = norm(h, np, post_eps)
        return h + swiglu(n @ wg.T, n @ wu.T) @ wd.T, keys, values

    return mx.compile(body)


def _decoder_block_call(compiled, fallback, hidden, kv_heads, dims):
    """Publish returned KV state on the request's native cache instance.

    VERDICT: ENABLE, 2.095172% median paired gain for B1/L1/BF16/None-mask.
    All allocation,
    growth, prefill, absent/alternate caches and masks use the accepted fallback.
    The callable retains no request cache, index or moving table row.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from enginetailor.models.mlx.runner import _cached_table_rope

    def call(self, x, mask=None, cache=None):
        if (x.shape != (1, 1, hidden) or x.dtype != mx.bfloat16
                or mask is not None or type(cache) is not KVCache
                or cache.keys is None or cache.values is None):
            return fallback(self, x, mask, cache)
        offset = cache.offset
        capacity = cache.keys.shape[2]
        if (not 0 <= offset < capacity
                or cache.keys.shape != (1, kv_heads, capacity, dims)
                or cache.values.shape != cache.keys.shape
                or cache.keys.dtype != x.dtype or cache.values.dtype != x.dtype):
            return fallback(self, x, mask, cache)
        a = self.self_attn
        tables = getattr(a.rope, "_enginetailor_rope_tables", None)
        if tables is None or tables[0] != x.dtype or tables[1] < offset + 1:
            _cached_table_rope(a.rope, mx.zeros((1, 1, 1, dims), x.dtype), offset)
            tables = a.rope._enginetailor_rope_tables
        cos = tables[2][:, :, offset:offset + 1, :]
        sin = tables[3][:, :, offset:offset + 1, :]
        y, keys, values = compiled(
            x, cache.keys, cache.values, mx.array([offset], mx.int32), cos, sin,
            self.input_layernorm._enginetailor_norm_weight_fp32,
            a.q_norm._enginetailor_norm_weight_fp32,
            a.k_norm._enginetailor_norm_weight_fp32,
            self.post_attention_layernorm._enginetailor_norm_weight_fp32,
            a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, a.o_proj.weight,
            self.mlp.gate_proj.weight, self.mlp.up_proj.weight,
            self.mlp.down_proj.weight,
        )
        cache.keys, cache.values = keys, values
        cache.offset = offset + 1
        return y

    return call


def install(runner) -> Callable[[], None]:
    """Install compiled parity seams and decoder blocks on owned instances.

    Uses ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass that the runner restores on close (no global class patch --
    ``global_class_patch_allowed`` is False).  The reused calls fully replace the
    base oracle ``__call__`` with the order-preserving compiled form. Decoder
    blocks share pure compiled bodies for identical constants and pass their
    own arrays/weights explicitly. Returns a
    cleanup that drops the per-instance memo caches; the class restores are owned
    by the runner's restore stack.
    """

    from enginetailor.models.mlx.runner import (
        _assert_order_preserving,
        _compiled_table_rope,
        _compiled_weight_rmsnorm,
    )

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("fusion candidate requires a Qwen3 model with layers")

    ropes = _rope_instances(model)
    norms = _norm_instances(model)
    _assert_order_preserving(norms, ropes)

    for rope in ropes:
        runner.install_private_call(rope, _compiled_table_rope, "fusion_rope")
    for norm in norms:
        runner.install_private_call(norm, _compiled_weight_rmsnorm, "fusion_norm")

    import mlx.core as mx

    bodies = {}
    for layer in model.layers:
        a = layer.self_attn
        block_norms = (layer.input_layernorm, a.q_norm, a.k_norm,
                       layer.post_attention_layernorm)
        for norm in block_norms:
            if getattr(norm, "_enginetailor_norm_weight_fp32", None) is None:
                norm._enginetailor_norm_weight_fp32 = norm.weight.astype(mx.float32)
                mx.eval(norm._enginetailor_norm_weight_fp32)
        constants = (a.n_heads, a.n_kv_heads, int(a.rope.dims),
                     tuple(float(n.eps) for n in block_norms), float(a.scale))
        if constants not in bodies:
            bodies[constants] = _decoder_block_body(*constants)
        call = _decoder_block_call(bodies[constants], type(layer).__call__,
                                   layer.hidden_size, a.n_kv_heads, int(a.rope.dims))
        runner.install_private_call(layer, call, "fusion_decoder_block")

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance memo
        # caches so any reused component instance rebuilds them cleanly.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_compiled_norm"):
                delattr(norm, "_enginetailor_compiled_norm")
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")

    return cleanup
