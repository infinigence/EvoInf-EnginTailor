"""Selected BF16 norm, RoPE and explicit-state decoder-block computation.

Extracted from the qualified runner and fusion implementation at
4074f5f8d87d813bb56a61de6cd4e2f55eab9f07. Arithmetic and cache dispatch are
unchanged; only same-package helper imports and explanatory text differ.
"""
from __future__ import annotations

from typing import Any, Callable

ROPE_TABLE_ROW_GRANULARITY = 1024
_COMPILED_RMSNORM: dict[float, Callable[..., Any]] = {}
_COMPILED_ROPE: dict[int, Callable[..., Any]] = {}



def _oracle_ordered_rmsnorm(self, x):
    """RMSNorm with the frozen oracle's FP32 weight-multiply boundary."""

    import mlx.core as mx

    x_fp32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
    normed = x_fp32 * mx.rsqrt(variance + self.eps)
    return (normed * self.weight.astype(mx.float32)).astype(x.dtype)


def _oracle_ordered_rope(self, x, offset=0):
    """NeoX RoPE with the frozen oracle's explicit BF16 operation order."""

    import mlx.core as mx

    dims = int(self.dims)
    positions = mx.arange(
        offset, offset + x.shape[-2], dtype=mx.float32
    ) * float(self.scale)
    inv_freq = 1.0 / (
        float(self.base)
        ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
    )
    freqs = positions[:, None] * inv_freq[None, :]
    emb = mx.concatenate((freqs, freqs), axis=-1)
    cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
    sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]
    x_rot = x[..., :dims]
    half = dims // 2
    rotate_half = mx.concatenate(
        (-x_rot[..., half:], x_rot[..., :half]), axis=-1
    )
    rotated = x_rot * cos + rotate_half * sin
    if x.shape[-1] == dims:
        return rotated
    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _cached_weight_rmsnorm(self, x):
    """``_oracle_ordered_rmsnorm`` with the FP32 weight cast hoisted per norm.

    Algebraically identical: the same FP32 reduction and the same multiply
    order on the same values.  Only ``weight.astype(float32)`` moves out of the
    decode step, where it was rebuilt on all 113 norm calls per model call.
    """

    import mlx.core as mx

    weight_fp32 = getattr(self, "_enginetailor_norm_weight_fp32", None)
    if weight_fp32 is None:
        weight_fp32 = self.weight.astype(mx.float32)
        mx.eval(weight_fp32)
        self._enginetailor_norm_weight_fp32 = weight_fp32
    x_fp32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
    normed = x_fp32 * mx.rsqrt(variance + self.eps)
    return (normed * weight_fp32).astype(x.dtype)


def _cached_table_rope(self, x, offset=0):
    """``_oracle_ordered_rope`` with the cos/sin tables memoized per instance.

    Algebraically identical: row ``p`` of the cached table is built by the same
    FP32 ``p * scale`` and inverse-frequency arithmetic the per-call version
    applies to ``arange(offset, offset + L)``, so slicing ``[offset:offset+L]``
    reproduces it value for value.  The tables are grown to a row granularity
    so a decode run rebuilds them at most once per context bucket instead of on
    every one of its 56 rope calls per model call.
    """

    import mlx.core as mx

    dims = int(self.dims)
    end = offset + int(x.shape[-2])
    tables = getattr(self, "_enginetailor_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        rows = -(-end // ROPE_TABLE_ROW_GRANULARITY) * ROPE_TABLE_ROW_GRANULARITY
        positions = mx.arange(0, rows, dtype=mx.float32) * float(self.scale)
        inv_freq = 1.0 / (
            float(self.base)
            ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        )
        freqs = positions[:, None] * inv_freq[None, :]
        emb = mx.concatenate((freqs, freqs), axis=-1)
        cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
        sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]
        mx.eval(cos, sin)
        tables = (x.dtype, rows, cos, sin)
        self._enginetailor_rope_tables = tables
    cos = tables[2][:, :, offset:end, :]
    sin = tables[3][:, :, offset:end, :]
    x_rot = x[..., :dims]
    half = dims // 2
    rotate_half = mx.concatenate(
        (-x_rot[..., half:], x_rot[..., :half]), axis=-1
    )
    rotated = x_rot * cos + rotate_half * sin
    if x.shape[-1] == dims:
        return rotated
    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _compiled_rmsnorm_body(eps: float) -> Callable[..., Any]:
    """``mx.compile`` of the arithmetic of ``_cached_weight_rmsnorm``.

    Same ops in the same order on the same values: the FP32 cast, the FP32
    ``square``/``mean`` reduction, ``rsqrt(variance + eps)``, the FP32 weight
    multiply, and the final cast back to ``x.dtype``.
    """

    compiled = _COMPILED_RMSNORM.get(eps)
    if compiled is None:
        import mlx.core as mx

        def body(x, weight_fp32):
            x_fp32 = x.astype(mx.float32)
            variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
            normed = x_fp32 * mx.rsqrt(variance + eps)
            return (normed * weight_fp32).astype(x.dtype)

        compiled = mx.compile(body)
        _COMPILED_RMSNORM[eps] = compiled
    return compiled


def _compiled_rope_body(dims: int) -> Callable[..., Any]:
    """``mx.compile`` of the rotation of ``_cached_table_rope``.

    The table build, the offset slice, and the ``dims`` tail concatenate stay
    outside: they are host bookkeeping or offset-dependent, and baking a moving
    offset into the trace would retrace every decode step.
    """

    compiled = _COMPILED_ROPE.get(dims)
    if compiled is None:
        import mlx.core as mx

        half = dims // 2

        def body(x, cos, sin):
            x_rot = x[..., :dims]
            rotate_half = mx.concatenate(
                (-x_rot[..., half:], x_rot[..., :half]), axis=-1
            )
            return x_rot * cos + rotate_half * sin

        compiled = mx.compile(body)
        _COMPILED_ROPE[dims] = compiled
    return compiled


def _compiled_weight_rmsnorm(self, x):
    """``_cached_weight_rmsnorm`` with its arithmetic issued as one fused op.

    The memo fill is delegated to ``_cached_weight_rmsnorm`` itself and its
    (never evaluated) result discarded; the populated memo is the point, so no
    host-side seam logic is re-implemented here.
    """

    state = getattr(self, "_enginetailor_compiled_norm", None)
    if state is None:
        if getattr(self, "_enginetailor_norm_weight_fp32", None) is None:
            _cached_weight_rmsnorm(self, x)
        state = (
            self._enginetailor_norm_weight_fp32,
            _compiled_rmsnorm_body(float(self.eps)),
        )
        self._enginetailor_compiled_norm = state
    weight_fp32, compiled = state
    return compiled(x, weight_fp32)


def _compiled_table_rope(self, x, offset=0):
    """``_cached_table_rope`` with its rotation issued as one fused op.

    Same delegation as the norm: ``_cached_table_rope`` owns the table growth
    policy, and only the per-call rotation is issued through the compiled body.
    """

    dims = int(self.dims)
    end = offset + int(x.shape[-2])
    tables = getattr(self, "_enginetailor_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        _cached_table_rope(self, x, offset)
        tables = self._enginetailor_rope_tables
    cos = tables[2][:, :, offset:end, :]
    sin = tables[3][:, :, offset:end, :]
    rotated = _compiled_rope_body(dims)(x, cos, sin)
    if x.shape[-1] == dims:
        return rotated

    import mlx.core as mx

    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _assert_bits_equal(mx, reference, candidate, label: str) -> None:
    if reference.dtype != candidate.dtype or reference.shape != candidate.shape:
        raise RuntimeError(
            f"compile-seams {label}: compiled seam returned "
            f"{candidate.shape}/{candidate.dtype}, runner returned "
            f"{reference.shape}/{reference.dtype}"
        )
    if reference.dtype != mx.bfloat16:
        raise RuntimeError(
            f"compile-seams {label}: expected an official BF16 activation, "
            f"got {reference.dtype}"
        )
    identical = bool(
        mx.all(
            mx.view(reference, mx.uint16) == mx.view(candidate, mx.uint16)
        ).item()
    )
    if not identical:
        raise RuntimeError(
            f"compile-seams {label} is NOT bit-identical to the runner's own "
            "seam; the compiled fusion reordered a cast and would forfeit the "
            "B4 63/64 parity fix"
        )


def _assert_order_preserving(norms: list[Any], ropes: list[Any]) -> None:
    """Prove the compiled seams reproduce the runner's calls bit for bit.

    Runs once at install on the real 1024-wide and 128-wide norm weights and on
    a real RoPE instance, at a decode and a prefill sequence length, against
    ``_cached_weight_rmsnorm`` / ``_cached_table_rope``.  A drift raises instead
    of quietly costing the gate.
    """

    import mlx.core as mx

    def probe(shape: tuple[int, ...]):
        size = 1
        for dim in shape:
            size *= dim
        ramp = mx.arange(size, dtype=mx.float32) / float(size) - 0.5
        return ramp.reshape(shape).astype(mx.bfloat16)

    for norm in (norms[0], norms[-1]):
        width = int(norm.weight.shape[-1])
        for shape in ((1, 1, width), (1, 512, width)):
            x = probe(shape)
            _assert_bits_equal(
                mx,
                _cached_weight_rmsnorm(norm, x),
                _compiled_weight_rmsnorm(norm, x),
                f"rmsnorm{shape}",
            )

    rope = ropes[0]
    dims = int(rope.dims)
    for shape, offset in (((1, 4, 1, dims), 7), ((1, 4, 512, dims), 0)):
        x = probe(shape)
        _assert_bits_equal(
            mx,
            _cached_table_rope(rope, x, offset),
            _compiled_table_rope(rope, x, offset),
            f"rope{shape}@{offset}",
        )


def _norm_instances(model: Any) -> list[Any]:
    """The final norm and input/post-attention/query/key norms of each block."""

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
    """The RoPE instance owned by each decoder block."""

    return [layer.self_attn.rope for layer in model.layers]


def _decoder_block_body(heads, kv_heads, dims, norm_eps, scale):
    """Compile one pure decoder block with complete explicit array state.

    VERDICT: inherited ENABLE, 2.095172% median paired synchronized M4 BF16
    gain, 5/5 positive blocks and unchanged 220/222 gate. The extraction keeps
    allocation/growth and Python offsets outside this exact pure boundary.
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
    """Publish returned KV state on the request-owned native cache.

    Unsupported shapes, masks and cache states use the captured public block.
    No request cache, moving index or table row is retained by the callable.
    VERDICT: inherited ENABLE for B1/L1/BF16/None-mask with native KV capacity;
    all other shapes/states retain the accepted fallback and cache ownership.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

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
    """Install compiled seams and decoder blocks on owned instances.

    Pure compiled bodies share only constants; each call receives its own
    arrays and weights. Cleanup drops memo caches; the runner restores classes.
    VERDICT: retain the qualified fusion selection, compiled parity seams and
    decoder-block boundary (220/222 gate, 2.095172% historical paired gain).
    Standalone packaging admission is separately measured; no new speed claim.
    """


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
