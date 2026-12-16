"""Instance-owned local seams, decode blocks and one-token full forwards.

VERDICT: packed residual/norm is one fixed single-output ownership trial.
The A/B/B release check returned8 active/zero cached bytes for all owners;
real-row outputs matched, and the complete-consumer filter nominated this
composition. Full exact-commit quality and both40-arm stability sets remain
the source-admission authority; the filter alone is not an accepted speedup.
Both BF16 rounds and residual consumers remain. Public is the original rollback;
the immutable dispatch base retains the accepted full-step arithmetic.

VERDICT: experimental full-step compilation on the accepted block path.
The step takes moving positions and full native-capacity KV as array inputs;
native growth/prefill retain the accepted fallback. Some BF16 state rounding
differs, so only the registered gate, frozen-answer review and both complete
counterbalanced exact-source timing sets can admit it. Public is the original
rollback; the immutable dispatch base is the incremental local-seam rollback.
No activation, token or question-dependent values are memoized.

VERDICT: fresh B1 prefill reuses the complete upstream decoder and final norm,
then supplies only the final hidden row to the unchanged untied output head.
The native consumer filter preserved all84 cache arrays and first top1 across
all16 real prompts (three comparisons each). Its timings are exploratory;
exact-commit quality and complete paired admission are recorded in RESULT.md.

VERDICT: M-scoped weight-only int8_g64 decode lane, de-scoped to 36 of 42
gate projections (recipe weight-only-w8-scoped-by-m-metal). Only when a
forward carries one row (decode) does the gate projection read an affine int8
group-64 copy; the BF16 weights remain the prefill (M>1) path, so TTFT is not
traded, and the BF16 originals stay resident because prefill consumes them.
The frozen 1.05x anchor RMS budget, not the97% top-1 rule, set the width: the
full MLP+head lane, the MLP alone and every single full role (up/down/head,
and gate at40 or42 layers) each breach documents-1024; 36 ranked gate layers
score 0.021167 against the 0.021558 budget with 100% confident agreement, and
38 layers pass at0.021409. VERDICT: admitted default-ON (r1, 2026-10-28).
The r0 bench was killed before it wrote a verdict, so r1 redrew the registered
six-cell bench at 987e76bf: 10/10 uncontaminated blocks, TPOT HL gain +2.63%,
one-sided exact Wilcoxon p=0.00098, TTFT no-cell-regression, BENCH ADMIT; the
same tip's gate_ane printed GATE PASS + CONTROL PASS, and the complete-answer
reviews passed. The lane therefore becomes the default decode path, and
ENGINETAILOR_MINICPM_INT8=0 (or off/false/no) restores the BF16 path bit-exactly
as the explicit rollback.

VERDICT: long-offset int8_g64 is a separately scoped decode selection.
Full-prefix layer reversions on the two frozen agent trajectories nominate
33 gate layers: layers0,1,11 stay BF16 at long offsets. The joint selection
preserves both long document token streams and the4K agent token stream;
the8K financial answer is unchanged, with one final post-EOS fragment change.
Independently restorative single-layer effects did not add, and the earlier
layer20 composition lost a document constraint despite repairing finances.
Those are nomination results, not performance admission. The registered
six-cell paired bench, unchanged gate/control and complete6+16 answer reviews
on this exact source decide admission (RESULT.md). Multi-row prefill keeps
the original4096 RoPE envelope; the short-offset gate36 set is unchanged.
INT8=0 restores both the original BF16 selection and4096 execution envelope.
"""
from __future__ import annotations

import os
import time

from .engine import _reference_order_norm, _reference_order_rope

INT8_FLAG = "ENGINETAILOR_MINICPM_INT8"
GROUP_SIZE = 64
BITS = 8
_DISABLED = {"0", "false", "False", "off", "OFF", "no", "NO"}
# Gate projections ordered by measured relative int8 group-64 reconstruction
# error (safetensors, torch CPU; spread 0.00532-0.00563). The spread is nearly
# uniform, so this is a deterministic tie-break; the width is the measured
# admission frontier, not a weight-error optimum.
GATE_BY_ERROR = (36, 34, 0, 3, 33, 35, 37, 1, 38, 4, 2, 32, 39, 7, 10, 31, 8,
                 5, 9, 41, 6, 11, 40, 30, 18, 29, 19, 17, 12, 20, 21, 16, 15,
                 14, 28, 27, 24, 22, 23, 25, 13, 26)
INT8_GATE_LAYERS = frozenset(GATE_BY_ERROR[:36])
# Conditional full-prefix attribution, not reconstruction-error rank: with
# layers0/1 already BF16, reverting11 restores the4K decision with a positive
# 8K margin. It also retains the long document answers that the higher-margin
# layer20 composition lost. This set is fixed by layer
# and position, never by input contents or by generated token values.
INT8_LONG_GATE_LAYERS = INT8_GATE_LAYERS - {0, 1, 11}


def int8_enabled(environ=None):
    """VERDICT: default ON after the r1 admission bench; 0/off is the rollback.

    The registered six-cell bench at 987e76bf returned BENCH ADMIT (TPOT HL
    gain +2.63%, p=0.00098, TTFT no-cell-regression) with GATE PASS + CONTROL
    PASS at the same tip, so the lane is the default decode path. Setting
    ENGINETAILOR_MINICPM_INT8 to 0/false/off/no restores the BF16 path
    bit-exactly. Read once per engine instance.
    """
    value = (os.environ if environ is None else environ).get(INT8_FLAG, "1")
    return str(value).strip() not in _DISABLED


def quantize_weight(mx, weight):
    """One affine int8 group-64 copy of a BF16 projection weight."""
    quantized = mx.quantize(weight, group_size=GROUP_SIZE, bits=BITS)
    return tuple(quantized)


def m_scoped_projection(mx, x, weight, quant, fallback, *, group_size=GROUP_SIZE, bits=BITS):
    """VERDICT: quantized GEMV only at one row per forward; BF16 path otherwise.

    `fallback(x, weight)` is the accepted BF16 projection for every other row
    count, including the fresh-prefill and tapped multi-row paths. The dispatch
    reads the concrete traced shape, never a token-dependent value.
    """
    if quant is not None and x.ndim >= 2 and x.shape[1] == 1:
        return mx.quantized_matmul(x, quant[0], scales=quant[1], biases=quant[2],
                                   transpose=True, group_size=group_size, bits=bits)
    return fallback(x, weight)


def _make_packed_residual_norm(mx, eps):
    """VERDICT: fixed width2048 TG256; no geometry/precision sweep."""
    source = r'''
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        threadgroup float partials[8];
        float values[8];
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            uint column = tid * 8u + i;
            T rounded = static_cast<T>(float(x[column]) + float(delta[column]));
            packed[column] = rounded;
            values[i] = float(rounded);
            float squared = values[i] * values[i];
            total = squared + total;
        }
        total = simd_sum(total);
        if (lane == 0u) partials[group] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            float value = lane < 8u ? partials[lane] : 0.0f;
            float sum = simd_sum(value);
            if (lane == 0u) partials[0] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float variance = partials[0] * 0.00048828125f;
        float inverse_rms = metal::precise::rsqrt(variance + EPSILON);
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            uint column = tid * 8u + i;
            T normalized_round = static_cast<T>(values[i] * inverse_rms);
            packed[2048u + column] = static_cast<T>(float(weight[column]) * float(normalized_round));
        }
    '''.replace('EPSILON', f'{eps:.12g}f')
    native = mx.fast.metal_kernel(
        name='enginetailor_packed_residual_norm_2048_tg256',
        input_names=('x', 'delta', 'weight'), output_names=('packed',),
        source=source, header='#pragma clang fp contract(off)\n', ensure_row_contiguous=True)

    def call(x, delta, weight):
        if x.shape != (1, 1, 2048) or delta.shape != x.shape or weight.shape != (2048,):
            raise ValueError('fixed packed-single-output geometry violated')
        if any(v.dtype != mx.bfloat16 for v in (x, delta, weight)):
            raise ValueError('fixed packed-single-output BF16 contract violated')
        packed, = native(inputs=(x, delta, weight), template=(('T', mx.bfloat16),),
                      grid=(256, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=((2, 1, 2048),), output_dtypes=(x.dtype,))
        return packed[0:1], packed[1:2]
    return call


class LocalSeams:
    """VERDICT: own the bounded full-step trial for one engine instance.

    Tables, pure block functions and private bindings share no request cache.
    Complete-block scope excludes native growth and the Python offset update.
    """

    capacity = 4096
    short_capacity = 4096
    long_capacity = 8448  # 8192 +128 output positions, rounded to native KV step256
    granularity = 1024

    def __init__(self, engine):
        self.mx = engine.mx
        self.capture_hidden_taps = engine.capture_hidden_taps
        self.tables = {}
        self.norms = {}
        self.rotations = {}
        self.restores = []
        self.traces = {"norm": 0, "rotation": 0}
        self.table_builds = 0
        self.blocks = {}
        self.block_hits = 0
        self.block_traces = 0
        self.block_fallbacks = {}
        self.step_hits = 0
        self.step_traces = 0
        self.step_buckets = set()
        self.step_fallbacks = {}
        self.prefill_head_hits = 0
        self.step_first_use_ms = None
        self.step = None
        self.residual_norm = None
        self.int8 = int8_enabled()
        # The OFF path retains the accepted BF16 compiler/table envelope too.
        self.capacity = self.long_capacity if self.int8 else self.short_capacity
        self.quantized = {}
        self.qweights = None
        self.int8_preparation_ms = 0.0
        start = time.perf_counter()
        model = engine.model
        if self.int8:
            self._build_int8(model)
        for layer in model.layers:
            rope = layer.self_attn.rope
            self.table(rope, self.mx.bfloat16, self.capacity)
            self.bind(rope, self.rope_call(rope))
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                self.bind(norm, self.norm_call(norm))
        self.bind(model.model.norm, self.norm_call(model.model.norm))
        for layer in model.layers:
            self.bind(layer, self.block_call(layer))
        try:
            self.bind(model, self.step_call(model))
        except BaseException:
            self.close()
            raise
        self.mx.synchronize()
        self.preparation_ms = 1000 * (time.perf_counter() - start)

    def _build_int8(self, model):
        """Materialize the frozen int8 gate-projection copies once.

        VERDICT: only the 36 ranked gate matrices admitted by the gate budget;
        up/down and the LM head are measured rejects and stay BF16.
        """
        mx = self.mx
        start = time.perf_counter()
        for index, layer in enumerate(model.layers):
            gate = (quantize_weight(mx, layer.mlp.gate_proj.weight)
                    if index in INT8_GATE_LAYERS else None)
            self.quantized[index] = (gate, None, None)
        mx.eval(*[array for layer in self.quantized.values()
                  for quant in layer if quant is not None for array in quant])
        self.int8_preparation_ms = 1000 * (time.perf_counter() - start)

    @property
    def int8_resident_bytes(self):
        """Int8 payload (weights + scales + biases) added on top of the BF16 weights."""
        return sum(array.nbytes for layer in self.quantized.values()
                   for quant in layer if quant is not None for array in quant)

    @property
    def int8_source_bytes(self):
        """The BF16 bytes those copies shadow (the decode traffic they replace)."""
        return sum(layer[0][0].nbytes * 2 for layer in self.quantized.values()
                   if layer[0] is not None)


    def bind(self, instance, call):
        original = type(instance)
        self.restores.append((instance, original))
        instance.__class__ = type("MiniCPMCompiled" + original.__name__,
                                  (original,), {"__call__": call})

    def table(self, rope, dtype, end):
        mx = self.mx
        dims = int(rope.dims)
        key = (float(rope.base), dims, str(dtype))
        value = self.tables.get(key)
        if value is None or value[0] < end:
            rows = min(self.capacity, -(-end // self.granularity) * self.granularity)
            # Identical FP32 construction and BF16 rounding to the frozen helper.
            positions = mx.arange(0, rows, dtype=mx.float32)
            inv_freq = 1.0 / (float(rope.base) **
                              (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
            frequencies = positions[:, None] * inv_freq[None, :]
            angles = mx.concatenate((frequencies, frequencies), axis=-1)
            cos = mx.cos(angles).astype(dtype)[None, None, :, :]
            sin = mx.sin(angles).astype(dtype)[None, None, :, :]
            mx.eval(cos, sin)
            value = (rows, cos, sin)
            self.tables[key] = value
            self.table_builds += 1
        return value

    def norm_call(self, norm):
        mx = self.mx
        eps = float(norm.eps)
        compiled = self.norms.get(eps)
        if compiled is None:
            def body(x, weight):
                self.traces["norm"] += 1
                f = x.astype(mx.float32)
                variance = mx.mean(mx.square(f), axis=-1, keepdims=True)
                normalized = f * mx.rsqrt(variance + eps)
                return weight * normalized.astype(x.dtype)
            compiled = mx.compile(body, shapeless=True)
            self.norms[eps] = compiled

        def call(instance, x):
            if x.dtype != mx.bfloat16 or x.ndim != 3 or x.shape[-1] != 2048:
                return _reference_order_norm(instance, x)
            return compiled(x, instance.weight)
        return call

    def rope_call(self, rope):
        mx = self.mx
        dims = int(rope.dims)
        compiled = self.rotations.get(dims)
        if compiled is None:
            def body(x, cos, sin):
                self.traces["rotation"] += 1
                rotated = mx.concatenate((-x[..., dims // 2:],
                                           x[..., :dims // 2]), axis=-1)
                return x * cos + rotated * sin
            # Static half slices do not support MLX shapeless shape inference.
            # Specialize by input shape; moving positions remain array inputs.
            compiled = mx.compile(body)
            self.rotations[dims] = compiled

        def call(instance, x, offset=0):
            end = offset + x.shape[-2]
            # Extend T1 decode only; long multi-row prefill retains its native
            # reference-order fallback, including the8192-token frozen cells.
            limit = self.capacity if x.shape[-2] == 1 else self.short_capacity
            if (type(offset) is not int or offset < 0 or end > limit or
                    x.dtype != mx.bfloat16 or x.ndim != 4 or x.shape[-1] != dims):
                return _reference_order_rope(instance, x, offset)
            _, cos, sin = self.table(instance, x.dtype, end)
            # Moving position slices are array inputs, never captured integers.
            return compiled(x, cos[:, :, offset:end, :], sin[:, :, offset:end, :])
        return call

    @property
    def table_bytes(self):
        return sum(cos.nbytes + sin.nbytes for _, cos, sin in self.tables.values())

    def block_call(self, layer):
        """VERDICT: bounded complete-block trial; public/local path is rollback.

        Compile repeated arithmetic and KV writes. Native allocation/growth,
        table-row selection and Python offset publication remain outside.
        Only B1 single-token BF16 decode with native allocated KV is selected.
        Final exact-source quality/stability evidence determines admission.
        """
        from mlx_lm.models.activations import swiglu
        from mlx_lm.models.cache import KVCache
        mx = self.mx
        a = layer.self_attn
        heads, kv_heads, dims = a.n_heads, a.n_kv_heads, a.head_dim
        constants = (heads, kv_heads, dims, float(layer.input_layernorm.eps),
                     float(layer.post_attention_layernorm.eps), float(a.scale))
        compiled = self.blocks.get(constants)
        if compiled is None:
            input_eps, post_eps, scale = constants[3:]

            def body(x, keys, values, index, cos, sin, ni, np,
                     wq, wk, wv, wo, wg, wu, wd):
                self.block_traces += 1

                def norm(y, weight, eps):
                    f = y.astype(mx.float32)
                    variance = mx.mean(mx.square(f), axis=-1, keepdims=True)
                    # MiniCPM casts BEFORE BF16 weight multiplication.
                    return weight * (f * mx.rsqrt(variance + eps)).astype(y.dtype)

                def rotate(y):
                    half = mx.concatenate((-y[..., dims // 2:],
                                           y[..., :dims // 2]), axis=-1)
                    return y * cos + half * sin

                n = norm(x, ni, input_eps)
                q = (n @ wq.T).reshape(1, 1, heads, dims).transpose(0, 2, 1, 3)
                k = (n @ wk.T).reshape(1, 1, kv_heads, dims).transpose(0, 2, 1, 3)
                v = (n @ wv.T).reshape(1, 1, kv_heads, dims).transpose(0, 2, 1, 3)
                q, k = rotate(q), rotate(k)
                keys = mx.slice_update(keys, k, index, axes=(2,))
                values = mx.slice_update(values, v, index, axes=(2,))
                mask = (mx.arange(keys.shape[2]) <= index[0]).reshape(1, 1, 1, -1)
                y = mx.fast.scaled_dot_product_attention(q, keys, values,
                                                        scale=scale, mask=mask)
                y = y.transpose(0, 2, 1, 3).reshape(1, 1, heads * dims) @ wo.T
                h = x + y
                n = norm(h, np, post_eps)
                return h + swiglu(n @ wg.T, n @ wu.T) @ wd.T, keys, values

            compiled = mx.compile(body)
            self.blocks[constants] = compiled
        fallback = type(layer).__call__

        def call(instance, x, mask=None, cache=None):
            reason = None
            if x.shape != (1, 1, 2048) or x.dtype != mx.bfloat16:
                reason = "shape_or_dtype"
            elif mask is not None or type(cache) is not KVCache:
                reason = "mask_or_cache"
            elif cache.keys is None or cache.values is None:
                reason = "unallocated"
            else:
                offset, capacity = cache.offset, cache.keys.shape[2]
                if (type(offset) is not int or not 0 <= offset < capacity or
                        offset >= self.capacity or capacity > self.capacity or
                        cache.keys.shape != (1, kv_heads, capacity, dims) or
                        cache.values.shape != cache.keys.shape or
                        cache.keys.dtype != x.dtype or cache.values.dtype != x.dtype):
                    reason = "growth_or_state"
            if reason:
                self.block_fallbacks[reason] = self.block_fallbacks.get(reason, 0) + 1
                return fallback(instance, x, mask, cache)
            attention = instance.self_attn
            _, cos, sin = self.table(attention.rope, x.dtype, offset + 1)
            y, keys, values = compiled(
                x, cache.keys, cache.values, mx.array([offset], mx.int32),
                cos[:, :, offset:offset + 1, :], sin[:, :, offset:offset + 1, :],
                instance.input_layernorm.weight, instance.post_attention_layernorm.weight,
                attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight,
                attention.o_proj.weight, instance.mlp.gate_proj.weight,
                instance.mlp.up_proj.weight, instance.mlp.down_proj.weight)
            # Publish only after successful construction; no cache is captured.
            cache.keys, cache.values, cache.offset = keys, values, offset + 1
            self.block_hits += 1
            return y
        return call

    def step_call(self, model):
        """VERDICT: full T1 compute trial; accepted blocks are the fallback.

        Immutable BF16 weights belong to this engine's compiler closure. Token,
        position and all K/V arrays are explicit inputs. Fresh B1 prefill keeps
        the complete native decoder, projecting only its final normalized row.
        Native growth retains the accepted schedule; Session evaluates all state,
        computes top1 and reads it back. Exact-source gate/answers and the full
        prospective timing protocol decide whether this path is eligible.
        """
        from mlx_lm.models.activations import swiglu
        from mlx_lm.models.cache import KVCache
        mx = self.mx
        layers = model.layers
        if model.args.tie_word_embeddings or len(layers) != 42:
            raise ValueError("full-step trial requires the MiniCPM untied head")
        configurations = tuple(
            (a.n_heads, a.n_kv_heads, a.head_dim,
             float(layer.input_layernorm.eps),
             float(layer.post_attention_layernorm.eps), float(a.scale))
            for layer in layers for a in (layer.self_attn,))
        weights = tuple(
            (layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
             a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, a.o_proj.weight,
             layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight,
             layer.mlp.down_proj.weight)
            for layer in layers for a in (layer.self_attn,))
        embed = model.model.embed_tokens.weight
        final_weight, final_eps = model.model.norm.weight, float(model.model.norm.eps)
        head = model.lm_head.weight
        # Constant int8 copies (None when the kill switch is off) travel as explicit
        # inputs, one triple per layer; the BF16 weights remain the M>1 path.
        qweights = tuple(self.quantized.get(index) for index in range(len(layers)))
        self.qweights = qweights
        long_qweights = tuple(qw if index in INT8_LONG_GATE_LAYERS else None
                              for index, qw in enumerate(qweights))
        bf16_qweights = (None,) * len(layers)
        rope = layers[0].self_attn.rope
        if any((float(layer.self_attn.rope.base), int(layer.self_attn.rope.dims))
               != (float(rope.base), int(rope.dims)) for layer in layers):
            raise ValueError("full-step trial requires shared position tables")
        _, cos_table, sin_table = self.table(rope, mx.bfloat16, self.capacity)

        if any(c[3] != final_eps or c[4] != final_eps for c in configurations):
            raise ValueError("packed residual requires one shared norm epsilon")
        residual_norm = _make_packed_residual_norm(mx, final_eps)
        self.residual_norm = residual_norm
        capture_taps = self.capture_hidden_taps

        def project_rows(x, weight):
            """VERDICT: batched M1 trial; untapped and single-row rollback stays.

            Public padding owns every strided read. Its extra element per row
            prevents contiguous-batch collapse into M8, while matrix row stride
            K retains the original GEMV reduction. Shared weights are a view.
            Full registered quality and paired timing decide source admission;
            DSpark remains manual ON and the default stays OFF.
            """
            if not capture_taps or x.shape[1] == 1:
                return x @ weight.T
            rows, k = x.shape[1:]
            padded = mx.pad(x.reshape(rows, k), ((0, 0), (0, 1)))
            # Last read (rows-1)*(k+1)+(k-1) < owned rows*(k+1).
            vectors = mx.as_strided(padded, shape=(rows, 1, k),
                                    strides=(k + 1, k, 1))
            return (vectors @ weight.T[None, :, :]).reshape(1, rows, weight.shape[0])

        def packed_rows(x, delta, weight):
            if x.shape[1] == 1:
                return residual_norm(x, delta, weight)
            # Same qualified TG256 arithmetic, independently on each causal row.
            pairs = [residual_norm(x[:, i:i + 1], delta[:, i:i + 1], weight)
                     for i in range(x.shape[1])]
            return tuple(mx.concatenate([p[j] for p in pairs], axis=1) for j in (0, 1))

        def project(x, weight, quant):
            """VERDICT: decode rows take the int8 GEMV; prefill rows keep BF16."""
            return m_scoped_projection(mx, x, weight, quant, project_rows)

        def body(tokens, states, index, cos, sin, qweights):
            self.step_traces += 1
            self.step_buckets.add(states[0][0].shape[2])

            def norm(y, weight, eps):
                f = y.astype(mx.float32)
                variance = mx.mean(mx.square(f), axis=-1, keepdims=True)
                return weight * (f * mx.rsqrt(variance + eps)).astype(y.dtype)

            x = embed[tokens]
            rows = tokens.shape[1]
            delta = None
            if rows == 1:
                mask = (mx.arange(states[0][0].shape[2]) <= index[0]).reshape(1, 1, 1, -1)
            else:
                mask = (mx.arange(states[0][0].shape[2])[None, :] <=
                        index[0] + mx.arange(rows)[:, None])[None, None, :, :]
            updated = []
            taps = []
            # This loop is traced once per native capacity, not called per token.
            for layer_index, ((keys, values), w, config, qw) in enumerate(
                    zip(states, weights, configurations, qweights)):
                ni, np, wq, wk, wv, wo, wg, wu, wd = w
                qg, qu, qd = qw if qw is not None else (None, None, None)
                heads, kv_heads, dims, input_eps, post_eps, scale = config
                if delta is None:
                    n = norm(x, ni, input_eps)
                else:
                    x, n = packed_rows(x, delta, ni)
                q = project_rows(n, wq).reshape(1, rows, heads, dims).transpose(0, 2, 1, 3)
                k = project_rows(n, wk).reshape(1, rows, kv_heads, dims).transpose(0, 2, 1, 3)
                v = project_rows(n, wv).reshape(1, rows, kv_heads, dims).transpose(0, 2, 1, 3)

                def rotate(y):
                    half = mx.concatenate((-y[..., dims // 2:],
                                           y[..., :dims // 2]), axis=-1)
                    return y * cos + half * sin

                q, k = rotate(q), rotate(k)
                keys = mx.slice_update(keys, k, index, axes=(2,))
                values = mx.slice_update(values, v, index, axes=(2,))
                y = mx.fast.scaled_dot_product_attention(q, keys, values,
                                                        scale=scale, mask=mask)
                attention_delta = project_rows(y.transpose(0, 2, 1, 3).reshape(1, rows, heads * dims), wo)
                h, n = packed_rows(x, attention_delta, np)
                x = h
                delta = project(swiglu(project(n, wg, qg), project(n, wu, qu)), wd, qd)
                updated.append((keys, values))
                if capture_taps and layer_index in (1, 10, 20, 30, 39):
                    # First output of the same packed kernel is the actual rounded residual.
                    residual, _ = packed_rows(x, delta, ni)
                    taps.append(residual)
            x, n = packed_rows(x, delta, final_weight)
            if capture_taps:
                return project_rows(n, head), tuple(updated), mx.concatenate(taps, axis=-1)
            return n @ head.T, tuple(updated)

        self.step = mx.compile(body)
        fallback = type(model).__call__

        def call(instance, inputs, cache=None, input_embeddings=None):
            # Session consumes only the last logits row. All decoder positions,
            # final norm arithmetic and all42 native K/V publications remain.
            # Other shapes/state retain the existing selected forward contract.
            if (inputs.ndim == 2 and inputs.shape[0] == 1 and inputs.shape[1] > 0
                    and inputs.dtype == mx.int32 and input_embeddings is None
                    and cache is not None and len(cache) == len(configurations)
                    and all(type(c) is KVCache and c.offset == 0
                            and c.keys is None and c.values is None for c in cache)):
                hidden = instance.model(inputs, cache, input_embeddings)
                logits = instance.lm_head(hidden[:, -1:, :])
                self.prefill_head_hits += 1
                return logits
            reason = None
            if inputs.shape != (1, 1) or inputs.dtype != mx.int32 or input_embeddings is not None:
                reason = "shape_or_dtype_or_embeddings"
            elif cache is None or len(cache) != len(configurations):
                reason = "cache_count"
            else:
                offset = cache[0].offset
                capacity = None
                if type(offset) is not int or not 0 <= offset < self.capacity:
                    reason = "offset_bound"
                else:
                    for c, config in zip(cache, configurations):
                        if type(c) is not KVCache or c.keys is None or c.values is None:
                            reason = "cache_type_or_unallocated"
                            break
                        if capacity is None:
                            capacity = c.keys.shape[2]
                        if (c.offset != offset or not offset < capacity <= self.capacity
                                or c.keys.shape != (1, config[1], capacity, config[2])
                                or c.values.shape != c.keys.shape
                                or c.keys.dtype != mx.bfloat16 or c.values.dtype != mx.bfloat16):
                            reason = "growth_or_state"
                            break
            if reason:
                self.step_fallbacks[reason] = self.step_fallbacks.get(reason, 0) + 1
                return fallback(instance, inputs, cache, input_embeddings)
            first = self.step_first_use_ms is None
            start = time.perf_counter() if first else None
            # Preserve BOTH bounds of the admitted short precision policy.
            # A larger allocated KV buffer below offset4096 used native BF16
            # before this trial. Only offsets>=4096 select the new fixed set.
            selected_qweights = qweights
            if not (offset < self.short_capacity and capacity <= self.short_capacity):
                selected_qweights = (long_qweights if offset >= self.short_capacity
                                     else bf16_qweights)
            logits, states = self.step(
                inputs, tuple((c.keys, c.values) for c in cache),
                mx.array([offset], mx.int32),
                cos_table[:, :, offset:offset + 1, :],
                sin_table[:, :, offset:offset + 1, :],
                selected_qweights)
            # Successful pure construction precedes publication for ALL layers.
            for c, (keys, values) in zip(cache, states):
                c.keys, c.values, c.offset = keys, values, offset + 1
            self.step_hits += 1
            if first:
                # Construction/tracing only: Session's evaluation stays timed.
                self.step_first_use_ms = 1000 * (time.perf_counter() - start)
            return logits
        return call

    def verify(self, inputs, cache):
        """VERDICT: manually selected tapped causal block; OFF keeps its T1 path.

        Public MLX compilation retains the complete causal attention block.
        Projections preserve single-row GEMM arithmetic; each row retains the
        accepted packed residual kernel, norm/RoPE tables and all42 native KV.
        Exact committed candidate gate and full cost evidence govern support.
        """
        mx = self.mx
        rows = inputs.shape[1]
        offset = cache[0].offset
        if (not self.capture_hidden_taps or inputs.shape[0] != 1 or not 1 <= rows <= 8
                or offset + rows > self.capacity or any(c.offset != offset for c in cache)):
            raise ValueError("unsupported tapped verification shape/state")
        capacity = min(self.capacity, -(-(offset + rows) // cache[0].step) * cache[0].step)
        for c in cache:
            if c.keys is None or c.values is None:
                raise ValueError("verification requires allocated native KV")
            if c.keys.shape[2] < capacity:
                pad = capacity - c.keys.shape[2]
                c.keys = mx.pad(c.keys, ((0, 0), (0, 0), (0, pad), (0, 0)))
                c.values = mx.pad(c.values, ((0, 0), (0, 0), (0, pad), (0, 0)))
        _, cos, sin = next(iter(self.tables.values()))
        logits, states, taps = self.step(
            inputs, tuple((c.keys, c.values) for c in cache), mx.array([offset], mx.int32),
            cos[:, :, offset:offset + rows, :], sin[:, :, offset:offset + rows, :],
            self.qweights)
        for c, (keys, values) in zip(cache, states):
            c.keys, c.values, c.offset = keys, values, offset + rows
        self.step_hits += 1
        return logits, taps

    def close(self):
        for instance, original in reversed(self.restores):
            instance.__class__ = original
        self.restores.clear()
        self.tables.clear()
        self.norms.clear()
        self.rotations.clear()
        self.blocks.clear()
        self.step = None
        self.residual_norm = None
        self.quantized.clear()
        self.qweights = None
