# SPDX-License-Identifier: Apache-2.0
"""Attention and attention-residual primitives for Inkling 2."""

from __future__ import annotations

import math
import os

import mlx.core as mx

from .nax import is_nax_available

# Upper bound on one additive mask block (elements) in the general attention
# path; queries are split into sub-blocks so the mask stays below it.
_MASK_BUDGET = 1 << 29

# Full-attention prefill query re-blocking (TASK native-prefill-full-attention-b,
# Rung 1). Kill switch: ENGINETAILOR_INKLING2_FULL_REBLOCK=0 restores the stock
# ``_MASK_BUDGET`` blocking byte for byte.
#
# VERDICT (Rung 1, 2026-11-24): the stock 2^29-element budget cuts a 2048-query
# full-attention chunk into qb = 227 queries at S ~ 98k: ten SDPA calls, each a
# fraction of one threadgroup wave (measured 10.4 ms unmasked for 64..1024
# queries, 25.3 ms for 2048), so the visit pays ~10 waves instead of ~3
# (108.4 ms vs 79.5 ms at 2^31 in runs/native-prefill-full-attention-b/
# micro_rung1.json). One 2048-query mask at S ~ 98k (4.8e9 elements) faults the
# GPU (kIOGPUCommandBufferCallbackErrorPageFault), so a block stays <=
# _FULL_MASK_CAP elements; the query blocks are then equalized and 64-aligned
# (no 5-query tail block). Same keys, same additive mask values, same SDPA per
# row; only the row grouping changes, so outputs may differ from stock at the
# fp32-reassociation ULP level (exactness harness: exact_check.json).
_FULL_REBLOCK = os.environ.get("ENGINETAILOR_INKLING2_FULL_REBLOCK", "1") != "0"
_FULL_MASK_CAP = 1 << 31
_FULL_ALIGN = 64


def _full_query_block(b: int, hq: int, length: int, nk: int) -> int:
    """Query block for a full-attention (window == 0) prefill visit."""
    per_q = max(1, b * hq * (nk + 1))
    max_q = max(16, _FULL_MASK_CAP // per_q)
    if max_q >= length:
        return length
    n = math.ceil(length / max_q)
    qb = -(-math.ceil(length / n) // _FULL_ALIGN) * _FULL_ALIGN
    return qb if qb <= max_q else max_q


_ATTN_RES_TG = 256
_attn_res_kernels: dict = {}


def _attn_res_kernel(blocks: int, queries: int, regs: bool = False):
    """Fused depth mixing for ``blocks`` completed blocks plus the partial sum.

    One threadgroup per token row: dot products of every source with every
    query, softmax over sources, then the weighted sum, without stacking the
    sources.

    ``regs`` (TASK native-verify-small-kernel-latency-a, R2, ``model_impl.RUNTIME_V_ATTNRES_REGS``;
    decode / exact-verify rows only, ``H % TG == 0``): the same per-thread h partition
    (h = tid + j * TG), the same ``acc += s * qv`` sequence per (source, query), the same
    ``simd_sum`` and in-order ``red`` sum, softmax and mix expression; every phase-1 load is issued
    into registers before the first accumulate (one load round instead of H / TG) and phase 2
    reuses those registers instead of reloading. VERDICT candidate default ON: 720/720 real decode
    and verify calls array_equal; 5.24 vs 6.32 us per verify call on the GPU (R0, -0.13 ms per
    verify cycle, runs/native-verify-small-kernel-latency-a/r0/price.json). VERDICT PASS, default ON
    (TASK native-verify-small-kernel-latency-b, paired R2 from scratch: e1k TPOT/256 +1.462 %, 5/5 pairs).
    """
    key = (blocks, queries, bool(regs))
    kernel = _attn_res_kernels.get(key)
    if kernel is not None:
        return kernel
    srcs = [f"b{i}" for i in range(blocks)] + ["p"]
    loads = "\n".join(
        f"        float s{i} = {name}[base + h];" for i, name in enumerate(srcs)
    )
    dots = "\n".join(
        f"        acc[{i} * Q + qi] += s{i} * qv;" for i in range(len(srcs))
    )
    mix = " + ".join(f"w[{i} * Q + qi] * s{i}" for i in range(len(srcs)))
    source = f"""
    constexpr uint NS = {len(srcs)};
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = query[qi * H + h];
{dots}
        }}
    }}
    threadgroup float red[NS * Q][TG / 32];
    for (uint i = 0; i < NS * Q; ++i) {{
        float v = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) {{
        float t = 0.0f;
        for (uint j = 0; j < TG / 32; ++j) t += red[i][j];
        w[i] = t * scale[0];
    }}
    for (uint qi = 0; qi < Q; ++qi) {{
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {{
            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
            z += w[n * Q + qi];
        }}
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
    }}
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            out[((size_t)row * Q + qi) * H + h] = {mix};
        }}
    }}
"""
    if regs:
        source = _attn_res_regs_source(source, srcs, loads, dots)
    kernel = mx.fast.metal_kernel(
        name=f"omlx_inkling2_attn_res_{'regs_' if regs else ''}{blocks}_{queries}",
        input_names=[*srcs, "query", "scale"],
        output_names=["out"],
        source=source,
    )
    _attn_res_kernels[key] = kernel
    return kernel


def _attn_res_regs_source(source: str, srcs: list, loads: str, dots: str) -> str:
    """``_attn_res_kernel(regs=True)``'s body: the base source with its two h loops replaced
    (asserting string replacements, so every other line stays the base kernel's)."""
    p1_old = f"""    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = query[qi * H + h];
{dots}
        }}
    }}
"""
    ld = "\n".join(f"        sv[{i}][j] = {name}[base + h];" for i, name in enumerate(srcs))
    sreg = "\n".join(f"        float s{i} = sv[{i}][j];" for i in range(len(srcs)))
    p1_new = f"""    constexpr uint HI = H / TG;
    float sv[NS][HI];
    float qq[Q][HI];
    for (uint j = 0; j < HI; ++j) {{
        uint h = tid + j * TG;
{ld}
        for (uint qi = 0; qi < Q; ++qi) qq[qi][j] = query[qi * H + h];
    }}
    for (uint j = 0; j < HI; ++j) {{
{sreg}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = qq[qi][j];
{dots}
        }}
    }}
"""
    p2_old = f"""    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            out["""
    p2_new = f"""    for (uint j = 0; j < HI; ++j) {{
        uint h = tid + j * TG;
{sreg}
        for (uint qi = 0; qi < Q; ++qi) {{
            out["""
    assert source.count(p1_old) == 1 and source.count(p2_old) == 1
    return source.replace(p1_old, p1_new).replace(p2_old, p2_new)


_attn_res_compiled: dict = {}
# TASK native-decode-graph-scope-c: kill switch for the compiled attn_res_mix
# wrapper (default on; flipped off by the isolation harness for attribution).
_ATTN_RES_MIX_COMPILE = True


def attn_res_mix(blocks: list, partial_n: mx.array, query: mx.array, scale: float,
                 regs: bool = False):
    """Mix unit-RMS depth sources with learned queries.

    ``blocks`` holds [B, L, H] FP32 sources, ``partial_n`` is the current
    partial sum (also unit-RMS) and ``query`` is [Q, H]. Returns [B, L, Q, H].

    VERDICT candidate (TASK native-decode-graph-scope-c, Rung A): on the GPU
    the kernel launch plus its ``astype`` guards is wrapped in one compiled
    callable per (blocks, queries, length, dtype) signature, so a decode
    visit pays one launch instead of ~8. Numerics are unchanged: the traced
    graph is exactly the eager one (FP32 sources and query in, FP32 out).

    VERDICT fix (TASK native-decode-dispatch-fusion-a, Rung 0): compile only
    for decode (``partial_n.shape[1] == 1``). The key includes the length, so
    prefill re-traced the wrapper for every chunk length (2048 per chunk, the
    remainder, 1023): 18 fresh traces inside the first e10k request, 4.41 s
    TTFT vs 2.83 s eager (runs/native-decode-dispatch-fusion-a/rung0/
    repro_ttft.json). Decode keeps the compiled envelope; prefill stays eager.
    """
    if (
        _ATTN_RES_MIX_COMPILE
        and partial_n.shape[1] == 1
        and mx.default_device() == mx.gpu
        and isinstance(scale, float)
    ):
        key = (len(blocks), query.shape[0], partial_n.shape[1], partial_n.dtype, bool(regs))
        fn = _attn_res_compiled.get(key)
        if fn is None:
            fn = mx.compile(_attn_res_mix_gpu)
            _attn_res_compiled[key] = fn
        return fn(len(blocks), query.shape[0], blocks, partial_n, query, scale, bool(regs))
    return _attn_res_mix_gpu(len(blocks), query.shape[0], blocks, partial_n, query, scale, bool(regs))


_ATTN_RES_REGS_MAX_ROWS = 8  # decode (1) and the exact verify (L <= 8); prefill keeps the base kernel


def _attn_res_mix_gpu(blocks: int, queries: int, block_list: list, partial_n, query, scale,
                      regs: bool = False):
    if mx.default_device() != mx.gpu:
        src = mx.stack([*block_list, partial_n], axis=-2)
        logits = (src @ query.T) * scale
        w = mx.softmax(logits, axis=-2, precise=True)
        return w.swapaxes(-1, -2) @ src
    b, length, hidden = partial_n.shape
    rows = b * length
    regs = bool(regs) and length <= _ATTN_RES_REGS_MAX_ROWS and hidden % _ATTN_RES_TG == 0
    kernel = _attn_res_kernel(blocks, queries, regs)
    out = kernel(
        inputs=[
            *[x.astype(mx.float32) for x in block_list],
            partial_n.astype(mx.float32),
            query.astype(mx.float32),
            mx.array([float(scale)], dtype=mx.float32),
        ],
        template=[("H", hidden), ("Q", queries), ("TG", _ATTN_RES_TG)],
        grid=(rows * _ATTN_RES_TG, 1, 1),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[(b, length, queries, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def _decode_attention(q, k, v, rel, sink, scale, window):
    s = k.shape[2]
    lo = max(0, s - window) if window else 0
    if lo:
        k = k[:, :, lo:]
        v = v[:, :, lo:]
    sv = s - lo
    r = rel.shape[-1]
    n = min(r, sv)
    hq = q.shape[1]
    tail = rel[0, 0, :, :n][:, ::-1]
    if n < sv:
        tail = mx.concatenate([mx.zeros((hq, sv - n), dtype=tail.dtype), tail], -1)
    mask = tail.reshape(1, hq, 1, sv).astype(q.dtype)
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=mask, sinks=sink[0, 0].astype(q.dtype)
    )


# Band padding for ``verify_attention``'s skewed mask, keyed by (L, full, dtype).
_VERIFY_PAD: dict = {}


def _verify_pad(length: int, full: bool, dtype):
    """[L, L] tail appended to each reversed rel row before the skew.

    Row t of the skewed [L, R + L - 1] block reads ``[pad of row t-1 (last t
    entries) | rel row t reversed | pad of row t (first L - 1 - t entries)]``.
    The first L - 1 - t entries of a pad row are therefore future keys (-inf);
    the last t + 1 are read by row t + 1 as keys farther than the band: -inf on
    a sliding layer (outside the window), 0 on a full layer (visible, no bias).
    A shape constant built from a Python list (a graph leaf, no kernel)."""
    key = (length, full, dtype)
    pad = _VERIFY_PAD.get(key)
    if pad is None:
        neg = float("-inf")
        pad = mx.array(
            [[neg if c < length - 1 - t else (0.0 if full else neg) for c in range(length)]
             for t in range(length)],
            dtype=dtype,
        )
        _VERIFY_PAD[key] = pad
    return pad


def verify_attention(q, k, v, rel, sink, *, scale, window):
    """``banded_sink_attention`` for an L-row MTP verify (b == 1, 2 <= L <= 8).

    q: [1, Hq, L, D]; k, v: [1, Hkv, S, D] views of the request's KV with the L
    verify rows already published as the last L keys; rel: [1, L, Hq, R]; sink:
    [1, L, Hq]. Same keys and logits as the stock route, every key kept:

    * keys: the sliding window union ``[S - (W + L - 1), S)`` (sliding layers) or
      every key (full layers) -- a view, no zero-row concat of the KV;
    * band: row t's reversed rel row is placed at column offset t by one
      Concatenate with ``_verify_pad`` and a strided (skew) view, so row t sees
      ``rel[t, d]`` at distance d < R, 0 beyond the band (full) and -inf for
      future keys or keys outside the window (sliding); a full layer prepends
      the zero bias of the keys older than the band;
    * sinks: each (head, query) pair is its own SDPA head (``[1, Hq * L, 1, D]``,
      head-major, so GQA still maps head h to KV head h // (Hq / Hkv)), which
      lets the per-row sink logits ride on SDPA's ``sinks`` (the single-token
      decode route), with query length 1.

    VERDICT candidate (TASK native-mtp-verify-envelope-a, R1). Per row the
    logits are the stock values; the SDPA grouping is the decode kernel's (at
    S = 1100 keys bit-equal to ``_decode_attention`` at that row's position;
    at 20k/100k keys <= 1.2e-4 max abs, MLX's 2-pass partition changes with
    the head count: runs/native-mtp-verify-envelope-a/t1/sdpa-probe.json).
    """
    _, hq, length, d = q.shape
    s = k.shape[2]
    r = rel.shape[-1]
    full = not window
    if window:
        assert window == r, "sliding layers expect rel_extent == window"
    span = r + length - 1
    a = rel[0].transpose(1, 0, 2)[..., ::-1]  # [Hq, L, R], column i = distance R-1-i
    a = mx.concatenate(
        [a, mx.broadcast_to(_verify_pad(length, full, rel.dtype), (hq, length, length))],
        axis=-1,
    )  # [Hq, L, R + L]
    band = mx.as_strided(a, (hq, length, span), (length * (r + length), span, 1))
    if s < span:
        band = band[..., span - s :]
    if full:
        if s > span:
            far = mx.broadcast_to(mx.array(0.0, dtype=band.dtype), (hq, length, s - span))
            mask = mx.concatenate([far, band], axis=-1)
        else:
            mask = mx.contiguous(band)
    else:
        lo = max(0, s - span)
        if lo:
            k = k[:, :, lo:]
            v = v[:, :, lo:]
        mask = mx.contiguous(band)
    mask = mask.reshape(1, hq * length, 1, mask.shape[-1]).astype(q.dtype)
    sinks = sink[0].transpose(1, 0).reshape(hq * length).astype(q.dtype)
    out = mx.fast.scaled_dot_product_attention(
        q.reshape(1, hq * length, 1, d), k, v, scale=scale, mask=mask, sinks=sinks
    )
    return out.reshape(1, hq, length, d)


# Flash attention with the relative-bias band and per-query sinks, for
# prefill-sized BF16 query blocks. One threadgroup runs 32 queries of one head
# in four simdgroups (8 rows each) over 16-key tiles staged in half. Scores
# live in the log2 domain; each row's online softmax starts from its sink
# logit, so the zero-value sink is exact without an extra key.
_FLASH_SOURCE = """
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int NT = 128;
    constexpr float LOG2E = 1.4426950408889634f;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int qt = threadgroup_position_in_grid.x;
    const int h = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int L = dims[0];
    const int S = dims[1];
    const int lp = dims[2 + b];
    const int hk = h / (HQ / HKV);
    const int q0 = qt * BQ;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int a_row = S - L + row;
    const float qscale = scale[0] * LOG2E;

    // Q, K and V are BF16 values within half's range (L2-clipped q/k,
    // unit-RMS v), so staging them in half is exact; scores accumulate in
    // FP32 and the softmax scale is applied there. K is stored transposed
    // and both tiles are padded by 16 bytes per row against bank conflicts.
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 Qf[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            const device T* qp = q + b * q_strides[0] + h * q_strides[1]
                + row * q_strides[2] + (db * 8 + fn) * q_strides[3];
            qv = float2(float(qp[0]), float(qp[q_strides[3]]));
        }
        Qf[db].thread_elements()[0] = half(qv.x);
        Qf[db].thread_elements()[1] = half(qv.y);
    }
    simdgroup_float8x8 Of[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = row_ok ? float(sink[(b * L + row) * HQ + h]) * LOG2E : 0.0f;
    float l = 1.0f;
    const device T* relp = rel + ((size_t)(b * L + (row_ok ? row : 0)) * HQ + h) * R;

    const int a_first = S - L + q0;
    const int a_last = S - L + min(q0 + BQ, L) - 1;
    int lo = WINDOW > 0 ? max(0, a_first - WINDOW + 1) : 0;
    lo = max(lo, lp);
    const int k_begin = (lo / BK) * BK;
    const device T* kb_ptr = k + b * k_strides[0] + hk * k_strides[1];
    const device T* vb_ptr = v + b * v_strides[0] + hk * v_strides[1];
    const bool vec_kv = k_strides[3] == 1 && v_strides[3] == 1;

    for (int k0 = k_begin; k0 <= a_last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec_kv) {
            // 8 BF16 values (16 bytes) per load.
            for (int c = tid; c < BK * D / 8; c += NT) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int key = k0 + r;
                uint4 kw = uint4(0);
                uint4 vw = uint4(0);
                if (key < S) {
                    kw = *(const device uint4*)(kb_ptr + key * k_strides[2] + col);
                    vw = *(const device uint4*)(vb_ptr + key * v_strides[2] + col);
                }
                threadgroup half* kd = Ks + col * LDK + r;
                threadgroup half* vd = Vs + r * LDV + col;
                for (int j = 0; j < 4; ++j) {
                    kd[(2 * j) * LDK] = half(as_type<float>(kw[j] << 16));
                    kd[(2 * j + 1) * LDK] = half(as_type<float>(kw[j] & 0xFFFF0000u));
                    vd[2 * j] = half(as_type<float>(vw[j] << 16));
                    vd[2 * j + 1] = half(as_type<float>(vw[j] & 0xFFFF0000u));
                }
            }
        } else {
            for (int c = tid; c < BK * D; c += NT) {
                const int r = c / D;
                const int col = c % D;
                const int key = k0 + r;
                float kv = 0.0f;
                float vv = 0.0f;
                if (key < S) {
                    kv = float(kb_ptr[key * k_strides[2] + col * k_strides[3]]);
                    vv = float(vb_ptr[key * v_strides[2] + col * v_strides[3]]);
                }
                Ks[col * LDK + r] = half(kv);
                Vs[r * LDV + col] = half(vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 Sf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }

        float rmax = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = a_row - key;
                const bool vis = row_ok && d >= 0 && key >= lp
                    && (WINDOW == 0 || d < WINDOW);
                float s = Sf[kb].thread_elements()[e] * qscale;
                if (vis) {
                    if (d < R) {
                        s += float(relp[d]) * LOG2E;
                    }
                } else {
                    s = -INFINITY;
                }
                Sf[kb].thread_elements()[e] = s;
                rmax = max(rmax, s);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = max(m, rmax);
        const float factor = fast::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = fast::exp2(Sf[kb].thread_elements()[e] - m_new);
                Pf[kb].thread_elements()[e] = half(p);
                rsum += p;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l = l * factor + rsum;
        m = m_new;
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        const float inv = 1.0f / l;
        device T* op = out + ((size_t)(b * L + row) * HQ + h) * D;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = T(Of[db].thread_elements()[0] * inv);
            op[db * 8 + fn + 1] = T(Of[db].thread_elements()[1] * inv);
        }
    }
"""
_flash_kernel = None
# Query blocks shorter than this keep the SDPA path (decode and verify).
_FLASH_MIN_QUERIES = 32


def _use_flash(length: int, window: int) -> bool:
    """Prefill blocks take the flash kernel on the GPU.

    On hosts with tensor units (NAX) MLX's masked SDPA runs on them, which
    this kernel does not; there only sliding layers, whose cost is dominated
    by building the mask, switch to it.
    """
    if length < _FLASH_MIN_QUERIES or mx.default_device() != mx.gpu:
        return False
    return bool(window) or not is_nax_available()


# Full-attention prefill on the NAX tensor units with the band, sinks and
# causality in-kernel (vendor/prefill_attention.py; TASK
# native-prefill-full-attention-b, Rung 2). Kill switch:
# ENGINETAILOR_INKLING2_FULL_NAX=0 falls back to _masked_attention (Rung 1).
_FULL_NAX = os.environ.get("ENGINETAILOR_INKLING2_FULL_NAX", "1") != "0"


def _use_full_nax(q, window: int, left_padding) -> bool:
    """Shape-scoped fast path; every other call keeps the stock route."""
    return (
        _FULL_NAX
        and not window
        and left_padding is None
        and q.dtype == mx.bfloat16
        and q.shape[-1] == 128
        and q.shape[2] >= _FLASH_MIN_QUERIES
        and mx.default_device() == mx.gpu
        and is_nax_available()
    )


def flash_banded_attention(q, k, v, rel, sink, *, scale, window, left_padding=None):
    """``banded_sink_attention`` for BF16 prefill blocks; same arguments and result."""
    global _flash_kernel
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    if _flash_kernel is None:
        _flash_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_flash_banded",
            input_names=["q", "k", "v", "rel", "sink", "dims", "scale"],
            output_names=["out"],
            source=_FLASH_SOURCE,
            ensure_row_contiguous=False,
        )
    lp = (
        left_padding.astype(mx.int32)
        if left_padding is not None
        else mx.zeros((b,), dtype=mx.int32)
    )
    dims = mx.concatenate([mx.array([length, s], dtype=mx.int32), lp])
    out = _flash_kernel(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(rel),
            mx.contiguous(sink.astype(mx.float32)),
            dims,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("T", q.dtype),
            ("D", d),
            ("HQ", hq),
            ("HKV", hkv),
            ("R", rel.shape[-1]),
            ("WINDOW", int(window)),
        ],
        grid=(((length + 31) // 32) * 128, hq, b),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, length, hq, d)],
        output_dtypes=[q.dtype],
    )[0]
    return out.transpose(0, 2, 1, 3)


def banded_sink_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sink: mx.array,
    *,
    scale: float,
    window: int = 0,
    left_padding=None,
) -> mx.array:
    """Attention with a relative bias band and per-query sink logits.

    q: [B, Hq, L, D]; k, v: [B, Hkv, S, D] (queries are the last L keys);
    rel: [B, L, Hq, R] bias by backward distance d (applied for d < R);
    sink: [B, L, Hq] logits of a zero-value sink. ``window`` > 0 limits
    keys to d < window (sliding layers use window == R).
    """
    b, length = q.shape[0], q.shape[2]
    if b == 1 and length == 1 and left_padding is None:
        return _decode_attention(q, k, v, rel, sink, scale, window)
    if _use_full_nax(q, window, left_padding):
        from .prefill_attention import nax_full_attention

        return nax_full_attention(q, k, v, rel, sink, scale=scale)
    if q.dtype == mx.bfloat16 and _use_flash(length, window):
        return flash_banded_attention(
            q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding
        )
    return _masked_attention(q, k, v, rel, sink, scale, window, left_padding)


def _masked_attention(q, k, v, rel, sink, scale, window, left_padding):
    """MLX SDPA over an additive mask that carries the bias band and sinks."""
    b, hq, length, d = q.shape
    s = k.shape[2]
    r = rel.shape[-1]
    if window:
        assert window == r, "sliding layers expect rel_extent == window"
    lo = max(0, s - length - window + 1) if window else 0
    hkv = k.shape[1]
    # A zero key/value row carries the sink: its logit comes from the mask.
    zero = mx.zeros((b, hkv, 1, d), dtype=k.dtype)
    kz = mx.concatenate([zero, k[:, :, lo:]], axis=2)
    vz = mx.concatenate([zero, v[:, :, lo:]], axis=2)
    nk = s - lo
    if _FULL_REBLOCK and not window:
        qb = _full_query_block(b, hq, length, nk)
    else:
        qb = max(16, min(length, _MASK_BUDGET // max(1, b * hq * (nk + 1))))
    neg = mx.array(-mx.inf, dtype=q.dtype)
    lp_ok = None
    if left_padding is not None:
        lp_ok = (lo + mx.arange(nk))[None, :] >= left_padding[:, None]
        lp_ok = mx.concatenate([mx.ones((b, 1), dtype=mx.bool_), lp_ok], axis=1)
        lp_ok = lp_ok[:, None, None, :]

    outs = []
    for i0 in range(0, length, qb):
        i1 = min(length, i0 + qb)
        nq = i1 - i0
        a0 = s - length + i0
        hi = s - length + i1
        f = max(lo, a0 - r + 1)
        near = hi - f
        dist = (a0 - f) + mx.arange(nq)[:, None] - mx.arange(near)[None, :]
        relq = rel[:, i0:i1].transpose(0, 2, 1, 3)
        gidx = mx.broadcast_to(mx.clip(dist, 0, r - 1), (b, hq, nq, near))
        bias = mx.take_along_axis(relq, gidx, axis=-1)
        vis = dist >= 0
        if window:
            vis = vis & (dist < window)
        near_mask = mx.where(vis, mx.where(dist < r, bias, 0), neg)
        parts = [sink[:, i0:i1].transpose(0, 2, 1)[..., None].astype(q.dtype)]
        if f > lo:
            fill = neg if window else mx.array(0, dtype=q.dtype)
            parts.append(mx.broadcast_to(fill, (b, hq, nq, f - lo)))
        parts.append(near_mask.astype(q.dtype))
        if hi < s:
            parts.append(mx.broadcast_to(neg, (b, hq, nq, s - hi)))
        mask = mx.concatenate(parts, axis=-1)
        if lp_ok is not None:
            mask = mx.where(lp_ok, mask, neg)
        out = mx.fast.scaled_dot_product_attention(
            q[:, :, i0:i1], kz, vz, scale=scale, mask=mask
        )
        if qb < length:
            # A lazy graph would hold every block's mask at once (12 GiB at
            # 64K keys); evaluated block by block, one mask is alive.
            mx.eval(out)
        outs.append(out)
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


# TASK native-mtp-exact-verify-a, R1: multi-row copy of MLX's GEMVKernel (mlx 0.32.4
# backend/metal/kernels/gemv.h, the non-transposed ``gemv`` kernel that ``x @ W.T`` takes for
# a single row). Each thread loads its weight tile once and runs every row's accumulation in
# the original order (thread FMA loop over K blocks, simd_shuffle_down tree, threadgroup
# reduction when BN > 1), so row r of the output is bit-equal to ``x[r:r+1] @ W.T``.
_MULTIROW_GEMV_SOURCE = """
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr int tgp_mem_size = BN > 1 ? BN * (blockM + TM) : 1;
    constexpr bool needs_tgp_reduction = BN > 1;
    threadgroup float tgp_memory[R][tgp_mem_size];

    const int in_vec_size = IN;
    const int out_vec_size = OUT;
    const int matrix_ld = IN;
    uint3 tid = threadgroup_position_in_grid;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    thread float result[R][TM];
    for (int r = 0; r < R; r++) for (int tm = 0; tm < TM; tm++) result[r][tm] = 0;
    thread T inter[TN];
    thread float v_coeff[R][TN];

    const int thrM = SN != 32 ? simd_lid / SN : 0;
    const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
    const int sgN = BN != 1 ? (simd_gid % BN) : 0;
    const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
    const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;
    int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;
    int out_row = tid.x * blockM + bm;
    if (out_row >= out_vec_size) return;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;
    const device T* matp = mat + size_t(out_row) * matrix_ld;

    const int n_iter = in_vec_size / blockN;
    const int last_iter = blockN * n_iter;
    const int leftover = in_vec_size - last_iter;

    for (int i = 0; i < n_iter; ++i) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = static_cast<float>(vec[r * in_vec_size + bn + tn]);
        }
      }
      int mat_offset = 0;
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = matp[mat_offset + bn + tn];
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
        mat_offset += matrix_ld;
      }
      bn += blockN;
    }
    if (leftover > 0) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = bn + tn < in_vec_size
              ? static_cast<float>(vec[r * in_vec_size + bn + tn]) : 0.0f;
        }
      }
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
    }
    for (int r = 0; r < R; r++) {
      for (int tm = 0; tm < TM; tm++) {
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
          result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        }
      }
    }
    if (needs_tgp_reduction) {
      if (thrN == 0) {
        for (int r = 0; r < R; r++) {
          for (int tm = 0; tm < TM; tm++) {
            tgp_memory[r][sgN * (blockM + TM) + bm + tm] = result[r][tm];
          }
        }
        threadgroup_barrier(mem_flags::mem_none);
        if (sgN == 0) {
          for (int sgn = 1; sgn < BN; sgn++) {
            for (int r = 0; r < R; r++) {
              for (int tm = 0; tm < TM; tm++) {
                result[r][tm] += tgp_memory[r][sgn * (blockM + TM) + bm + tm];
              }
            }
          }
        }
      }
    }
    if (simdN == 0 && thrN == 0) {
      for (int r = 0; r < R; r++) {
        for (int tm = 0; tm < TM; tm++) {
          out[r * out_vec_size + out_row + tm] = static_cast<T>(result[r][tm]);
        }
      }
    }
"""
_multirow_gemv_kernel = None


def _gemv_params(n_out: int, k: int) -> tuple:
    """MLX 0.32.4's template choice for the single-row ``x @ W.T`` gemv (W [N, K] row-major):
    (BM, BN, SM, SN, TM, TN). Verified bit-equal on every dense shape of this model
    (runs/native-mtp-exact-verify-a/r0/dense-probe.json)."""
    tm, tn, sm, sn, bn = 4, 4, 1, 32, 1
    bm = 8 if n_out >= 4096 else 4
    if k <= 64:
        bm, sm, sn = 1, 8, 4
    elif k >= 16 * n_out:
        bm, bn = 1, 8
    tm = 1 if n_out < tm else tm
    return bm, bn, sm, sn, tm, tn


# TASK native-verify-small-kernel-latency-a, R3 (``model_impl.RUNTIME_V_ROUTER_W16``): the exact
# verify's FP32 router gemv read from its BF16 copy (the checkpoint's router weights are BF16
# values; ``static_cast`` into the FP32 ``inter`` register is the exact widening) with TM = 1 (one
# output row per thread; a row's chain does not depend on TM: same K slice per lane, same FMA
# order, same shuffle_down tree and threadgroup reduction).
_MULTIROW_MATP = "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n"
assert _MULTIROW_GEMV_SOURCE.count(_MULTIROW_MATP) == 1
_MULTIROW_GEMV_W16_SOURCE = _MULTIROW_GEMV_SOURCE.replace(
    _MULTIROW_MATP, "    const device bfloat* matp = mat + size_t(out_row) * matrix_ld;\n")
_multirow_gemv_w16_kernel = None


def multirow_gemv_router16(w: mx.array, w16: mx.array, x: mx.array) -> mx.array:
    """``multirow_gemv(w, x, widen=True)`` for the FP32 router ``w`` [E, K] with ``w16`` its exact BF16
    copy; array_equal to it. VERDICT candidate default ON (TASK native-verify-small-kernel-latency-a, R3;
    exact verify only): 144/144 real verify calls array_equal; GPU 8.10 -> 5.72 us per call (R0
    ``w16_tm1``, cold weights, -0.11 ms per verify cycle). VERDICT PASS, default ON (TASK
    native-verify-small-kernel-latency-b, paired R3 from scratch: e1k TPOT/256 +1.078 %, 5/5 pairs)."""
    global _multirow_gemv_w16_kernel
    if _multirow_gemv_w16_kernel is None:
        _multirow_gemv_w16_kernel = mx.fast.metal_kernel(
            name="et_inkling2_multirow_gemv_w16",
            input_names=["mat", "vec"],
            output_names=["out"],
            source=_MULTIROW_GEMV_W16_SOURCE,
        )
    n_out, k = w.shape
    rows = x.shape[0]
    bm, bn, sm, sn, _, tn = _gemv_params(n_out, k)
    tm = 1
    per_tgp = bm * sm * tm
    threads = 32 * bn * bm
    n_tgp = (n_out + per_tgp - 1) // per_tgp
    xin = x if mx.issubdtype(x.dtype, mx.floating) else x.astype(mx.float32)
    return _multirow_gemv_w16_kernel(
        inputs=[w16, xin],
        template=[("T", mx.float32), ("R", rows), ("IN", k), ("OUT", n_out), ("BM", bm), ("BN", bn),
                  ("SM", sm), ("SN", sn), ("TM", tm), ("TN", tn)],
        grid=(n_tgp * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, n_out)],
        output_dtypes=[mx.float32],
    )[0]


def multirow_gemv(w: mx.array, x: mx.array, widen: bool = False) -> mx.array:
    """``x @ w.T`` for ``x`` [R, K] (R small), each row bit-equal to the 1-row MLX gemv.

    VERDICT candidate (TASK native-mtp-exact-verify-a, R1; only the exact MTP verify calls
    it). MLX folds every batched M = 1 form into one M = R gemm, which is not bit-equal to
    the decode's gemv (max abs 0.125 on lm_head logits); this kernel is (R0 probe, all
    dense shapes incl. lm_head and the FP32 router), at about one M = R gemm's cost
    (lm_head R = 3: 0.88 ms vs 6.85 ms for 3 separate gemv calls).
    """
    global _multirow_gemv_kernel
    if _multirow_gemv_kernel is None:
        _multirow_gemv_kernel = mx.fast.metal_kernel(
            name="et_inkling2_multirow_gemv",
            input_names=["mat", "vec"],
            output_names=["out"],
            source=_MULTIROW_GEMV_SOURCE,
        )
    n_out, k = w.shape
    rows = x.shape[0]
    bm, bn, sm, sn, tm, tn = _gemv_params(n_out, k)
    per_tgp = bm * sm * tm
    threads = 32 * bn * bm
    n_tgp = (n_out + per_tgp - 1) // per_tgp
    # ``widen`` (TASK native-verify-glue-fusion-exact-a, R4): x narrower than w (bf16 rows, FP32
    # router) is read as is; the body's ``static_cast<float>(vec[...])`` is the exact widening.
    xin = x if (widen and x.dtype != w.dtype and w.dtype == mx.float32) else x.astype(w.dtype)
    return _multirow_gemv_kernel(
        inputs=[w, xin],
        template=[("T", w.dtype), ("R", rows), ("IN", k), ("OUT", n_out), ("BM", bm), ("BN", bn),
                  ("SM", sm), ("SN", sn), ("TM", tm), ("TN", tn)],
        grid=(n_tgp * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, n_out)],
        output_dtypes=[w.dtype],
    )[0]


# TASK native-verify-loop-mix-exact-a, R1: the loop-message mixing products ``x @ W`` with W
# [K, N] row-major FP32 copies of BF16 weights (``loop_down`` K = H, N = r; ``loop_gain_forget``
# K = r, N = 2H). MLX 0.32.4 runs them as ``gemv_t_float32_bm1_bn*_sm8_sn4_tm4_tn4`` (copied
# from mlx/include/mlx/backend/metal/kernels/gemv.h, ``GEMVTKernel::run`` with BM = 1, so no
# threadgroup reduction): output column c is owned by lanes (thrM, thrN) of one simdgroup, lane
# thrM accumulates K rows ``thrM * TM + i * blockM + tm`` (i outer, tm inner) as
# ``result += v * w`` in FP32, then ``simd_shuffle_down`` by SN * 4, SN * 2, SN * 1 lanes.
# This body keeps that per-column sequence (same lanes, same expressions, same order) and
# changes only the traffic: the weight is read as BF16 (widened in registers to the identical
# FP32 value), U iterations of weight loads are issued before their accumulates (MLX's per
# iteration threadgroup_barrier is dropped, so the loads overlap), and every (batch, row) of a
# call is one threadgroup row of a single dispatch (the exact verify's per-row calls, the
# Copy/Concatenate around them and the decode's call all become this one kernel body).
# Measured (one command buffer, real e1k verify/decode, runs/native-verify-loop-mix-exact-a/r0):
# all rows of a matrix in ONE threadgroup (one weight pass) was 1.7 ms/cycle SLOWER (too few
# loads in flight on cold weights); TN = 4 with U = 8 spills (+4.3 ms); TN 1-2 / U 4-12 all save
# ~1.1-1.25 ms per verify cycle and per decode step (sweeps gpu1cb-sweep1/2.json).
_LOOPMIX_GEMV_T_SOURCE = """
    constexpr int SM = 8;
    constexpr int SN = 4;
    constexpr int TM = 4;
    constexpr int blockM = SM * TM;
    constexpr int n_iter = K / blockM;
    const uint simd_lid = thread_index_in_simdgroup;
    const int thrM = int(simd_lid) / SN;
    const int thrN = int(simd_lid) % SN;
    const int sg = int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup);
    const int row = int(threadgroup_position_in_grid.y);
    const int b = row / R;
    const int out_col = sg * (SN * TN) + thrN * TN;
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;
    const device float* vecp = vec + size_t(row) * K;
    device float* outp = out + size_t(row) * N + out_col;

    thread float result[TN];
    for (int tn = 0; tn < TN; tn++) {
      result[tn] = 0;
    }
    int bm = thrM * TM;
    for (int i0 = 0; i0 < n_iter; i0 += U) {
      thread bfloat w[U][TM][TN];
      thread float vc[U][TM];
      for (int u = 0; u < U; u++) {
        for (int tm = 0; tm < TM; tm++) {
          const device bfloat* src = matp + size_t(bm + u * blockM + tm) * N;
          for (int tn = 0; tn < TN; tn++) {
            w[u][tm][tn] = src[tn];
          }
          vc[u][tm] = vecp[bm + u * blockM + tm];
        }
      }
      for (int u = 0; u < U; u++) {
        for (int tm = 0; tm < TM; tm++) {
          thread float inter[TN];
          for (int tn = 0; tn < TN; tn++) {
            inter[tn] = static_cast<float>(w[u][tm][tn]);
          }
          for (int tn = 0; tn < TN; tn++) {
            result[tn] += vc[u][tm] * inter[tn];
          }
        }
      }
      bm += U * blockM;
    }
    for (int tn = 0; tn < TN; tn++) {
      for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
        result[tn] += simd_shuffle_down(result[tn], SN * sm);
      }
    }
    if (thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        outp[tn] = result[tn];
      }
    }
"""
_loopmix_gemv_t_kernel = None
# Weight-load iterations issued before their accumulates (K = 2304: 72 iterations) and the
# output columns per lane. Neither changes a column's sequence: MLX's column order depends on
# SM and TM only (BM = 1), so TN only picks how many columns one lane carries.
_LOOPMIX_U = 8
_LOOPMIX_TN = 1


def loopmix_gemv_supported(x: mx.array, w16: mx.array) -> bool:
    """``x`` [B, R, K] FP32 and ``w16`` [B, K, N] BF16 with MLX's no-leftover gemv_t tiling."""
    if x.ndim != 3 or w16.ndim != 3 or x.dtype != mx.float32 or w16.dtype != mx.bfloat16:
        return False
    b, rows, k = x.shape
    return (
        w16.shape[0] == b and w16.shape[1] == k and k % 32 == 0
        and w16.shape[2] % 16 == 0 and 1 <= rows <= 16
    )


def loopmix_gemv_t(x: mx.array, w16: mx.array) -> mx.array:
    """``x @ w`` per batch for ``x`` [B, R, K] FP32 and ``w16`` [B, K, N] the BF16 copy of an
    FP32 weight holding BF16 values; every row bit-equal to MLX's batched M = 1 FP32 gemv_t.

    One dispatch for every (batch, row) of a call; each row runs the same per-column sequence
    as the single-row decode (its own threadgroup row), so the L-row exact verify and the
    1-row decode share one kernel body. VERDICT candidate (TASK native-verify-loop-mix-exact-a,
    R1; decode and exact-verify ``_mix_messages`` only, ``RUNTIME_V_MIX_BF16``). Prefill never
    calls it.
    """
    global _loopmix_gemv_t_kernel
    if _loopmix_gemv_t_kernel is None:
        _loopmix_gemv_t_kernel = mx.fast.metal_kernel(
            name="et_inkling2_loopmix_gemv_t",
            input_names=["mat", "vec"],
            output_names=["out"],
            source=_LOOPMIX_GEMV_T_SOURCE,
        )
    b, rows, k = x.shape
    n = w16.shape[2]
    n_iter = k // 32
    u = _LOOPMIX_U
    while n_iter % u:
        u //= 2
    tn = _LOOPMIX_TN
    sgs_total = n // (4 * tn)
    sgs = 4 if sgs_total % 4 == 0 else (2 if sgs_total % 2 == 0 else 1)
    return _loopmix_gemv_t_kernel(
        inputs=[w16, x],
        template=[("R", rows), ("K", k), ("N", n), ("U", u), ("TN", tn), ("SGS", sgs)],
        grid=(sgs_total * 32, b * rows, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(b, rows, n)],
        output_dtypes=[mx.float32],
    )[0]


# TASK native-verify-glue-fusion-exact-b, R2 (``model_impl.RUNTIME_G_LTAIL``): the loop-message
# tail of ``_mix_messages`` (decode and exact verify) as two launches instead of five. Stock, per
# mix: ``loopmix_gemv_t`` (down, both halves) -> Sum over the halves -> AsType bf16 -> AsType f32
# -> ``loopmix_gemv_t`` (gain/forget) -> compiled tanh mix. Each fused kernel pairs two simdgroups
# of one threadgroup: the down kernel runs the x half and the message half of the same output
# columns, the gates kernel the gain column j and the forget column H + j. Every simdgroup runs
# ``_LOOPMIX_GEMV_T_SOURCE``'s accumulate + shuffle text verbatim (sliced from it below, so a
# column's FP32 sequence is unit 2's, which is MLX's gemv_t); the partner's lane-0 values go
# through threadgroup memory behind one full-group barrier (KernelWiki msl-gemv two-level
# reduction; metal-memory-threadgroups: every thread reaches the barrier), then the epilogue
# applies the stock per-element ops in the stock order: ``(0 + x half) + message half`` (two-term
# Sum, commutative, init 0) and the bf16 round trip; ``tanh`` = ``metal::precise::tanh`` (MLX's
# Tanh) and ``(1 - forget) * x + gain * message`` copied from ``_PREFILL_MIX_TAIL_SOURCE`` with FP
# contraction off in that block only (the gemv keeps the default contraction its bit-equality
# was measured under). Prefill never calls them.
_LOOPMIX_ACC = _LOOPMIX_GEMV_T_SOURCE[
    _LOOPMIX_GEMV_T_SOURCE.index("    thread float result[TN];"):
    _LOOPMIX_GEMV_T_SOURCE.index("    if (thrM == 0) {")
]
_LOOPMIX_PAIR_HEAD = """
    constexpr int SM = 8;
    constexpr int SN = 4;
    constexpr int TM = 4;
    constexpr int blockM = SM * TM;
    constexpr int n_iter = K / blockM;
    threadgroup float partner[SGS * SN * TN];
    const uint simd_lid = thread_index_in_simdgroup;
    const int thrM = int(simd_lid) / SN;
    const int thrN = int(simd_lid) % SN;
    const int sgi = int(simdgroup_index_in_threadgroup);
    const int half_ = sgi / SGS;
    const int lsg = sgi - half_ * SGS;
    const int sg = int(threadgroup_position_in_grid.x) * SGS + lsg;
    const int prow = int(threadgroup_position_in_grid.y);
    const int lcol = lsg * (SN * TN) + thrN * TN;
"""
_LOOPMIX_PAIR_SWAP = """
    if (half_ == 1 && thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        partner[lcol + tn] = result[tn];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
# grid y = (pair p, row r) over [n, R]; half 0 = the x half (batch 2p), half 1 = the message half
# (batch 2p + 1) of the stacked [2n, R, K] input; out [n, R, N].
_LOOPMIX_DOWN_PAIR_SOURCE = _LOOPMIX_PAIR_HEAD + """
    const int p = prow / R;
    const int r_ = prow - p * R;
    const int b = 2 * p + half_;
    const int out_col = sg * (SN * TN) + thrN * TN;
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;
    const device float* vecp = vec + size_t(b * R + r_) * K;
""" + _LOOPMIX_ACC + _LOOPMIX_PAIR_SWAP + """
    if (half_ == 0 && thrM == 0) {
      device float* outp = out + size_t(prow) * N + out_col;
      for (int tn = 0; tn < TN; tn++) {
        // stock: low.reshape(n, 2, R, N).sum(axis=1) (init 0, the x half, the message half),
        // then AsType bf16, AsType f32
        float s = 0.0f;
        s = s + result[tn];
        s = s + partner[lcol + tn];
        outp[tn] = static_cast<float>(static_cast<bfloat>(s));
      }
    }
"""
# grid y = row over [n, R] (batch b = row / R); N = 2H; half 0 = gain columns [0, H), half 1 =
# forget columns [H, 2H); x / msg [n, B, L, H] FP32 views (strided reads); out [n, B, L, H].
_LOOPMIX_GATES_MIX_SOURCE = _LOOPMIX_PAIR_HEAD + """
    const int b = prow / R;
    const int jcol = sg * (SN * TN) + thrN * TN;
    const int out_col = half_ * HH + jcol;
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;
    const device float* vecp = vec + size_t(prow) * K;
""" + _LOOPMIX_ACC + _LOOPMIX_PAIR_SWAP + """
    if (half_ == 0 && thrM == 0) {
#pragma clang fp contract(off)
      const int L = int(x_shape[2]);
      const int ri = prow - b * R;
      const int bi = ri / L;
      const int li = ri - bi * L;
      for (int tn = 0; tn < TN; tn++) {
        const int ji = jcol + tn;
        // stock: gain = tanh(gates[..., :H]); forget = tanh(gates[..., H:])
        const float gain = metal::precise::tanh(result[tn]);
        const float forget = metal::precise::tanh(partner[lcol + tn]);
        const float xv = x[b * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2])
                           + ji * int(x_strides[3])];
        const float mv = msg[b * int(msg_strides[0]) + bi * int(msg_strides[1])
                             + li * int(msg_strides[2]) + ji * int(msg_strides[3])];
        // stock: (1.0 - forget) * x + gain * message, every op a separately rounded f32 op
        const float a = 1.0f - forget;
        const float bx = a * xv;
        const float c = gain * mv;
        out[size_t(prow) * HH + ji] = bx + c;
      }
    }
"""
_loopmix_tail_kernels: dict = {}


def _loopmix_tail_kernel(which: str):
    kern = _loopmix_tail_kernels.get(which)
    if kern is None:
        down = which == "down"
        kern = mx.fast.metal_kernel(
            name=f"et_inkling2_loopmix_{which}",
            input_names=["mat", "vec"] if down else ["mat", "vec", "x", "msg"],
            output_names=["out"],
            source=_LOOPMIX_DOWN_PAIR_SOURCE if down else _LOOPMIX_GATES_MIX_SOURCE,
            ensure_row_contiguous=down,
        )
        _loopmix_tail_kernels[which] = kern
    return kern


def _loopmix_launch(k: int, n_cols: int):
    """(U, TN, SGS, simdgroups) as ``loopmix_gemv_t`` picks them for K = k, N = n_cols."""
    u = _LOOPMIX_U
    while (k // 32) % u:
        u //= 2
    tn = _LOOPMIX_TN
    sgs_total = n_cols // (4 * tn)
    sgs = 4 if sgs_total % 4 == 0 else (2 if sgs_total % 2 == 0 else 1)
    return u, tn, sgs, sgs_total


def loopmix_tail_supported(z: mx.array, w_down: mx.array, w_gates: mx.array, x: mx.array,
                           message: mx.array) -> bool:
    """Predicates of ``loopmix_down_pair`` + ``loopmix_gates_mix`` (else the stock tail): GPU,
    ``loopmix_gemv_supported`` for both products, the down product's [2n] batches pairing into
    ``x`` / ``message`` [n, B, L, H] FP32 with B * L rows, and 32-bit offsets."""
    if mx.default_device() != mx.gpu or z.ndim != 3 or x.ndim != 4:
        return False
    n, bb, length, h = x.shape
    rows = bb * length
    r = w_down.shape[-1] if w_down.ndim == 3 else -1
    return (
        loopmix_gemv_supported(z, w_down)
        and z.shape[0] == 2 * n and z.shape[1] == rows and z.shape[2] == h
        and w_gates.ndim == 3 and w_gates.dtype == mx.bfloat16
        and tuple(w_gates.shape) == (n, r, 2 * h)
        and r % 32 == 0 and r % 16 == 0 and h % 16 == 0
        and tuple(message.shape) == tuple(x.shape)
        and x.dtype == mx.float32 and message.dtype == mx.float32
        and 4 * max(x.size, message.size, z.size) < (1 << 31)
    )


# TASK native-verify-small-kernel-latency-a, R1 (``model_impl.RUNTIME_V_LM_PERM``): the down kernel
# reading a once-permuted BF16 copy. R0 (runs/native-verify-small-kernel-latency-a/r0/price.json): the
# stock kernel is bound by its weight loads (a copy with the weight loads replaced by constants is
# 2.3x faster; removing the shuffle tree or the vector loads changes nothing; more threadgroups, deeper
# U, TN 2, staging the row in threadgroup memory and all R rows per threadgroup were neutral or
# slower). Each lane reads one 2-byte value per K row, 128 bytes apart. The permuted copy
#   P[b, g, j, t * 4 + cn, v] = W[b, (2 j + v / 4) * 32 + t * 4 + v % 4, g * 4 + cn],  v = 0..7
# puts lane (thrM t, thrN cn) of simdgroup g's K sequence (k = t * TM + i * blockM + tm, i outer,
# tm inner: the stock order) in 16-byte chunks, the 32 lanes of a chunk in 512 contiguous bytes.
# Only the load addresses change: every column keeps the stock per-lane FMA sequence (same values,
# same order, ``result += vc * inter``), the shuffle tree, the partner exchange and the epilogue.
_LOOPMIX_ACC_PERM = """
    thread float result[TN];
    for (int tn = 0; tn < TN; tn++) {
      result[tn] = 0;
    }
    constexpr int NJ = n_iter / 2;
    for (int j0 = 0; j0 < NJ; j0 += U) {
      thread uint4 wv[U];
      thread float vc[U][8];
      for (int u = 0; u < U; u++) {
        wv[u] = pp[(j0 + u) * 32];
        for (int v = 0; v < 8; v++) {
          vc[u][v] = vecp[thrM * TM + (2 * (j0 + u) + v / 4) * blockM + (v % 4)];
        }
      }
      for (int u = 0; u < U; u++) {
        for (int v = 0; v < 8; v++) {
          const uint wd = wv[u][v / 2];
          thread float inter[TN];
          inter[0] = (v % 2 == 0) ? as_type<float>(wd << 16) : as_type<float>(wd & 0xFFFF0000u);
          for (int tn = 0; tn < TN; tn++) {
            result[tn] += vc[u][v] * inter[tn];
          }
        }
      }
    }
    for (int tn = 0; tn < TN; tn++) {
      for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
        result[tn] += simd_shuffle_down(result[tn], SN * sm);
      }
    }
"""
_LOOPMIX_DOWN_MATP = "    const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n"
assert _LOOPMIX_DOWN_PAIR_SOURCE.count(_LOOPMIX_DOWN_MATP) == 1
assert _LOOPMIX_DOWN_PAIR_SOURCE.count(_LOOPMIX_ACC) == 1
_LOOPMIX_DOWN_PERM_SOURCE = _LOOPMIX_DOWN_PAIR_SOURCE.replace(
    _LOOPMIX_DOWN_MATP,
    "    const device uint4* pp = (const device uint4*)(mat) + (size_t(b) * (N / 4) + sg) * (K / 64) * 32"
    " + simd_lid;\n",
).replace(_LOOPMIX_ACC, _LOOPMIX_ACC_PERM)
_LOOPMIX_PERM_U = 6
_LOOPMIX_PERM_SGS = 2
_loopmix_perm_kernel = None


def loopmix_perm_supported(z: mx.array, w16: mx.array) -> bool:
    """``loopmix_down_pair_perm`` predicates: TN 1 launch, K a multiple of 64 * U (the chunked
    K sequence), N a multiple of 4 * SGS."""
    if w16.ndim != 3:
        return False
    k, n_cols = w16.shape[1], w16.shape[2]
    return (
        k % 64 == 0 and (k // 64) % _LOOPMIX_PERM_U == 0
        and n_cols % 4 == 0 and (n_cols // 4) % _LOOPMIX_PERM_SGS == 0
    )


def loopmix_perm_weight(w16: mx.array) -> mx.array:
    """[B, K, N] BF16 -> the [B, N / 4, K / 64, 32, 4] uint32 permuted copy (8 BF16 per lane chunk) read
    by ``loopmix_down_pair_perm``; a pure re-layout of the same BF16 values."""
    b, k, n = w16.shape
    ni = k // 32
    p = w16.reshape(b, ni // 2, 2, 8, 4, n // 4, 4).transpose(0, 5, 1, 3, 6, 2, 4)
    return mx.contiguous(p).reshape(b, n // 4, ni // 2, 32, 8).view(mx.uint32)


def loopmix_down_pair_perm(z: mx.array, w16: mx.array, perm: mx.array) -> mx.array:
    """``loopmix_down_pair(z, w16)`` read from ``perm = loopmix_perm_weight(w16)``; array_equal to it.
    VERDICT candidate default ON (TASK native-verify-small-kernel-latency-a, R1,
    ``model_impl.RUNTIME_V_LM_PERM``; decode and exact-verify ``_mix_messages`` only): 288/288 real
    decode/verify calls array_equal; GPU 11.72 -> 5.49 us per verify call, 11.01 -> 5.33 us per
    decode call (R0 ``perm_s2_u6``, -0.30 ms per verify cycle). VERDICT PASS, default ON (TASK
    native-verify-small-kernel-latency-b, paired R1 from scratch: e1k TPOT/256 +1.801 %, 5/5 pairs)."""
    global _loopmix_perm_kernel
    if _loopmix_perm_kernel is None:
        _loopmix_perm_kernel = mx.fast.metal_kernel(
            name="et_inkling2_loopmix_down_perm",
            input_names=["mat", "vec"],
            output_names=["out"],
            source=_LOOPMIX_DOWN_PERM_SOURCE,
        )
    b2, rows, k = z.shape
    n_cols = w16.shape[2]
    sgs_total = n_cols // 4
    sgs = _LOOPMIX_PERM_SGS
    return _loopmix_perm_kernel(
        inputs=[perm, z],
        template=[("R", rows), ("K", k), ("N", n_cols), ("U", _LOOPMIX_PERM_U), ("TN", 1), ("SGS", sgs)],
        grid=(sgs_total * 64, (b2 // 2) * rows, 1),
        threadgroup=(64 * sgs, 1, 1),
        output_shapes=[(b2 // 2, rows, n_cols)],
        output_dtypes=[mx.float32],
    )[0]


def loopmix_down_pair(z: mx.array, w16: mx.array) -> mx.array:
    """``loopmix_gemv_t(z, w16).reshape(n, 2, R, N).sum(1).astype(bf16).astype(f32)`` in one
    launch for ``z`` [2n, R, K] FP32 and ``w16`` [2n, K, N] BF16; returns [n, R, N] FP32,
    array_equal to that stock chain. VERDICT candidate default ON (TASK native-verify-glue-fusion-
    exact-b, R2, with ``loopmix_gates_mix``: 2688/2688 calls array_equal, -144 primitives per exact
    verify, e1k TPOT +2.95 % paired 5/5; decode and exact-verify ``_mix_messages`` only,
    ``model_impl.RUNTIME_G_LTAIL``)."""
    b2, rows, k = z.shape
    n_cols = w16.shape[2]
    u, tn, sgs, sgs_total = _loopmix_launch(k, n_cols)
    return _loopmix_tail_kernel("down")(
        inputs=[w16, z],
        template=[("R", rows), ("K", k), ("N", n_cols), ("U", u), ("TN", tn), ("SGS", sgs)],
        grid=(sgs_total * 64, (b2 // 2) * rows, 1),
        threadgroup=(64 * sgs, 1, 1),
        output_shapes=[(b2 // 2, rows, n_cols)],
        output_dtypes=[mx.float32],
    )[0]


def loopmix_gates_mix(low: mx.array, w16: mx.array, x: mx.array, message: mx.array,
                      sgs: int | None = None) -> mx.array:
    """``gates = loopmix_gemv_t(low, w16)``, then ``(1 - tanh(gates[..., H:])) * x +
    tanh(gates[..., :H]) * message`` in one launch for ``low`` [n, R, K] FP32, ``w16`` [n, K, 2H]
    BF16 and ``x`` / ``message`` [n, B, L, H] FP32 (views fine); returns a contiguous
    [n, B, L, H] FP32 array, array_equal to that stock chain. VERDICT candidate default ON (TASK
    native-verify-glue-fusion-exact-b, R2, see ``loopmix_down_pair``; ``model_impl.RUNTIME_G_LTAIL``).

    ``sgs`` (TASK native-verify-small-kernel-latency-a, R4, ``model_impl.RUNTIME_V_GATES_SGS8``): the
    simdgroups per half in one threadgroup; it only groups columns into threadgroups (a column's
    lanes, sequence and partner are unchanged). VERDICT NOT RUN (default off): 288/288 real decode/verify
    calls array_equal at SGS 8; GPU 6.40 -> 5.38 us per verify call, 4.07 -> 3.87 us per decode call (R0),
    -0.049 ms per verify cycle, below the paired protocol's resolution, so not paired or enabled."""
    n, rows, k = low.shape
    h = x.shape[-1]
    u, tn, sgs0, sgs_half = _loopmix_launch(k, h)
    sgs = sgs if (sgs and sgs_half % sgs == 0) else sgs0
    return _loopmix_tail_kernel("gates")(
        inputs=[w16, low, x, message],
        template=[("R", rows), ("K", k), ("N", 2 * h), ("HH", h), ("U", u), ("TN", tn),
                  ("SGS", sgs)],
        grid=(sgs_half * 64, n * rows, 1),
        threadgroup=(64 * sgs, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[mx.float32],
    )[0]


# TASK native-verify-loop-mix-exact-a, R2: the looped passes' stacked in_proj ``xs @ W.T`` (xs
# [3, L, H] BF16, W [N, H] BF16). The single-token decode's [3, 1, H] call is an M = 3 gemm that
# MLX 0.32.4 runs as ``gemv_wide_bfloat16_nv3_kl32`` (named in the T1 shader timeline,
# runs/native-s3-kernel-attribution-a); the exact verify reproduces it with one such call per
# row. Body copied from mlx/include/mlx/backend/metal/kernels/gemv.h ``GemvWide::run`` with
# k_lanes = 32 (one output row per simdgroup, unroll 8, FP32 accumulate): lane k accumulates
# ``acc = sum_i dot(w4[base + 32 i + k], x4[...])`` (i = 0..7 in order) into ``result += acc``
# per 256-float4 block, then the tail ``result += dot(...)`` for idx = n_main + k, +32, ...,
# then ``simd_shuffle_down`` by 16, 8, 4, 2, 1 and one cast to T. A vector's sequence does not
# depend on how many vectors share the threadgroup (``vecs_per_tg``), so all 3L vectors of a
# verify run in ONE weight pass, each bit-equal to the decode's call. RPS consecutive rows per
# simdgroup only change which lanes are busy, never a row's sequence.
# Measured (runs/native-verify-loop-mix-exact-a/r2/kprobe.json, 8 rotating 39.6 MB weights, us per
# call): MLX per-row L = 3 trio + concat 98; this kernel V = 9 at SGS/RPS 4/1 41.8, 2/2 39.1,
# 4/2 39.2, 8/1 42.7, RPS 4 ~275 (spills); MLX decode M = 3 38-40 vs V = 3 35-39. Default 4/1 is
# the measured-in-model shape (r2/gpu1cb.json, r2/paired-ab.json).
_WIDE_GEMV_SOURCE = """
    constexpr int KL = 32;
    constexpr int UNR = 8;
    constexpr int n_v4 = K / 4;
    constexpr int n_main = n_v4 - n_v4 % (KL * UNR);
    const int k_lane = int(thread_index_in_simdgroup);
    const int row0 = (int(threadgroup_position_in_grid.x) * SGS
                      + int(simdgroup_index_in_threadgroup)) * RPS;
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)xv;
    const device vec<T, 4>* w4[RPS];
    for (int r = 0; r < RPS; r++) {
      const int row = min(row0 + r, N - 1);
      w4[r] = (const device vec<T, 4>*)(mat + size_t(row) * K);
    }
    float result[RPS][V];
    for (int r = 0; r < RPS; r++) {
      for (int v = 0; v < V; v++) {
        result[r][v] = 0;
      }
    }
    for (int base = 0; base < n_main; base += KL * UNR) {
      vec<float, 4> wf[RPS][UNR];
      for (int r = 0; r < RPS; r++) {
        for (int i = 0; i < UNR; i++) {
          wf[r][i] = vec<float, 4>(w4[r][base + i * KL + k_lane]);
        }
      }
      for (int v = 0; v < V; v++) {
        float acc[RPS];
        for (int r = 0; r < RPS; r++) {
          acc[r] = 0;
        }
        for (int i = 0; i < UNR; i++) {
          const vec<float, 4> xf = vec<float, 4>(x4[v * n_v4 + base + i * KL + k_lane]);
          for (int r = 0; r < RPS; r++) {
            acc[r] += dot(wf[r][i], xf);
          }
        }
        for (int r = 0; r < RPS; r++) {
          result[r][v] += acc[r];
        }
      }
    }
    for (int idx = n_main + k_lane; idx < n_v4; idx += KL) {
      vec<float, 4> wf[RPS];
      for (int r = 0; r < RPS; r++) {
        wf[r] = vec<float, 4>(w4[r][idx]);
      }
      for (int v = 0; v < V; v++) {
        const vec<float, 4> xf = vec<float, 4>(x4[v * n_v4 + idx]);
        for (int r = 0; r < RPS; r++) {
          result[r][v] += dot(wf[r], xf);
        }
      }
    }
    for (int r = 0; r < RPS; r++) {
      for (int v = 0; v < V; v++) {
        for (ushort off = KL / 2; off >= 1; off >>= 1) {
          result[r][v] += simd_shuffle_down(result[r][v], off);
        }
      }
    }
    if (k_lane == 0) {
      for (int r = 0; r < RPS; r++) {
        if (row0 + r < N) {
          for (int v = 0; v < V; v++) {
            out[size_t(v) * N + row0 + r] = static_cast<T>(result[r][v]);
          }
        }
      }
    }
"""
_wide_gemv_kernel = None
# Simdgroups per threadgroup and rows per simdgroup (launch shape only; see above).
WIDE_GEMV_SGS = 4
WIDE_GEMV_RPS = 1


def wide_gemv_supported(w: mx.array, x: mx.array) -> bool:
    """``x`` [V, K] and ``w`` [N, K], both BF16 and row-contiguous-able, with K a multiple of 4
    and V small (the 3L vectors of a looped-pass verify)."""
    return (
        w.ndim == 2 and x.ndim == 2 and w.dtype == mx.bfloat16 and x.dtype == mx.bfloat16
        and w.shape[1] == x.shape[1] and x.shape[1] % 4 == 0 and 1 <= x.shape[0] <= 16
    )


def wide_gemv(w: mx.array, x: mx.array, sgs: int | None = None, rps: int | None = None) -> mx.array:
    """``x @ w.T`` for ``x`` [V, K], each row bit-equal to MLX 0.32.4's ``gemv_wide`` (k_lanes
    32) row of an M = 3 call (the decode's looped-pass in_proj), every vector in one dispatch.

    VERDICT candidate (TASK native-verify-loop-mix-exact-a, R2; exact verify's looped-pass
    in_proj only, ``RUNTIME_V_INPROJ_WIDE``). Prefill never calls it.
    """
    global _wide_gemv_kernel
    if _wide_gemv_kernel is None:
        _wide_gemv_kernel = mx.fast.metal_kernel(
            name="et_inkling2_wide_gemv",
            input_names=["mat", "xv"],
            output_names=["out"],
            source=_WIDE_GEMV_SOURCE,
        )
    n, k = w.shape
    v = x.shape[0]
    sgs = WIDE_GEMV_SGS if sgs is None else sgs
    rps = WIDE_GEMV_RPS if rps is None else rps
    per_tg = sgs * rps
    n_tg = (n + per_tg - 1) // per_tg
    return _wide_gemv_kernel(
        inputs=[w, x],
        template=[("T", w.dtype), ("V", v), ("K", k), ("N", n), ("SGS", sgs), ("RPS", rps)],
        grid=(n_tg * 32 * sgs, 1, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(v, n)],
        output_dtypes=[w.dtype],
    )[0]


# TASK native-mtp-exact-verify-a, R1b: exact multi-row decode attention. Pass 1 and pass 2
# are copies of MLX 0.32.4's ``sdpa_vector_2pass_1`` (TK = 4, float mask, sinks) and
# ``sdpa_vector_2pass_2`` (backend/metal/kernels/sdpa_vector.h) with the per-row inputs of
# ``_decode_attention`` at row t's position: its own key range (``[0, s_t)`` full, the last
# ``window`` keys sliding), its own key count N_t, its own sink logits and its rel-bias mask
# (built in-kernel from ``rel``: distance d < R -> rel[t, h, d], else 0, the same bf16
# values the decode materializes). Every (head, row) simdgroup runs the decode's exact
# arithmetic sequence for the same ``blocks``; all rows of a KV head share one grid, so the
# KV is streamed once per verify instead of once per row.
_XATTN_PASS1 = """
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    constexpr int TK = 4;
    typedef float U;
    thread U qv[qk_per_thread];
    thread U o[v_per_thread] = {0};

    const int kv_head_idx = threadgroup_position_in_grid.x;
    const int r = threadgroup_position_in_grid.y;
    const int block_idx = threadgroup_position_in_grid.z;
    const int g = thread_position_in_threadgroup.y;
    const uint simd_lid = thread_index_in_simdgroup;
    const int h = GQA * kv_head_idx + g;
    const int s_r = dims[0] + r + 1;
    const int lo = WINDOW > 0 ? max(0, s_r - WINDOW) : 0;
    const int N = s_r - lo;
    const int o_offset = h * L + r;

    const device T* queries = q + o_offset * D + simd_lid * qk_per_thread;
    const device T* keys = k + kv_head_idx * k_strides[1] + (lo + block_idx) * k_strides[2]
        + simd_lid * qk_per_thread;
    const device T* values = v + kv_head_idx * v_strides[1] + (lo + block_idx) * v_strides[2]
        + simd_lid * v_per_thread;
    const device T* relp = rel + (r * HQ + h) * R;
    device T* outp = partials + o_offset * BLOCKS * D + block_idx * D + simd_lid * v_per_thread;

    for (int i = 0; i < qk_per_thread; i++) {
      qv[i] = static_cast<U>(scale[0]) * queries[i];
    }
    U max_score = Limits<U>::finite_min;
    U sum_exp_score = 0;
    if (block_idx == 0) {
      max_score = static_cast<U>(sinks[r * HQ + h]);
      sum_exp_score = 1;
    }
    const int stride_k_tok = BLOCKS * int(k_strides[2]);
    const int stride_v_tok = BLOCKS * int(v_strides[2]);

    int i = block_idx;
    for (; i + (TK - 1) * BLOCKS < N; i += BLOCKS * TK) {
      T k_reg[TK][qk_per_thread];
      T v_reg[TK][v_per_thread];
      for (int t = 0; t < TK; t++) {
        const device T* kp = keys + t * stride_k_tok;
        for (int j = 0; j < qk_per_thread; j++) {
          k_reg[t][j] = kp[j];
        }
      }
      for (int t = 0; t < TK; t++) {
        const device T* vp = values + t * stride_v_tok;
        for (int j = 0; j < v_per_thread; j++) {
          v_reg[t][j] = vp[j];
        }
      }
      for (int t = 0; t < TK; t++) {
        int ii = i + t * BLOCKS;
        int dd = N - 1 - ii;
        T fm = dd < R ? relp[dd] : T(0);
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) {
          score += qv[j] * static_cast<U>(k_reg[t][j]);
        }
        score = simd_sum(score);
        score += static_cast<U>(fm);
        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < v_per_thread; j++) {
          o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
        }
      }
      keys += TK * stride_k_tok;
      values += TK * stride_v_tok;
    }
    for (; i < N; i += BLOCKS) {
      int dd = N - 1 - i;
      T fm = dd < R ? relp[dd] : T(0);
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv[j] * keys[j];
      }
      score = simd_sum(score);
      score += fm;
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
      keys += stride_k_tok;
      values += stride_v_tok;
    }
    if (simd_lid == 0) {
      sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
      maxs[o_offset * BLOCKS + block_idx] = max_score;
    }
    for (int j = 0; j < v_per_thread; j++) {
      outp[j] = static_cast<T>(o[j]);
    }
"""
_XATTN_PASS2 = """
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;
    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];
    const int q_offset = threadgroup_position_in_grid.x;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const device T* pp = partials + q_offset * BLOCKS * D + simd_gid * D + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;
    device T* op = out + q_offset * D + simd_gid * elem_per_thread;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
      max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
      U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
      sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
      U factor = fast::exp(mp[simd_gid] - max_score);
      for (int i = 0; i < elem_per_thread; i++) {
        o[i] += factor * static_cast<U>(pp[i]);
      }
      mp += BN;
      sp += BN;
      pp += BN * D;
    }
    for (int i = 0; i < elem_per_thread; i++) {
      outputs[simd_lid * BD + simd_gid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
      o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
      for (int i = 0; i < elem_per_thread; i++) {
        op[i] = static_cast<T>(o[i]);
      }
    }
"""
# TASK native-verify-attention-exact-a, R1 ("rows in one threadgroup"): the same pass-1 body
# with the L verify rows of one (KV head, block) moved from L threadgroups into one threadgroup
# of GQA * L simdgroups. Only the two lines that derive the row and the q head from the thread
# position change; every simdgroup runs the identical per-key sequence on the identical
# addresses. Base: L threadgroups per (KV head, block) on different cores each stream that
# block's K/V from DRAM (R0, runs/native-verify-attention-exact-a/r0/price-attn.json); here the
# L rows' loads of a full layer are the same addresses inside one threadgroup and share its
# cache, so a full-layer verify reads K/V about once instead of about L times.
_XATTN_ROW_LINE = "    const int r = threadgroup_position_in_grid.y;\n"
_XATTN_HEAD_LINE = "    const int g = thread_position_in_threadgroup.y;\n"
assert _XATTN_PASS1.count(_XATTN_ROW_LINE) == 1 and _XATTN_PASS1.count(_XATTN_HEAD_LINE) == 1
_XATTN_PASS1_ROWS = _XATTN_PASS1.replace(
    _XATTN_ROW_LINE, "    const int r = thread_position_in_threadgroup.y / GQA;\n"
).replace(_XATTN_HEAD_LINE, "    const int g = thread_position_in_threadgroup.y % GQA;\n")
# TASK native-verify-glue-fusion-exact-b, R1 (``model_impl.RUNTIME_G_XSTRIDE``, default OFF, VERDICT
# REJECTED: no critical-path saving, slower on long KV; see model_impl): pass 1 reads q, rel
# and the sinks in place through their strides (the compiled ``_pre`` hands them over as views:
# q a head-major transpose of the clip output, the sinks a column slice of the projection), so
# the three ``mx.contiguous`` copies before every verify attention go away. Only the address
# arithmetic of those three loads changes; every loaded value, the key order and every
# arithmetic step are the same, so the output is bit-identical to the contiguous-input kernel.
_XATTN_STRIDED = (
    ("    const device T* queries = q + o_offset * D + simd_lid * qk_per_thread;\n",
     "    const device T* queries = q + h * q_strides[1] + r * q_strides[2]\n"
     "        + simd_lid * qk_per_thread * q_strides[3];\n"),
    ("    const device T* relp = rel + (r * HQ + h) * R;\n",
     "    const device T* relp = rel + r * rel_strides[1] + h * rel_strides[2];\n"),
    ("      qv[i] = static_cast<U>(scale[0]) * queries[i];\n",
     "      qv[i] = static_cast<U>(scale[0]) * queries[i * q_strides[3]];\n"),
    ("      max_score = static_cast<U>(sinks[r * HQ + h]);\n",
     "      max_score = static_cast<U>(sinks[r * sinks_strides[1] + h * sinks_strides[2]]);\n"),
    ("        T fm = dd < R ? relp[dd] : T(0);\n",
     "        T fm = dd < R ? relp[dd * rel_strides[3]] : T(0);\n"),
    ("      T fm = dd < R ? relp[dd] : T(0);\n",
     "      T fm = dd < R ? relp[dd * rel_strides[3]] : T(0);\n"),
)


def _xattn_strided(src: str) -> str:
    for old, new in _XATTN_STRIDED:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


_XATTN_PASS1_S = _xattn_strided(_XATTN_PASS1)
_XATTN_PASS1_ROWS_S = _xattn_strided(_XATTN_PASS1_ROWS)
# TASK native-verify-attention-e100k-a, R1 (``model_impl.RUNTIME_V_XATTN_STAGE``; full-attention
# verify visits only): ``_XATTN_PASS1_ROWS`` with TK = 8 keys per register tile and the TK keys'
# ``simd_sum``s done as one transpose-reduce on ``simd_sum``'s own tree. Measured on this GPU
# (runs/native-verify-attention-e100k-a/r0/simdsum-probe.json, 6.3M lanes, 0 mismatches):
# ``simd_sum(x)`` == the xor butterfly with offsets 1, 2, 4, 8, 16, bit for bit (``xattn_xr_supported``
# re-checks that on the running device before the kernel is used). At level ``lev`` of that tree a
# lane adds v(l) + v(l ^ 2^lev); here, while a lane still holds c > 1 key partials, it keeps the
# half picked by its lane bit and sends the other half to its partner (which keeps the opposite
# half), so every add has the operands of the per-key tree; with one value left the plain butterfly
# continues and each key's sum is broadcast from the lane holding it (bit-reversed key index).
# Per key, everything else is the production sequence (same ``qk_per_thread`` dot in the same
# order, rel-bias add, online max / ``fast::exp`` / sum, ``o = o * factor + exp * v``, key order,
# tail loop with ``simd_sum``, block mapping, pass 2), so the output is bit-identical. R0 (real
# e100k verify K/V, 24/24 visits array_equal incl. pass 2): 8 chained full visits 5.221 -> 4.406 ms
# (1.185x); the TASK's threadgroup-staging variants were exact but 0.82-0.95x (the kernel is
# compute-bound: shuffles, not DRAM; runs/native-verify-attention-e100k-a/r0/price.json).
_XATTN_XR_TK = 8
_XATTN_XR_OLD = """      for (int t = 0; t < TK; t++) {
        int ii = i + t * BLOCKS;
        int dd = N - 1 - ii;
        T fm = dd < R ? relp[dd] : T(0);
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) {
          score += qv[j] * static_cast<U>(k_reg[t][j]);
        }
        score = simd_sum(score);
        score += static_cast<U>(fm);
"""


def _xattn_xr_reduce(tk: int, ind: str = "      ") -> str:
    """MSL for the transpose-reduce of ``sc[0..tk)`` (simd_sum's xor 1, 2, 4, 8, 16 tree per key);
    leaves every key's full sum in ``sc[t]`` on every lane."""
    k = tk.bit_length() - 1
    assert 1 << k == tk and tk <= 32
    out, cur = [], [f"sc[{t}]" for t in range(tk)]
    for lev in range(k):
        m, h = 1 << lev, len(cur) // 2
        out.append(f"{ind}const bool xb{lev} = (simd_lid & {m}u) != 0;")
        for u in range(h):
            out.append(f"{ind}const U x{lev}_{u} = (xb{lev} ? {cur[u + h]} : {cur[u]})"
                       f" + simd_shuffle_xor(xb{lev} ? {cur[u]} : {cur[u + h]}, {m});")
        cur = [f"x{lev}_{u}" for u in range(h)]
    out.append(f"{ind}U xr = {cur[0]};")
    for lev in range(k, 5):
        out.append(f"{ind}xr = xr + simd_shuffle_xor(xr, {1 << lev});")
    for t in range(tk):
        lane = int(format(t, f"0{k}b")[::-1], 2) if k else 0
        out.append(f"{ind}sc[{t}] = simd_shuffle(xr, {lane});")
    return "\n".join(out) + "\n"


assert _XATTN_PASS1_ROWS.count(_XATTN_XR_OLD) == 1
assert _XATTN_PASS1_ROWS.count("    constexpr int TK = 4;\n") == 1
_XATTN_PASS1_ROWS_XR = _XATTN_PASS1_ROWS.replace(
    "    constexpr int TK = 4;\n", f"    constexpr int TK = {_XATTN_XR_TK};\n"
).replace(
    _XATTN_XR_OLD,
    "      U sc[TK];\n"
    "      for (int t = 0; t < TK; t++) {\n"
    "        U score = 0;\n"
    "        for (int j = 0; j < qk_per_thread; j++) {\n"
    "          score += qv[j] * static_cast<U>(k_reg[t][j]);\n"
    "        }\n"
    "        sc[t] = score;\n"
    "      }\n"
    + _xattn_xr_reduce(_XATTN_XR_TK)
    + "      for (int t = 0; t < TK; t++) {\n"
    "        int ii = i + t * BLOCKS;\n"
    "        int dd = N - 1 - ii;\n"
    "        T fm = dd < R ? relp[dd] : T(0);\n"
    "        U score = sc[t];\n"
    "        score += static_cast<U>(fm);\n",
)
# Device check for the tree identity above: 32 x 8192 lanes of wide-range floats made from the
# thread index (no RNG state touched); per lane 1 if ``simd_sum`` differs from the butterfly.
_XATTN_XR_PROBE = """
    uint gid = thread_position_in_grid.x;
    uint hsh = gid * 2654435761u + 0x9e3779b9u;
    hsh ^= hsh >> 15; hsh *= 2246822519u; hsh ^= hsh >> 13;
    float x = (float(hsh & 0xffffu) / 65536.0f - 0.5f) * metal::exp2(float(int((hsh >> 16) % 40u)) - 20.0f);
    float s0 = simd_sum(x);
    float b = x;
    b = b + simd_shuffle_xor(b, 1);
    b = b + simd_shuffle_xor(b, 2);
    b = b + simd_shuffle_xor(b, 4);
    b = b + simd_shuffle_xor(b, 8);
    b = b + simd_shuffle_xor(b, 16);
    out[gid] = (as_type<uint>(s0) == as_type<uint>(b)) ? 0 : 1;
"""
_xattn_xr_ok = None


def xattn_xr_supported() -> bool:
    """True when this device's ``simd_sum`` is bit-identical to the xor 1, 2, 4, 8, 16 butterfly
    (the precondition of ``_XATTN_PASS1_ROWS_XR``'s exactness); probed once per process (eager,
    one tiny kernel)."""
    global _xattn_xr_ok
    if _xattn_xr_ok is None:
        n = 32 * 8192
        probe = mx.fast.metal_kernel(name="et_inkling2_xattn_xr_probe", input_names=["dummy"],
                                     output_names=["out"], source=_XATTN_XR_PROBE)
        bad = probe(inputs=[mx.zeros((1,), dtype=mx.uint32)], template=[], grid=(n, 1, 1),
                    threadgroup=(256, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.uint32])[0]
        _xattn_xr_ok = int(mx.sum(bad).item()) == 0
    return _xattn_xr_ok
# R1a (``model_impl.RUNTIME_G_XGATE``): pass 2 with the attention output gate as its epilogue. Stock, after the
# attention: ``Inkling2Attention.output`` = ``(out.transpose(0, 2, 1, 3).reshape(1, L, Hq * D)
# .astype(f32) * sigmoid(gate.astype(f32))).astype(gate.dtype)``, one compiled elementwise kernel
# (``CompiledAsTypeAsTypeSigmoidMultiplyAsType``). Here the T-rounded pass-2 value is widened back to
# f32 and gated with the same per-element ops in the same order (the stock Sigmoid body, as
# ``_PREFILL_GATE_OUT_SOURCE``; the gating has no contractible a * b + c), written straight into the
# [L, Hq * D] row layout ``o_proj`` reads. The pass-2 reduction above it is untouched.
_XATTN_P2_WRITE = """    if (simd_lid == 0) {
      for (int i = 0; i < elem_per_thread; i++) {
        op[i] = static_cast<T>(o[i]);
      }
    }
"""
_XATTN_P2_GATE_WRITE = """    if (simd_lid == 0) {
      const int hh = q_offset / L;
      const int rr = q_offset - hh * L;
      for (int i = 0; i < elem_per_thread; i++) {
        const int c = hh * D + simd_gid * elem_per_thread + i;
        // stock: attention output rounded to T, then AsType(f32)
        const float ov = static_cast<float>(static_cast<T>(o[i]));
        const float gv = static_cast<float>(gate[rr * gate_strides[1] + c * gate_strides[2]]);
        // stock Sigmoid (f32): y = 1 / (1 + precise::exp(|x|)); x < 0 ? y : 1 - y
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
        const float sg = (gv < 0) ? y : 1.0f - y;
        // stock: Multiply (f32), AsType(gate.dtype)
        out[rr * (HQ * D) + c] = static_cast<GT>(ov * sg);
      }
    }
"""
assert _XATTN_PASS2.count(_XATTN_P2_WRITE) == 1
_XATTN_PASS2_GATE = _XATTN_PASS2.replace(
    "    device T* op = out + q_offset * D + simd_gid * elem_per_thread;\n", ""
).replace(_XATTN_P2_WRITE, _XATTN_P2_GATE_WRITE)
_xattn_kernels: dict = {}


def _xattn_kernel(which: str):
    kern = _xattn_kernels.get(which)
    if kern is None:
        if which in ("p1", "p1rows", "p1s", "p1rows_s", "p1rows_xr"):
            src = {"p1": _XATTN_PASS1, "p1rows": _XATTN_PASS1_ROWS, "p1s": _XATTN_PASS1_S,
                   "p1rows_s": _XATTN_PASS1_ROWS_S, "p1rows_xr": _XATTN_PASS1_ROWS_XR}[which]
            kern = mx.fast.metal_kernel(
                name="et_inkling2_xattn_pass1" + {"p1": "", "p1rows": "_rows", "p1s": "_s",
                                                  "p1rows_s": "_rows_s", "p1rows_xr": "_rows_xr"}[which],
                input_names=["q", "k", "v", "rel", "sinks", "scale", "dims"],
                output_names=["partials", "sums", "maxs"],
                source=src,
                ensure_row_contiguous=False,
            )
        elif which == "p2gate":
            kern = mx.fast.metal_kernel(
                name="et_inkling2_xattn_pass2_gate",
                input_names=["partials", "sums", "maxs", "gate"],
                output_names=["out"],
                source=_XATTN_PASS2_GATE,
                ensure_row_contiguous=False,
            )
        else:
            kern = mx.fast.metal_kernel(
                name="et_inkling2_xattn_pass2",
                input_names=["partials", "sums", "maxs"],
                output_names=["out"],
                source=_XATTN_PASS2,
            )
        _xattn_kernels[which] = kern
    return kern


def xattn_gate_supported(q: mx.array, gate: mx.array) -> bool:
    """Predicates of ``verify_attention_exact(..., gate=)``: a [1, L, Hq * D] floating gate for
    the [1, Hq, L, D] verify queries."""
    _, hq, length, d = q.shape
    return (
        gate.ndim == 3
        and gate.shape[0] == 1
        and gate.shape[1] == length
        and gate.shape[2] == hq * d
        and mx.issubdtype(gate.dtype, mx.floating)
    )


def verify_attention_exact(q, keys, values, rel, sink, *, scale, window, base, blocks,
                           rows_in_tg=False, strided=False, gate=None, xr=False):
    """Rows t = 0..L-1 of an MTP verify, each equal to ``_decode_attention`` at key count
    ``base + t + 1`` (MLX's 2-pass route with ``blocks`` partitions).

    q: [1, Hq, L, D]; keys/values: views of the request's KV buffer (rows already
    published), any key length >= base + L; rel: [1, L, Hq, R]; sink: [1, L, Hq];
    ``base`` the key count before the verify rows (an int; passed as data). Returns
    [1, Hq, L, D].

    ``rows_in_tg`` (TASK native-verify-attention-exact-a, R1; ``model_impl.RUNTIME_V_XATTN_ROWS``):
    pass 1 runs the L rows of one (KV head, block) as GQA * L simdgroups of one threadgroup
    (``_XATTN_PASS1_ROWS``) instead of L threadgroups; per-simdgroup code, key order, block
    mapping and pass 2 unchanged, so the output is bit-identical (verified per visit and per
    verify cycle: runs/native-verify-attention-exact-a/r1/). VERDICT candidate (R1).

    ``gate`` (TASK native-verify-glue-fusion-exact-b, R1a; ``model_impl.RUNTIME_G_XGATE``): a
    [1, L, Hq * D] gate (``xattn_gate_supported``) makes pass 2 return ``Inkling2Attention.output``'s
    gated [1, L, Hq * D] input instead of the [1, Hq, L, D] attention output; array_equal to the
    stock sequence (runs/native-verify-glue-fusion-exact-b/r1a/). VERDICT candidate (R1a).
    ``strided`` (R1; ``model_impl.RUNTIME_G_XSTRIDE``): pass 1 reads q, rel and sink in place
    through their strides (no ``mx.contiguous`` copies); array_equal, but VERDICT REJECTED (no
    paired gain beyond the gate, slower on long KV; runs/native-verify-glue-fusion-exact-b/r1/).

    ``xr`` (TASK native-verify-attention-e100k-a, R1; ``model_impl.RUNTIME_V_XATTN_STAGE``): full-attention
    visits (``window == 0``) with ``rows_in_tg`` and contiguous inputs run pass 1 as
    ``_XATTN_PASS1_ROWS_XR`` (TK = 8, the TK keys' ``simd_sum``s as one transpose-reduce on
    ``simd_sum``'s own tree) when ``xattn_xr_supported()``; sliding visits and every other case keep
    the kernel above. Bit-identical (runs/native-verify-attention-e100k-a/r0/, r1/). VERDICT candidate (R1).
    """
    _, hq, length, d = q.shape
    hkv = keys.shape[1]
    r = rel.shape[-1]
    gqa = hq // hkv
    rows_in_tg = bool(rows_in_tg) and 32 * gqa * length <= 1024
    if strided:
        p1 = _xattn_kernel("p1rows_s" if rows_in_tg else "p1s")
        ins = [q, keys, values, rel, sink]
    else:
        use_xr = bool(xr) and rows_in_tg and int(window) == 0 and xattn_xr_supported()
        p1 = _xattn_kernel("p1rows_xr" if use_xr else ("p1rows" if rows_in_tg else "p1"))
        ins = [mx.contiguous(q), keys, values, mx.contiguous(rel), mx.contiguous(sink)]
    partials, sums, maxs = p1(
        inputs=ins + [mx.array([scale], dtype=mx.float32), mx.array([base], dtype=mx.int32)],
        template=[("T", q.dtype), ("D", d), ("HQ", hq), ("GQA", gqa), ("L", length),
                  ("R", r), ("WINDOW", int(window)), ("BLOCKS", int(blocks))],
        grid=(32 * hkv, gqa * length, int(blocks)),
        threadgroup=(32, gqa * length if rows_in_tg else gqa, 1),
        output_shapes=[(hq * length, int(blocks), d), (hq * length, int(blocks)),
                       (hq * length, int(blocks))],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    if gate is not None:
        return _xattn_kernel("p2gate")(
            inputs=[partials, sums, maxs, gate],
            template=[("T", q.dtype), ("GT", gate.dtype), ("D", d), ("HQ", hq), ("L", length),
                      ("BLOCKS", int(blocks))],
            grid=(hq * length * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(1, length, hq * d)],
            output_dtypes=[gate.dtype],
        )[0]
    p2 = _xattn_kernel("p2")
    out = p2(
        inputs=[partials, sums, maxs],
        template=[("T", q.dtype), ("D", d), ("BLOCKS", int(blocks))],
        grid=(hq * length * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(hq * length, d)],
        output_dtypes=[q.dtype],
    )[0]
    return out.reshape(1, hq, length, d)


_ROUTER_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    constexpr uint PER = E / 32;
    float sc[PER];
    float key[PER];
    for (uint j = 0; j < PER; ++j) {
        uint e = lane + 32 * j;
        float s = 1.0f / (1.0f + metal::exp(-logits[row * E + e]));
        sc[j] = s;
        key[j] = s + bias[e];
    }
    float picked[K];
    uint chosen[K];
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint bj = 0;
        for (uint j = 0; j < PER; ++j) {
            if (key[j] > best) {
                best = key[j];
                bj = j;
            }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = (lane == win % 32) ? sc[win / 32] : 0.0f;
        s = simd_sum(s);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }
    if (lane == 0) {
        float norm = route_scale[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {
            inds[row * K + k] = chosen[k];
            weights[row * K + k] = picked[k] * norm;
        }
    }
"""
_router_kernel = None


def route_topk(logits: mx.array, bias: mx.array, top_k: int, route_scale: float):
    """Sigmoid scores, top-k by ``score + bias``, renormalized unbiased weights.

    ``logits``: [N, E] FP32. Returns ([N, K] uint32 indices, [N, K] FP32).
    """
    global _router_kernel
    rows, experts = logits.shape
    if mx.default_device() != mx.gpu or experts % 32:
        scores = mx.sigmoid(logits)
        inds = mx.argpartition(-(scores + bias), kth=top_k - 1, axis=-1)[..., :top_k]
        w = mx.take_along_axis(scores, inds, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
        return inds, w
    if _router_kernel is None:
        _router_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_route_topk",
            input_names=["logits", "bias", "route_scale"],
            output_names=["inds", "weights"],
            source=_ROUTER_SOURCE,
        )
    inds, weights = _router_kernel(
        inputs=[
            logits.astype(mx.float32),
            bias.astype(mx.float32),
            mx.array([route_scale], dtype=mx.float32),
        ],
        template=[("E", experts), ("K", top_k)],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return inds, weights


# TASK native-mtp-verify-bytes-a, R1: exact expert qmv for the MTP verify with fewer DRAM bytes.
# MLX 0.32.4 runs every (row, expert) pair of the verify's unsorted ``gather_qmm`` as its own
# M = 1 ``fp_gather_qmv`` (backend/metal/kernels/fp_quantized.h ``fp_qmv_impl``, or
# ``fp_qmv_fast_impl`` when K % (64 * 32 / bits) == 0: mxfp8 w13 only on this model), dispatched
# pair-major, so an expert picked by several verify rows is streamed from DRAM once per row (R0:
# 30-32% of the depth-2 verify's (row, expert) pairs are such repeats). Two exact copies (each
# lane's ``qdot`` / ``qdot_safe`` sequence, the ``scale * accum`` per lane and block, the K-tail
# lanes that skip, ``simd_sum`` and one bf16 rounding per output, as in MLX):
# * "tile" (shipped): MLX's per-pair body unchanged, tile-major threadgroup order, so the repeats
#   of an 8-row weight tile run back to back and hit cache;
# * "owner" (rejected): the first occurrence of an expert reads each pack once for every row.
# Both are array_equal to the per-pair gather_qmm on every real verify visit
# (runs/native-mtp-verify-bytes-a/r1/exact-dedup*.json); VERDICTs at ``gather_qmv_dedup``.
_DEDUP_QMV_HEADER = """
struct et_fp4_e2m1 {
  uint8_t bits;
  operator half() thread {
    half converted = as_type<half>(ushort((bits & 7) << 9));
    converted *= 16384.0;
    return bits & 8 ? -converted : converted;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
};

struct et_fp8_e4m3 {
  uint8_t bits;
  operator half() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
};

struct et_fp8_e8m0 {
  uint8_t bits;
  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
  }
};

template <typename T, int group_size>
static inline T et_dequantize_scale(uint8_t s) {
  if constexpr (group_size == 16) {
    return T(*(thread et_fp8_e4m3*)(&s));
  } else {
    return T(*(thread et_fp8_e8m0*)(&s));
  }
}

template <int bits, typename U = float>
struct EtDequantize {
  U operator()(uint8_t x) thread {
    if constexpr (bits == 8) {
      return U(*(thread et_fp8_e4m3*)(&x));
    } else {
      return U(*(thread et_fp4_e2m1*)(&x));
    }
  }
};

// MLX ``qdot`` with the lane's weight bytes already in registers (same expression).
template <typename U, int values_per_thread, int bits>
inline U et_qdot(const thread uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    const thread uint16_t* ws = (const thread uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

// MLX ``qdot_safe`` (same expression, first N values): the same additions in the same
// order, as a fixed-trip loop with a predicate so the per-row arrays stay in registers.
template <typename U, int values_per_thread, int bits>
inline U et_qdot_safe(const thread uint8_t* w, const thread U* x_thread, U scale, int N) {
  U accum = 0;
  if constexpr (bits == 4) {
    const thread uint16_t* ws = (const thread uint16_t*)w;
#pragma unroll
    for (int i = 0; i < (values_per_thread / 4); i++) {
      if (i < (N / 4)) {
        accum +=
            (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
             x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
             x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
             x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < values_per_thread; i++) {
      if (i < N) {
        accum += x_thread[i] * EtDequantize<8>{}(w[i]);
      }
    }
  }
  return scale * accum;
}
"""

_DEDUP_OWNER_SOURCE = """
    constexpr int PACKS = FAST ? 2 : 1;
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF * PACKS;
    constexpr int BLOCK = VPT * 32;
    constexpr int SSTEP = GS / VPT;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int WB = PACKS * 4;  // weight bytes per lane per output row per block
    typedef float U;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int p = int(tid.z);
    const uint e = idx[p];
    for (int q = 0; q < p; q++) {
      if (idx[q] == e) {
        return;
      }
    }
    // Rows owned by this slice: p itself, then every later row that picked expert e (a
    // row's top-k ids are distinct, so at most one slot per row). Fixed-size, fully
    // unrolled per-row state (registers, no dynamic indexing).
    const int r0 = p / TOPK;
    int prow[LR];
    int xrow[LR];
    bool own[LR];
#pragma unroll
    for (int t = 0; t < LR; t++) {
      prow[t] = 0;
      xrow[t] = 0;
      own[t] = false;
    }
#pragma unroll
    for (int t = 0; t < LR; t++) {
      if (t == r0) {
        own[t] = true;
        prow[t] = p;
        xrow[t] = XPER == 1 ? t : p;
      } else if (t > r0) {
        for (int s = 0; s < TOPK; s++) {
          const int q = t * TOPK + s;
          if (idx[q] == e) {
            own[t] = true;
            prow[t] = q;
            xrow[t] = XPER == 1 ? t : q;
          }
        }
      }
    }

    const int out_row = int(tid.y) * 8 + simd_gid * 4;
    const device uint8_t* ws = (const device uint8_t*)w
        + (size_t(e) * OUT + out_row) * INW + simd_lid * WB;
    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;

    thread U x_thread[LR][VPT];
    thread U result[LR][4];
#pragma unroll
    for (int t = 0; t < LR; t++) {
#pragma unroll
      for (int row = 0; row < 4; row++) {
        result[t][row] = 0;
      }
    }
    // The lane's weight bytes for one output row and block, in registers (uint32 storage
    // so the uint16 nibble view of ``et_qdot`` is aligned).
    thread uint32_t wr[PACKS];
    thread uint8_t* wb = (thread uint8_t*)wr;

    int k = 0;
    const int kend = FAST ? IN : IN - BLOCK;
    for (; k < kend; k += BLOCK) {
#pragma unroll
      for (int t = 0; t < LR; t++) {
        if (own[t]) {
          const device T* xp = x + size_t(xrow[t]) * IN + k + simd_lid * VPT;
#pragma unroll
          for (int i = 0; i < VPT; i++) {
            x_thread[t][i] = xp[i];
          }
        }
      }
#pragma unroll
      for (int row = 0; row < 4; row++) {
        const device uint8_t* wl = ws + row * INW;
        U s = et_dequantize_scale<U, GS>(sc[row * ING]);
        const device uint32_t* wl32 = (const device uint32_t*)wl;
#pragma unroll
        for (int i = 0; i < PACKS; i++) {
          wr[i] = wl32[i];
        }
#pragma unroll
        for (int t = 0; t < LR; t++) {
          if (own[t]) {
            result[t][row] += et_qdot<U, VPT, BITS>(wb, x_thread[t], s);
          }
        }
      }
      ws += BLOCK * 4 / PF;
      sc += BLOCK / GS;
    }
    if (!FAST) {
      const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
      if (remaining > 0) {
#pragma unroll
        for (int t = 0; t < LR; t++) {
          if (own[t]) {
            const device T* xp = x + size_t(xrow[t]) * IN + k + simd_lid * VPT;
#pragma unroll
            for (int i = 0; i < VPT; i++) {
              x_thread[t][i] = 0;
              if (i < remaining) {
                x_thread[t][i] = xp[i];
              }
            }
          }
        }
        const int nb = remaining * BITS / 8;
#pragma unroll
        for (int row = 0; row < 4; row++) {
          const device uint8_t* wl = ws + row * INW;
          U s = et_dequantize_scale<U, GS>(sc[row * ING]);
#pragma unroll
          for (int i = 0; i < WB; i++) {
            wb[i] = 0;
            if (i < nb) {
              wb[i] = wl[i];
            }
          }
#pragma unroll
          for (int t = 0; t < LR; t++) {
            if (own[t]) {
              result[t][row] += et_qdot_safe<U, VPT, BITS>(wb, x_thread[t], s, remaining);
            }
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < LR; t++) {
      if (own[t]) {
#pragma unroll
        for (int row = 0; row < 4; row++) {
          U v = simd_sum(result[t][row]);
          if (simd_lid == 0) {
            y[size_t(prow[t]) * OUT + out_row + row] = static_cast<T>(v);
          }
        }
      }
    }
"""

# MLX ``qdot``/``qdot_safe`` verbatim (device weight pointer), for the tile-major copy.
_TILE_QMV_HEADER = _DEDUP_QMV_HEADER + """
template <typename U, int values_per_thread, int bits>
inline U et_qdot_dev(const device uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline U et_qdot_safe_dev(const device uint8_t* w, const thread U* x_thread, U scale, int N) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}
"""

# One (pair, 8-row output tile) per threadgroup, exactly MLX's ``fp_qmv_impl`` (non-fast; N % 8
# == 0 so ``used_out_row == out_row``) or ``fp_qmv_fast_impl`` body, but the threadgroup id is
# tile-major: the NP pairs of one output tile are dispatched back to back, so a tile of an expert
# picked by several verify rows is re-read from cache within a ~NP-threadgroup window instead of
# one full expert pass (MLX's pair-major order) later.
_TILE_QMV_SOURCE = """
    constexpr int PACKS = FAST ? 2 : 1;
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF * PACKS;
    constexpr int BLOCK = VPT * 32;
    constexpr int SSTEP = GS / VPT;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int NP = LR * TOPK;
    typedef float U;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int tile = int(tid.y) / NP;
    const int p = int(tid.y) % NP;
    const uint e = idx[p];
    const int xr = XPER == 1 ? p / TOPK : p;
    const int out_row = tile * 8 + simd_gid * 4;

    const device uint8_t* ws = (const device uint8_t*)w
        + (size_t(e) * OUT + out_row) * INW + simd_lid * PACKS * 4;
    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;
    const device T* xp = x + size_t(xr) * IN + simd_lid * VPT;
    device T* yp = y + size_t(p) * OUT + out_row;

    thread U x_thread[VPT];
    thread U result[4] = {0};

    int k = 0;
    const int kend = FAST ? IN : IN - BLOCK;
    for (; k < kend; k += BLOCK) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < 4; row++) {
        auto wl = (const device uint8_t*)(ws + row * INW);
        const device auto* sl = sc + row * ING;
        U s = et_dequantize_scale<U, GS>(sl[0]);
        result[row] += et_qdot_dev<U, VPT, BITS>(wl, x_thread, s);
      }
      ws += BLOCK * 4 / PF;
      sc += BLOCK / GS;
      xp += BLOCK;
    }
    if (!FAST) {
      const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
      if (remaining > 0) {
        for (int i = 0; i < remaining; i++) {
          x_thread[i] = xp[i];
        }
        for (int i = remaining; i < VPT; i++) {
          x_thread[i] = 0;
        }
        for (int row = 0; row < 4; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U s = et_dequantize_scale<U, GS>(sl[0]);
          result[row] += et_qdot_safe_dev<U, VPT, BITS>(wl, x_thread, s, remaining);
        }
      }
    }
    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        yp[row] = static_cast<T>(result[row]);
      }
    }
"""
_dedup_qmv_kernels: dict = {}
# Which copy ``gather_qmv_dedup`` launches: "tile" (tile-major per-pair MLX copy) or "owner"
# (first-occurrence slice owns every row of its expert). VERDICTs at ``gather_qmv_dedup``.
_DEDUP_VARIANT = "tile"


def dedup_qmv_supported(proj, x: mx.array) -> bool:
    """Shapes and formats the exact dedup qmv reproduces (MLX 0.32.4's fp gather qmv,
    no global scale in the kernel, N % 8 == 0 so no moved-back last tile)."""
    mode = getattr(proj, "mode", None)
    if mode not in ("nvfp4", "mxfp8") or x.dtype != mx.bfloat16:
        return False
    n_out = proj.weight.shape[1]
    k = proj.weight.shape[2] * 32 // proj.bits
    return n_out % 8 == 0 and k % 32 == 0 and k >= 32 * (32 // proj.bits)


def gather_qmv_dedup(x: mx.array, proj, idx: mx.array, *, x_per_pair: bool,
                     variant: str | None = None) -> mx.array:
    """``gather_qmm(x, proj.weight, proj.scales, rhs_indices=idx, transpose=True)`` for the
    exact MTP verify, each pair bit-equal to MLX 0.32.4's per-pair ``fp_gather_qmv``.

    x: [L, K] (w13: one input row per verify row) or [L * top_k, K] (w2: one per pair), bf16;
    idx: [L, top_k] uint32 expert ids, each row's ids distinct (top-k). Returns
    [L, top_k, 1, N] bf16.

    Variants (``variant`` / ``_DEDUP_VARIANT``), both array_equal to gather_qmm on every real
    verify visit (runs/native-mtp-verify-bytes-a/r1/exact-dedup*.json):

    * "owner" -- VERDICT REJECTED (R1, 2026-11-25): the slice of an expert's first occurrence
      reads each weight pack once and accumulates every row that picked it. Fewer bytes, but
      slower: one recorded e1k L = 3 cycle's 48 expert blocks 6.36 -> 9.21 ms (dynamic row
      loop) and -> 11.7 ms (unrolled rows), w13 alone 3.16 -> 4.63 / 8.46 ms. Fewer, longer
      threadgroups with 2-3x the per-thread state lose more memory-level parallelism than
      the 30% of expert bytes saved.
    * "tile" -- candidate (R1): MLX's per-pair kernel body unchanged, tile-major dispatch so a
      duplicated expert tile is re-read from cache. Numbers at ``RUNTIME_V_DEDUP_EXPERTS``.
    """
    variant = variant or _DEDUP_VARIANT
    kern = _dedup_qmv_kernels.get(variant)
    if kern is None:
        kern = mx.fast.metal_kernel(
            name=f"et_inkling2_gather_qmv_{variant}",
            input_names=["w", "scales", "x", "idx"],
            output_names=["y"],
            header=_TILE_QMV_HEADER if variant == "tile" else _DEDUP_QMV_HEADER,
            source=_TILE_QMV_SOURCE if variant == "tile" else _DEDUP_OWNER_SOURCE,
        )
        _dedup_qmv_kernels[variant] = kern
    rows, top_k = idx.shape
    n_out = proj.weight.shape[1]
    k = proj.weight.shape[2] * 32 // proj.bits
    block = 32 * (32 // proj.bits) * 2
    fast = n_out % 8 == 0 and k % block == 0
    tiles = n_out // 8
    grid = (32, 2 * tiles * rows * top_k, 1) if variant == "tile" else (32, 2 * tiles, rows * top_k)
    out = kern(
        inputs=[proj.weight, proj.scales, x, idx.astype(mx.uint32)],
        template=[("T", x.dtype), ("BITS", int(proj.bits)), ("GS", int(proj.group_size)),
                  ("IN", int(k)), ("OUT", int(n_out)), ("LR", int(rows)), ("TOPK", int(top_k)),
                  ("XPER", top_k if x_per_pair else 1), ("FAST", bool(fast))],
        grid=grid,
        threadgroup=(32, 2, 1),
        output_shapes=[(rows * top_k, n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(rows, top_k, 1, n_out)


# TASK native-verify-gpu-residual-a, rung 2 / merge M1: the w13 expert qmv and the routed-expert
# swiglu (``moe_swiglu_scaled``) as ONE launch on the single-token decode and the exact verify.
# Row-local: act[p, j] reads only y[p, 2j] (gate) and y[p, 2j + 1] (up), and the tile kernel's
# simdgroup owns the 4 consecutive output rows out_row .. out_row + 3 (out_row % 4 == 0), i.e. the
# (gate, up) pairs of act columns out_row / 2 and out_row / 2 + 1. The qmv body below is
# ``_TILE_QMV_SOURCE`` byte for byte (generated by string replacement, asserted), compiled under
# MLX's default contraction like the tile copy; only the store changes: lanes 0 and 1 each take one
# column, round the simd_sum to T exactly like the tile kernel's ``static_cast<T>`` store, and run
# ``_MOE_SWIGLU_SOURCE``'s per-element sequence (post-scale product in f32, bf16 scale and scaled
# projections, then the f32 softcapped swiglu in the stock order, one cast to T) with FP
# contraction off in that block only. So every act element is array_equal to y -> swiglu.
_TILE_QMV_STORE = """    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        yp[row] = static_cast<T>(result[row]);
      }
    }
"""
_TILE_QMV_YP = "    device T* yp = y + size_t(p) * OUT + out_row;\n"
_QMV_SWIGLU_STORE = """    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
    }
    if (simd_lid < 2) {
#pragma clang fp contract(off)
      const int jj = simd_lid;
      const T yraw_g = static_cast<T>(result[2 * jj]);
      const T yraw_u = static_cast<T>(result[2 * jj + 1]);
      const float gc = static_cast<float>(gcap[0]);
      const float uc = static_cast<float>(ucap[0]);
      float g;
      float u;
      if (HAS_S) {
        // stock: s13 = gs[idx] * c (f32); .astype(T); y * s13 in T
        const float s13 = static_cast<float>(gs[e]) * static_cast<float>(c[0]);
        const T sb = static_cast<T>(s13);
        const T yg = yraw_g * sb;
        const T yu = yraw_u * sb;
        g = static_cast<float>(yg);
        u = static_cast<float>(yu);
      } else {
        g = static_cast<float>(yraw_g);
        u = static_cast<float>(yraw_u);
      }
      // stock: tanh(gate / gcap) * gcap * sigmoid(gate) * (tanh(up / ucap) * ucap)
      const float a0 = g / gc;
      const float a1 = metal::precise::tanh(a0);
      const float a2 = a1 * gc;
      const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
      const float sg = (g < 0) ? sy : 1 - sy;
      const float a3 = a2 * sg;
      const float b0 = u / uc;
      const float b1 = metal::precise::tanh(b0);
      const float b2 = b1 * uc;
      const float o = a3 * b2;
      act[size_t(p) * (OUT / 2) + out_row / 2 + jj] = static_cast<T>(o);
    }
"""
assert _TILE_QMV_SOURCE.count(_TILE_QMV_STORE) == 1 and _TILE_QMV_SOURCE.count(_TILE_QMV_YP) == 1
_TILE_QMV_SWIGLU_SOURCE = _TILE_QMV_SOURCE.replace(_TILE_QMV_YP, "").replace(
    _TILE_QMV_STORE, _QMV_SWIGLU_STORE)
_qmv_swiglu_kernel = None


def qmv_swiglu_supported(proj, x: mx.array, top_k: int) -> bool:
    """``gather_qmv_swiglu`` serves this w13 call: the tile qmv's shapes and formats
    (``dedup_qmv_supported``) plus ``moe_epi_supported``'s conditions on the would-be y (x's
    dtype, 2I % 8 == 0 is implied by N % 8 == 0)."""
    return (
        mx.default_device() == mx.gpu
        and top_k <= 32
        and dedup_qmv_supported(proj, x)
    )


def gather_qmv_swiglu(x: mx.array, proj, idx: mx.array, gs: mx.array | None, c: mx.array | None,
                      gcap: mx.array, ucap: mx.array) -> mx.array:
    """``moe_swiglu_scaled(gather_qmv_dedup(x, proj, idx, x_per_pair=False), idx, gs, c, gcap,
    ucap)`` in one launch (rung 2 / M1, ``model_impl.RUNTIME_R2_SWIGLU_EPI``).

    x: [L, K] bf16 (one input row per verify row; L = 1 is the single-token decode); idx:
    [L, top_k] expert ids; gs / c as ``moe_swiglu_scaled`` (None: no post-scale, MXFP8). Returns
    [L, top_k, 1, N / 2], each element array_equal to the two-launch sequence (the tile qmv
    is the per-pair MLX 0.32.4 fp gather qmv, so at L = 1 also to ``gather_qmm`` -> swiglu).
    """
    global _qmv_swiglu_kernel
    if _qmv_swiglu_kernel is None:
        _qmv_swiglu_kernel = mx.fast.metal_kernel(
            name="et_inkling2_gather_qmv_tile_swiglu",
            input_names=["w", "scales", "x", "idx", "gs", "c", "gcap", "ucap"],
            output_names=["act"],
            header=_TILE_QMV_HEADER,
            source=_TILE_QMV_SWIGLU_SOURCE,
        )
    rows, top_k = idx.shape
    n_out = proj.weight.shape[1]
    k = proj.weight.shape[2] * 32 // proj.bits
    block = 32 * (32 // proj.bits) * 2
    fast = n_out % 8 == 0 and k % block == 0
    tiles = n_out // 8
    has_s = gs is not None
    gcap = gcap.reshape(1)
    ucap = ucap.reshape(1)
    out = _qmv_swiglu_kernel(
        inputs=[proj.weight, proj.scales, x, idx.astype(mx.uint32),
                gs if has_s else gcap, c if has_s else gcap, gcap, ucap],
        template=[("T", x.dtype), ("BITS", int(proj.bits)), ("GS", int(proj.group_size)),
                  ("IN", int(k)), ("OUT", int(n_out)), ("LR", int(rows)), ("TOPK", int(top_k)),
                  ("XPER", 1), ("FAST", bool(fast)), ("HAS_S", bool(has_s))],
        grid=(32, 2 * tiles * rows * top_k, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(rows * top_k, n_out // 2)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(rows, top_k, 1, n_out // 2)


# ---------------------------------------------------------------------------
# Prefill MoE combine (TASK native-prefill-moe-a, R1).
#
# The sorted prefill route ends with ``_scatter_unsort`` (a row gather through
# ``inv_order``), an FP32 cast, the routing-weight multiply, the top-k sum and
# the cast back: five unfused kernels moving ~0.7 GB per 2048-token visit, 42-61
# ms of a 214 ms expert path per chunk (R0, runs/native-prefill-moe-a/r0/
# price-prefill.json). One kernel reads each token's top-k sorted rows through
# ``inv`` and accumulates in FP32 in the stock order: the same products
# ``f32(z) * f32(w * s2)`` and the same left-to-right top-k sum, then one
# round-to-nearest cast, ~85 MB per visit.
_MOE_COMBINE_HEADER = """
#pragma clang fp contract(off)
"""

_MOE_COMBINE_SOURCE = """
    const uint j = thread_position_in_grid.x * VEC;
    const uint t = thread_position_in_grid.y;
    if (j >= HD) {
        return;
    }
    float acc[VEC];
    for (int e = 0; e < VEC; ++e) {
        acc[e] = 0.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        float w = weights[pair];
        if (HAS_S2) {
            w = w * s2[pair];
        }
        const device T* zr = z + (size_t)inv[pair] * HD + j;
        for (int e = 0; e < VEC; ++e) {
            const float prod = static_cast<float>(zr[e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    device T* o = out + (size_t)t * HD + j;
    for (int e = 0; e < VEC; ++e) {
        o[e] = static_cast<T>(acc[e]);
    }
"""

_moe_combine_kernel = None


def moe_combine_supported(z: mx.array, top_k: int) -> bool:
    """Shapes the fused prefill combine serves (else the caller keeps stock)."""
    return (
        mx.default_device() == mx.gpu
        and z.dtype in (mx.bfloat16, mx.float16)
        and z.shape[-1] % 4 == 0
        and top_k <= 32
    )


def moe_combine_sorted(z: mx.array, inv: mx.array, weights: mx.array,
                       s2: mx.array | None) -> mx.array:
    """Fused ``sum(f32(unsort(z)) * (weights * s2)[..., None], axis=-2).astype(z.dtype)``.

    z: [N * K, 1, H] (or [N * K, H]) expert outputs in sorted (pair) order;
    inv: [N * K] the inverse sort permutation (``_gather_sort``'s ``inv_order``);
    weights: [N, K] FP32 routing weights; s2: [N, K] FP32 per-pair post-scale or None.
    Returns [N, H] in z's dtype.

    VERDICT candidate default ON (TASK native-prefill-moe-a, R1; prefill sorted route only):
    array_equal to the stock five-kernel combine on every real visit measured (96/96), 63-69 ->
    4.4-5.1 ms per 2048-token chunk; paired e100k TTFT -6.12%. Numbers and kill switch at
    ``model_impl.RUNTIME_P_FUSED_COMBINE``.
    """
    global _moe_combine_kernel
    if _moe_combine_kernel is None:
        _moe_combine_kernel = mx.fast.metal_kernel(
            name="et_inkling2_moe_combine_sorted",
            input_names=["z", "inv", "weights", "s2"],
            output_names=["out"],
            header=_MOE_COMBINE_HEADER,
            source=_MOE_COMBINE_SOURCE,
        )
    rows, top_k = weights.shape
    hd = z.shape[-1]
    vec = 4
    has_s2 = s2 is not None
    out = _moe_combine_kernel(
        inputs=[
            z.reshape(rows * top_k, hd),
            inv.astype(mx.uint32),
            weights.astype(mx.float32),
            (s2 if has_s2 else weights).astype(mx.float32),
        ],
        template=[("T", z.dtype), ("HD", int(hd)), ("TOPK", int(top_k)),
                  ("VEC", vec), ("HAS_S2", bool(has_s2))],
        grid=(hd // vec, rows, 1),
        threadgroup=(min(256, hd // vec), 1, 1),
        output_shapes=[(rows, hd)],
        output_dtypes=[z.dtype],
    )[0]
    return out


# TASK native-decode-glue-fusion-exact-a, R1: the L2 clip (``model_impl._l2_clip``) as ONE kernel.
# Stock, inside the compiled decode/verify envelopes, every clip is four dependent launches: a
# Compiled ``x.astype(f32) * scale``, a ``Multiply`` (xf * xf), a ``Sum`` row reduction and a
# Compiled sqrt/add/divide/minimum/multiply/cast epilogue (144 clips per step: q, k, r per visit).
# This kernel copies each step's arithmetic and MLX 0.32.4's reduction order for these rows
# (backend/metal/kernels/reduction/reduce_row.h):
# * D = 128 (q, k): ``row_reduce_simple`` (row <= 512 -> one simdgroup per row, REDUCE_N_READS = 4):
#   lane l folds its 4 consecutive squares as ``x + total`` from 0, then ``simd_sum``;
# * D = 16 (r): ``row_reduce_small`` (non_row_reductions = 1 <= 8): one thread folds the row in
#   order, blocks of 4.
# The epilogue is the stock ops' bodies (unary_ops.h ``metal::precise::sqrt``, binary_ops.h
# ``x / y`` and the NaN-propagating ``Minimum``), then the bf16 cast; ``HAS_TAU`` adds the full
# layers' ``(clip.astype(f32) * tau).astype(bf16)`` that stock fuses into the epilogue.
_L2_CLIP_SOURCE = """
    constexpr int NR = 4;
    const float thr = static_cast<float>(threshold[0]);
if (D_IS_SIMD) {
    const uint row = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    if (row >= NROWS) return;
    const uint h = row % HEADS;
    const uint bl = row / HEADS;
    // 32-bit row base from the view's strides (x is [B, L, H, D], any strides)
    const int base = int(bl / LROWS) * int(x_strides[0]) + int(bl % LROWS) * int(x_strides[1])
        + int(h) * int(x_strides[2]);
    const int sd = int(x_strides[3]);
    float xf[NR];
    for (int i = 0; i < NR; i++) {
      const float xv = static_cast<float>(x[base + int(lane * NR + i) * sd]);
      const float sv = SCALE_FULL ? static_cast<float>(scale[h * D + lane * NR + i])
                                  : static_cast<float>(scale[0]);
      xf[i] = xv * sv;
    }
    float sq[NR];
    for (int i = 0; i < NR; i++) {
      sq[i] = xf[i] * xf[i];
    }
    float total = 0.0f;
    for (int i = 0; i < NR; i++) {
      total = sq[i] + total;
    }
    total = simd_sum(total);
    const float nrm = metal::precise::sqrt(total);
    const float den = nrm + 1e-6f;
    const float qv = thr / den;
    const float m = metal::isnan(qv) ? qv : (qv < 1.0f ? qv : 1.0f);
    for (int i = 0; i < NR; i++) {
      const uint e = row * D + lane * NR + i;
      T o = static_cast<T>(xf[i] * m);
      if (HAS_TAU) {
        o = static_cast<T>(static_cast<float>(o) * tau[(row / HEADS) % LROWS]);
      }
      out[e] = o;
    }
} else {
    const uint row = thread_position_in_grid.x;
    if (row >= NROWS) return;
    const uint h = row % HEADS;
    const uint bl = row / HEADS;
    const int base = int(bl / LROWS) * int(x_strides[0]) + int(bl % LROWS) * int(x_strides[1])
        + int(h) * int(x_strides[2]);
    const int sd = int(x_strides[3]);
    float xf[D];
    for (int i = 0; i < D; i++) {
      const float xv = static_cast<float>(x[base + i * sd]);
      const float sv = SCALE_FULL ? static_cast<float>(scale[h * D + i])
                                  : static_cast<float>(scale[0]);
      xf[i] = xv * sv;
    }
    float sq[D];
    for (int i = 0; i < D; i++) {
      sq[i] = xf[i] * xf[i];
    }
    float total = 0.0f;
    for (int b = 0; b < D / NR; b++) {
      float vals[NR];
      for (int j = 0; j < NR; j++) {
        vals[j] = sq[b * NR + j];
      }
      for (int j = 0; j < NR; j++) {
        total = vals[j] + total;
      }
    }
    const float nrm = metal::precise::sqrt(total);
    const float den = nrm + 1e-6f;
    const float qv = thr / den;
    const float m = metal::isnan(qv) ? qv : (qv < 1.0f ? qv : 1.0f);
    for (int i = 0; i < D; i++) {
      const uint e = row * D + i;
      T o = static_cast<T>(xf[i] * m);
      if (HAS_TAU) {
        o = static_cast<T>(static_cast<float>(o) * tau[(row / HEADS) % LROWS]);
      }
      out[e] = o;
    }
}
"""
_l2_clip_kernel = None


def l2_clip_fused_supported(x: mx.array, scale: mx.array) -> bool:
    """Shapes the fused clip copies: [B, L, H, D] with D = 128 (one simdgroup per row,
    ``row_reduce_simple``) or D = 16 (``row_reduce_small``), bf16/fp16 input, scale a scalar or
    a [H, D] array."""
    if x.ndim != 4 or x.dtype not in (mx.bfloat16, mx.float16):
        return False
    d = x.shape[-1]
    if d not in (16, 128):
        return False
    return scale.size == 1 or tuple(scale.shape) == tuple(x.shape[-2:])


def l2_clip_fused(x: mx.array, scale: mx.array, threshold: mx.array, tau: mx.array | None = None):
    """``_l2_clip(x, scale, threshold)`` (and, with ``tau`` [L], the full layers'
    ``(clip.astype(f32) * tau).astype(x.dtype)``) as one launch, array_equal to stock.

    VERDICT candidate (TASK native-decode-glue-fusion-exact-a, R1; the single-token decode and
    the exact MTP verify only, ``model_impl.RUNTIME_G_CLIP``)."""
    global _l2_clip_kernel
    if _l2_clip_kernel is None:
        _l2_clip_kernel = mx.fast.metal_kernel(
            name="et_inkling2_l2_clip",
            input_names=["x", "scale", "threshold", "tau"],
            output_names=["out"],
            source=_L2_CLIP_SOURCE,
            ensure_row_contiguous=False,
        )
    b, length, heads, d = x.shape
    rows = b * length * heads
    has_tau = tau is not None
    simd = d == 128
    thr = threshold.reshape(1)
    tau_in = tau.reshape(-1).astype(mx.float32) if has_tau else thr
    threads = rows * 32 if simd else rows
    return _l2_clip_kernel(
        inputs=[x, scale.reshape(-1), thr, tau_in],
        template=[("T", x.dtype), ("D", int(d)), ("D_IS_SIMD", bool(simd)), ("HEADS", int(heads)),
                  ("NROWS", int(rows)), ("LROWS", int(length)), ("HAS_TAU", bool(has_tau)),
                  ("SCALE_FULL", bool(scale.size != 1))],
        grid=(threads, 1, 1),
        threadgroup=(min(256, threads), 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


# TASK native-decode-glue-fusion-exact-a, R2: RMSNorm with its neighbouring casts as ONE kernel.
# Stock ``mx.fast.rms_norm(x, w)`` with an FP32 ``x`` and a BF16 weight launches AsType(w -> f32)
# + RMSNorm, and the call sites add AsType(x -> f32) before it and/or AsType(out -> bf16) after it
# (2-3 launches per norm, ~370 per decode step / exact verify). This kernel is a copy of MLX
# 0.32.4's ``rms_single_row`` (axis <= 4096: threadgroup = 32 * ceil(ceil(D / 4) / 32) threads,
# RMS_N_READS = 4 consecutive elements per thread, ``acc += xi * xi``, ``simd_sum``, the
# cross-simdgroup ``simd_sum`` over the zero-initialized shared partials,
# ``metal::precise::rsqrt(acc / axis_size + eps)``, out = w * (x * inv_mean)) with the casts
# done in registers (bf16 -> f32 is exact; the output cast is the stock AsType's rounding).
_RMS_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const float eps_v = static_cast<float>(eps[0]);
    const device TX* xr = x + size_t(gid) * D + lid * NR;
    float xv[NR];
    float acc = 0;
    if (lid * NR + NR <= D) {
      for (int i = 0; i < NR; i++) {
        float xi = static_cast<float>(static_cast<TC>(xr[i]));
        xv[i] = xi;
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < NR; i++) {
        if ((lid * NR + i) < D) {
          float xi = static_cast<float>(static_cast<TC>(xr[i]));
          xv[i] = xi;
          acc += xi * xi;
        }
      }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
      local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
      local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
      acc = simd_sum(local_sums[simd_lane_id]);
      if (simd_lane_id == 0) {
        local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps_v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device TO* outr = out + size_t(gid) * D + lid * NR;
    for (int i = 0; i < NR; i++) {
      if ((lid * NR + i) < D) {
        // stock: w[i] * static_cast<T>(x[i] * inv_mean) in the promoted type T (= TC)
        const TC wi = HAS_W ? static_cast<TC>(w[lid * NR + i]) : static_cast<TC>(1);
        const TC t = static_cast<TC>(xv[i] * local_inv_mean[0]);
        outr[i] = static_cast<TO>(wi * t);
      }
    }
"""
_rms_kernel = None


def _promote(a, b):
    """MLX's float type promotion for the two rms_norm operands."""
    if a == b:
        return a
    return mx.float32


def rms_norm_fused(x: mx.array, w: mx.array | None, eps: float, out_dtype,
                   compute_dtype=None) -> mx.array:
    """``mx.fast.rms_norm(x.astype(compute_dtype), w, eps).astype(out_dtype)`` (``w`` may be
    None; ``compute_dtype`` defaults to stock's promoted type of ``x`` and ``w``) as one launch,
    array_equal to stock for a last axis <= 4096 (``rms_single_row``).

    VERDICT candidate (TASK native-decode-glue-fusion-exact-a, R2; the single-token decode and
    the exact MTP verify only, ``model_impl.RUNTIME_G_RMS``)."""
    global _rms_kernel
    d = x.shape[-1]
    if d > 4096 or not mx.issubdtype(x.dtype, mx.floating):
        # stock composition (``rms_looped`` beyond 4096 is not copied here)
        xc = x.astype(compute_dtype) if compute_dtype is not None else x
        return mx.fast.rms_norm(xc, w, eps).astype(out_dtype)
    if _rms_kernel is None:
        _rms_kernel = mx.fast.metal_kernel(
            name="et_inkling2_rms_fused",
            input_names=["x", "w", "eps"],
            output_names=["out"],
            source=_RMS_SOURCE,
        )
    rows = x.size // d
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    has_w = w is not None
    if compute_dtype is None:
        compute_dtype = _promote(x.dtype, w.dtype) if has_w else x.dtype
    if has_w:
        compute_dtype = _promote(compute_dtype, w.dtype)
    eps_a = mx.array([eps], dtype=mx.float32)
    return _rms_kernel(
        inputs=[x, w if has_w else eps_a, eps_a],
        template=[("TX", x.dtype), ("TC", compute_dtype), ("TO", out_dtype), ("D", int(d)),
                  ("HAS_W", bool(has_w))],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )[0]


# TASK native-verify-glue-fusion-exact-a, R2: the routed-expert epilogue of the single-token
# decode and the exact MTP verify (unsorted route, L <= 8 rows) in two launches instead of 3 + 5.
# Stock (``Inkling2Experts.__call__``), NVFP4 layers:
#   s13 = global_scale[idx] * c            Gather + (fused) Multiply      (c = f32(1 / 2688))
#   y = y * s13[..., None, None].astype(bf16)   Compiled AsType * Multiply (bf16 product)
#   act = _softcapped_swiglu(y[..., 0::2], y[..., 1::2], gcap, ucap)   Compiled
#   ... w2 ...
#   s2 = global_scale[inds] * c;  weights = weights * s2               Gather + Compiled
#   out = sum(f32(z) * weights[..., None], axis=-2).astype(bf16)        Compiled + Sum + AsType
# ``moe_swiglu_scaled`` computes per element the same f32 scale product, the same bf16 rounding of
# the scale and of each scaled projection, then the swiglu's f32 ops in the stock order (MLX 0.32.4
# ``unary_ops.h``: ``Tanh`` = ``metal::precise::tanh``, ``Sigmoid`` = ``1 / (1 + precise::exp(|x|))``
# reflected), one cast to bf16. ``moe_combine_rows`` is ``moe_combine_sorted``'s body (prefill
# R1, array_equal to the stock combine) with the pair order unsorted and the per-pair scale
# gathered in the kernel. Every product and partial sum is a separately rounded f32 op (FP
# contraction off). MXFP8 layers (no post-scale) take only the combine.
_MOE_EPI_HEADER = """
#pragma clang fp contract(off)
"""

_MOE_SWIGLU_SOURCE = """
    const uint j = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    if (j >= I) {
        return;
    }
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    const device T* yr = y + size_t(p) * (2 * I);
    float g;
    float u;
    if (HAS_S) {
        // stock: s13 = gs[idx] * c (f32); .astype(T); y * s13 in T
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        const T sb = static_cast<T>(s13);
        const T yg = yr[2 * j] * sb;
        const T yu = yr[2 * j + 1] * sb;
        g = static_cast<float>(yg);
        u = static_cast<float>(yu);
    } else {
        g = static_cast<float>(yr[2 * j]);
        u = static_cast<float>(yr[2 * j + 1]);
    }
    // stock: tanh(gate / gcap) * gcap * sigmoid(gate) * (tanh(up / ucap) * ucap)
    const float a0 = g / gc;
    const float a1 = metal::precise::tanh(a0);
    const float a2 = a1 * gc;
    const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const float sg = (g < 0) ? sy : 1 - sy;
    const float a3 = a2 * sg;
    const float b0 = u / uc;
    const float b1 = metal::precise::tanh(b0);
    const float b2 = b1 * uc;
    const float o = a3 * b2;
    act[size_t(p) * I + j] = static_cast<T>(o);
"""

_MOE_COMBINE_ROWS_SOURCE = """
    const uint j = thread_position_in_grid.x * VEC;
    const uint t = thread_position_in_grid.y;
    if (j >= HD) {
        return;
    }
    float acc[VEC];
    for (int e = 0; e < VEC; ++e) {
        acc[e] = 0.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        float w = weights[pair];
        if (HAS_S2) {
            // stock: s2 = gs[inds] * c; weights = weights * s2
            const float s2 = static_cast<float>(gs[inds[pair]]) * static_cast<float>(c[0]);
            w = w * s2;
        }
        const device T* zr = z + (size_t)pair * HD + j;
        for (int e = 0; e < VEC; ++e) {
            const float prod = static_cast<float>(zr[e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    device T* o = out + (size_t)t * HD + j;
    for (int e = 0; e < VEC; ++e) {
        o[e] = static_cast<T>(acc[e]);
    }
"""

# TASK native-prefill-glue-r2-c, R1 (``model_impl.RUNTIME_P_SWIGLU_V4``):
# Vectorized 4-pair (8-element = 16B uint4 load, 4-element = 8B uint2 store) copy of
# ``_MOE_SWIGLU_SOURCE`` for the sorted prefill route (NVFP4 post-scale fused + MXFP8 unscaled).
# Unpacks via explicit ushort bit-shifts and ``as_type<T>`` (avoids strict-aliasing UB on thread T*).
# Exact same per-element ops and rounding order under ``#pragma clang fp contract(off)`` as stock
# ``y * s13[..., None, None].astype(y.dtype)`` + ``_softcapped_swiglu``, so array_equal to stock.
_PREFILL_MOE_SWIGLU_V4_SOURCE = """
    const uint j4 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    const uint j0 = j4 * 4;
    if (j0 >= I) {
        return;
    }
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    T sb = T(1);
    if (HAS_S) {
        // stock: s13 = gs[idx] * c (f32); .astype(T); y * s13 in T
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        sb = static_cast<T>(s13);
    }
    // 16-byte coalesced load of 8 contiguous 16-bit elements (4 interleaved gate/up pairs).
    const uint4 packed = *(const device uint4*)(y + size_t(p) * (2 * I) + 2 * j0);
    ushort raw[8];
    raw[0] = ushort(packed.x & 0xFFFFu);
    raw[1] = ushort(packed.x >> 16);
    raw[2] = ushort(packed.y & 0xFFFFu);
    raw[3] = ushort(packed.y >> 16);
    raw[4] = ushort(packed.z & 0xFFFFu);
    raw[5] = ushort(packed.z >> 16);
    raw[6] = ushort(packed.w & 0xFFFFu);
    raw[7] = ushort(packed.w >> 16);
    ushort out_raw[4];
    for (int k = 0; k < 4; ++k) {
        const T gv_t = as_type<T>(raw[2 * k]);
        const T uv_t = as_type<T>(raw[2 * k + 1]);
        float g;
        float u;
        if (HAS_S) {
            const T yg = gv_t * sb;
            const T yu = uv_t * sb;
            g = static_cast<float>(yg);
            u = static_cast<float>(yu);
        } else {
            g = static_cast<float>(gv_t);
            u = static_cast<float>(uv_t);
        }
        // stock: tanh(gate / gcap) * gcap * sigmoid(gate) * (tanh(up / ucap) * ucap)
        const float a0 = g / gc;
        const float a1 = metal::precise::tanh(a0);
        const float a2 = a1 * gc;
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? sy : 1.0f - sy;
        const float a3 = a2 * sg;
        const float b0 = u / uc;
        const float b1 = metal::precise::tanh(b0);
        const float b2 = b1 * uc;
        out_raw[k] = as_type<ushort>(static_cast<T>(a3 * b2));
    }
    uint2 out_p;
    out_p.x = uint(out_raw[0]) | (uint(out_raw[1]) << 16);
    out_p.y = uint(out_raw[2]) | (uint(out_raw[3]) << 16);
    *(device uint2*)(act + size_t(p) * I + j0) = out_p;
"""
_moe_epi_kernels: dict = {}


def _moe_epi_kernel(which: str):
    kern = _moe_epi_kernels.get(which)
    if kern is None:
        if which == "swiglu":
            kern = mx.fast.metal_kernel(
                name="et_inkling2_moe_swiglu_scaled",
                input_names=["y", "idx", "gs", "c", "gcap", "ucap"],
                output_names=["act"],
                header=_MOE_EPI_HEADER,
                source=_MOE_SWIGLU_SOURCE,
            )
        elif which == "swiglu_v4":
            kern = mx.fast.metal_kernel(
                name="et_inkling2_prefill_moe_swiglu_v4",
                input_names=["y", "idx", "gs", "c", "gcap", "ucap"],
                output_names=["act"],
                header=_MOE_EPI_HEADER,
                source=_PREFILL_MOE_SWIGLU_V4_SOURCE,
            )
        else:
            kern = mx.fast.metal_kernel(
                name="et_inkling2_moe_combine_rows",
                input_names=["z", "weights", "inds", "gs", "c"],
                output_names=["out"],
                header=_MOE_EPI_HEADER,
                source=_MOE_COMBINE_ROWS_SOURCE,
            )
        _moe_epi_kernels[which] = kern
    return kern


def moe_epi_supported(y: mx.array, top_k: int) -> bool:
    """Shapes ``moe_swiglu_scaled`` / ``moe_combine_rows`` serve (else the caller keeps stock)."""
    return (
        mx.default_device() == mx.gpu
        and y.dtype in (mx.bfloat16, mx.float16)
        and y.shape[-1] % 8 == 0
        and top_k <= 32
    )


def prefill_moe_swiglu_v4_supported(y: mx.array) -> bool:
    """Shapes ``prefill_moe_swiglu_v4`` serves (else stock): GPU, 16-bit float, 2*I % 8 == 0."""
    return (
        mx.default_device() == mx.gpu
        and y.dtype in (mx.bfloat16, mx.float16)
        and y.ndim >= 2
        and y.size > 0
        and y.shape[-1] > 0
        and y.shape[-1] % 8 == 0
    )


def prefill_moe_swiglu_v4(
    y: mx.array,
    idx: mx.array,
    gs: mx.array | None,
    c: mx.array | None,
    gcap: mx.array,
    ucap: mx.array,
) -> mx.array:
    """Vectorized 4-pair ``_softcapped_swiglu`` (with optional NVFP4 post-scale) for sorted
    prefill MoE in one launch. array_equal to stock.

    VERDICT candidate default ON (TASK native-prefill-glue-r2-c, R1; sorted prefill chunks only,
    ``model_impl.RUNTIME_P_SWIGLU_V4``, runs/native-prefill-glue-r2-c/r1/r1_results.json):
    20/20 synthetic + 308/308 NVFP4 + 28/28 MXFP8 real per-call + e1k/e10k/e100k whole-prefill
    array_equal; 0 decode/verify calls; paired AB BA AB BA AB e100k TTFT 25.2553 -> 24.9957 s
    (+0.2413 s, +0.96%, 5/5 positive), e10k TTFT +0.0287 s (+1.43%, 5/5), e1k TTFT +1.03%,
    e1k TPOT/256 -0.013%, peak memory unchanged (39.66/22.79/20.92 GB), tokens identical."""
    two_i = y.shape[-1]
    half = two_i // 2
    pairs = y.size // two_i
    has_s = gs is not None
    gcap = gcap.reshape(1)
    ucap = ucap.reshape(1)
    gx = half // 4
    tg_x = 144 if gx % 144 == 0 else min(256, gx)
    idx_u32 = idx.reshape(-1)
    if idx_u32.dtype != mx.uint32:
        idx_u32 = idx_u32.astype(mx.uint32)
    out = _moe_epi_kernel("swiglu_v4")(
        inputs=[
            y.reshape(pairs, two_i),
            idx_u32,
            gs if has_s else gcap,
            c if has_s else gcap,
            gcap,
            ucap,
        ],
        template=[("T", y.dtype), ("I", int(half)), ("HAS_S", bool(has_s))],
        grid=(gx, pairs, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(pairs, half)],
        output_dtypes=[y.dtype],
    )[0]
    return out.reshape(*y.shape[:-1], half)


def moe_swiglu_scaled(y: mx.array, idx: mx.array, gs: mx.array | None, c: mx.array | None,
                      gcap: mx.array, ucap: mx.array) -> mx.array:
    """``_softcapped_swiglu`` of the (post-scaled) interleaved w13 output in one launch.

    y: [..., P, 1, 2I] (P pairs, rows of 2I contiguous); idx: the pairs' expert ids (P values);
    gs: the projection's [E] FP32 ``global_scale`` and c the [1] FP32 ``1 / 2688`` (both None for
    no post-scale). Returns [..., P, 1, I] in y's dtype, array_equal to stock (``RUNTIME_G_MOE``).
    """
    two_i = y.shape[-1]
    half = two_i // 2
    pairs = y.size // two_i
    has_s = gs is not None
    gcap = gcap.reshape(1)
    ucap = ucap.reshape(1)
    out = _moe_epi_kernel("swiglu")(
        inputs=[y.reshape(pairs, two_i), idx.reshape(-1).astype(mx.uint32),
                gs if has_s else gcap, c if has_s else gcap, gcap, ucap],
        template=[("T", y.dtype), ("I", int(half)), ("HAS_S", bool(has_s))],
        grid=(half, pairs, 1),
        threadgroup=(min(256, half), 1, 1),
        output_shapes=[(pairs, half)],
        output_dtypes=[y.dtype],
    )[0]
    return out.reshape(*y.shape[:-1], half)


def moe_combine_rows(z: mx.array, weights: mx.array, inds: mx.array, gs: mx.array | None,
                     c: mx.array | None, out_dtype) -> mx.array:
    """``sum(f32(z) * (weights * gs[inds] * c)[..., None], axis=-2).astype(out_dtype)`` for the
    unsorted route in one launch (``moe_combine_sorted`` with pairs in row order and the
    post-scale gathered in the kernel). z: [N, K, 1, H] or [N, K, H]; weights [N, K] FP32;
    inds [N, K]; gs / c as ``moe_swiglu_scaled``. Returns [N, H] (``RUNTIME_G_MOE``)."""
    rows, top_k = weights.shape
    hd = z.shape[-1]
    vec = 4
    has_s2 = gs is not None
    if z.dtype != out_dtype:
        raise ValueError("moe_combine_rows: z and the output dtype must match")
    return _moe_epi_kernel("combine")(
        inputs=[z.reshape(rows * top_k, hd), weights, inds.reshape(-1).astype(mx.uint32),
                gs if has_s2 else weights, c if has_s2 else weights],
        template=[("T", z.dtype), ("HD", int(hd)), ("TOPK", int(top_k)), ("VEC", vec),
                  ("HAS_S2", bool(has_s2))],
        grid=(hd // vec, rows, 1),
        threadgroup=(min(256, hd // vec), 1, 1),
        output_shapes=[(rows, hd)],
        output_dtypes=[z.dtype],
    )[0]


# TASK native-decode-glue-fusion-exact-a, R3: the exact verify's short-conv window
# ``concatenate([s0, s1, s2, x.astype(f32)], axis=1)`` as ONE copy kernel. Stock launches an AsType
# (x -> f32, materialized because it feeds the concat) plus a Concatenate per conv: 4 convs per
# visit, 192 per depth-2 verify. Pure copies and an exact bf16 -> f32 widening, so the window is
# array_equal to stock by construction; ``x`` may be a strided view (the projection split), read
# through its strides with 32-bit offsets (no ``elem_to_loc``; see the R1 v1 VERDICT).
_CONV_WINDOW_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (c >= C) return;
    const uint o = r * C + c;
    if (r == 0) {
      out[o] = s0[c];
    } else if (r == 1) {
      out[o] = s1[c];
    } else if (r == 2) {
      out[o] = s2[c];
    } else {
      const int l = int(r) - 3;
      out[o] = static_cast<float>(x[l * int(x_strides[1]) + int(c) * int(x_strides[2])]);
    }
"""
_conv_window_kernel = None


def conv_window_supported(x: mx.array, state: tuple) -> bool:
    return (x.ndim == 3 and x.shape[0] == 1 and len(state) == 3
            and all(s.shape == (1, 1, x.shape[-1]) and s.dtype == mx.float32 for s in state)
            and mx.issubdtype(x.dtype, mx.floating))


def conv_window(x: mx.array, state: tuple) -> mx.array:
    """``mx.concatenate([*state, x.astype(mx.float32)], axis=1)`` for a [1, L, C] ``x`` and three
    [1, 1, C] FP32 state rows, one launch, array_equal to stock.

    VERDICT candidate (TASK native-decode-glue-fusion-exact-a, R3; the exact MTP verify only,
    ``model_impl.RUNTIME_G_CONV``)."""
    global _conv_window_kernel
    if _conv_window_kernel is None:
        _conv_window_kernel = mx.fast.metal_kernel(
            name="et_inkling2_conv_window",
            input_names=["s0", "s1", "s2", "x"],
            output_names=["out"],
            source=_CONV_WINDOW_SOURCE,
            ensure_row_contiguous=False,
        )
    _, length, c = x.shape
    s0, s1, s2 = state  # [1, 1, C] rows: unit-stride views, read through reshape(-1)
    return _conv_window_kernel(
        inputs=[s0.reshape(-1), s1.reshape(-1), s2.reshape(-1), x],
        template=[("C", int(c))],
        grid=(c, 3 + length, 1),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[(1, 3 + length, c)],
        output_dtypes=[mx.float32],
    )[0]


# TASK native-verify-glue-fusion-exact-a, R3: the single-token decode's and the exact MTP verify's
# short causal convs (row-tuple state, L <= 8 rows) as ONE launch per conv site. Stock (compiled
# envelopes): the verify builds the FP32 window with ``conv_window`` (unit 6, R3) and the conv
# chain runs as 1-3 compiled kernels (MLX splits the h-width MLP conv's chain at its fusion depth);
# the decode runs the same chain over the rows. Here each output element reads its K window rows
# once and computes the stock products in the stock order and types -- static:
# ``acc = w0 * x0; acc = acc + wj * xj`` (f32, each op separately rounded, FP contraction off),
# round through the weight dtype, ``+ xf``, ``* scale``, cast; dynamic: ``tap = sw[lag] + dyn[lag]``,
# ``term = x[K-1-lag] * tap`` summed lag 0..K-1, ``+ xf``, ``* scale`` (the prefill kernels'
# bodies, ``_PREFILL_*_CONV_SOURCE``) -- and writes the full FP32 window (the rollback source and
# next state, values identical to ``conv_window``'s). Epilogues (static h-width convs of ``_post``):
# MODE 1 also forms ``residual = f32(h) + f32(a)`` (``a`` itself at a block boundary), MODE 2
# ``(residual + f32(m)).astype(dtype)``, the stock expressions after the conv.
_CONVF_HEADER = """
#pragma clang fp contract(off)
"""

_CONVF_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (c >= C) return;
    const int ci = int(c);
    const int ti = int(t);
    const int L = int(x_shape[1]);
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    float xv[K];
    for (int j = 0; j < K; j++) {
      const int r = ti + j;  // row of the stock window [s0, s1, s2, xf]
      xv[j] = r == 0 ? s0[ci] : (r == 1 ? s1[ci] : (r == 2 ? s2[ci]
            : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc])));
    }
    // the stock FP32 window (rows 0..K-2 = state, K-1.. = xf)
    if (ti == 0) {
      xp[ci] = s0[ci];
      xp[C + ci] = s1[ci];
      xp[2 * C + ci] = s2[ci];
    }
    xp[size_t(ti + K - 1) * C + ci] = xv[K - 1];
#if DYN
    const int head = ci / D;
    const int dr = int(dyn_strides[1]);
    const int dc = int(dyn_strides[2]);
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    const int db = ti * dr + head * K * dc;
    float acc = 0.0f;
    for (int lag = 0; lag < K; lag++) {
      const float tap = static_cast<float>(w[lag * wr + ci * wc])
                      + static_cast<float>(dyn[db + lag * dc]);
      const float term = xv[K - 1 - lag] * tap;
      acc = lag == 0 ? term : acc + term;
    }
    float o = acc + xv[K - 1];
    o = o * scale[0];
#else
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    float acc = static_cast<float>(w[ci * wr]) * xv[0];
    for (int j = 1; j < K; j++) {
      const float p = static_cast<float>(w[ci * wr + j * wc]) * xv[j];
      acc = acc + p;
    }
    float o = static_cast<float>(static_cast<TW>(acc));
    o = o + xv[K - 1];
    o = o * scale[0];
#endif
    const TO ob = static_cast<TO>(o);
    const size_t oi = size_t(ti) * C + c;
#if MODE == 0
    out[oi] = ob;
#elif MODE == 1
    if (BOUNDARY) {
      out[oi] = static_cast<float>(ob);
    } else {
      const float hv = static_cast<float>(h[ti * int(h_strides[1]) + ci * int(h_strides[2])]);
      const float av = static_cast<float>(ob);
      out[oi] = hv + av;
    }
#else
    const float mv = static_cast<float>(ob);
    const float rv = res[oi];
    out[oi] = static_cast<TH>(rv + mv);
#endif
"""
_convf_kernels: dict = {}


def _convf_kernel(dyn: bool, mode: int):
    key = (dyn, mode)
    kern = _convf_kernels.get(key)
    if kern is None:
        names = ["s0", "s1", "s2", "x", "w", "scale"]
        if dyn:
            names.append("dyn")
        if mode == 1:
            names.append("h")
        elif mode == 2:
            names.append("res")
        src = f"#define DYN {int(dyn)}\n#define MODE {int(mode)}\n" + _CONVF_SOURCE
        kern = mx.fast.metal_kernel(
            name=f"et_inkling2_convf_{'dyn' if dyn else 'static'}_{mode}",
            input_names=names,
            output_names=["out", "xp"],
            header=_CONVF_HEADER,
            source=src,
            ensure_row_contiguous=False,
        )
        _convf_kernels[key] = kern
    return kern


def conv_fused_supported(x: mx.array, state: tuple, k: int) -> bool:
    return (k == 4 and conv_window_supported(x, state) and x.shape[1] <= 8
            and mx.default_device() == mx.gpu)


def conv_fused(x: mx.array, w: mx.array, state: tuple, scale: float, *, dyn: mx.array | None = None,
               heads: int = 1, h: mx.array | None = None, boundary: bool = False,
               res: mx.array | None = None, out_dtype=None):
    """The row-tuple short conv (``model_impl._static_conv_window`` / ``_static_conv_rows``, or
    the dynamic forms with ``dyn``) in one launch. Returns ``(y, xp)``: xp the FP32 window
    [1, K - 1 + L, C]; y the conv output in x's dtype (no epilogue), the FP32 ``residual``
    (``h`` given: MODE 1) or ``(res + f32(conv)).astype(out_dtype)`` (``res`` given: MODE 2).
    VERDICT candidate (``model_impl.RUNTIME_G_CONVF``)."""
    _, length, c = x.shape
    k = w.shape[0] if dyn is not None else w.shape[-1]
    mode = 1 if h is not None else (2 if res is not None else 0)
    s0, s1, s2 = state
    inputs = [s0.reshape(-1), s1.reshape(-1), s2.reshape(-1), x, w,
              mx.array([scale], dtype=mx.float32)]
    template = [("C", int(c)), ("K", int(k)), ("TO", x.dtype)]
    if dyn is not None:
        inputs.append(dyn)
        template.append(("D", int(c // heads)))
    else:
        template.append(("TW", w.dtype))
    if mode == 1:
        inputs.append(h)
        template.append(("BOUNDARY", bool(boundary)))
        y_dtype = mx.float32
    elif mode == 2:
        inputs.append(res)
        template.append(("TH", out_dtype))
        y_dtype = out_dtype
    else:
        y_dtype = x.dtype
    y, xp = _convf_kernel(dyn is not None, mode)(
        inputs=inputs,
        template=template,
        grid=(c, length, 1),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[(1, length, c), (1, k - 1 + length, c)],
        output_dtypes=[y_dtype, mx.float32],
    )
    return y, xp


# TASK native-prefill-glue-a, R1: the prefill chunk's short causal convs (``_static_conv`` /
# ``_dynamic_conv`` with an array state, T > 16 rows) as ONE pass each. Stock runs them eagerly:
# AsType x -> f32, Concatenate [state, xf], K Multiply + K-1 Add (one full [T, C] f32 tensor
# each), and for the static conv AsType -> w.dtype, AsType -> f32, Add xf, Multiply scale, AsType
# out -- ~14 full passes (R0: ~566 MB per h-width conv at T = 2048). Here each output element
# reads its K window rows once and computes the same products, in the same order, in the same
# types and rounding points: every product and partial sum is a separately rounded f32 op (FP
# contraction off, so no fused multiply-add), the static conv rounds through the weight dtype
# before the residual add, as stock. The window itself is not materialized: the only consumer
# of a prefill window is the caller's ``window[:, -(K-1):]`` state cut, so the kernel writes
# those K-1 rows (the exact f32 widening of x's last rows) as its second output.
_PREFILL_CONV_HEADER = """
#pragma clang fp contract(off)
"""

_PREFILL_STATIC_CONV_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (c >= C) return;
    const int L = int(x_shape[1]);
    const int ci = int(c);
    const int ti = int(t);
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    const int sr = int(state_strides[1]);
    const int sc = int(state_strides[2]);
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    float xv[K];
    for (int j = 0; j < K; j++) {
      const int r = ti + j;  // row of the stock window [state, xf]
      xv[j] = r < K - 1 ? static_cast<float>(state[r * sr + ci * sc])
                        : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc]);
    }
    // stock: out = w[:, 0] * xp[0:L]; out = out + w[:, j] * xp[j:j+L] (f32, each op rounded)
    float acc = static_cast<float>(w[ci * wr]) * xv[0];
    for (int j = 1; j < K; j++) {
      const float p = static_cast<float>(w[ci * wr + j * wc]) * xv[j];
      acc = acc + p;
    }
    // stock: (out.astype(w.dtype).astype(f32) + xf) * scale, then .astype(x.dtype)
    float o = static_cast<float>(static_cast<TW>(acc));
    o = o + xv[K - 1];
    o = o * scale[0];
    out[size_t(ti) * C + c] = static_cast<TO>(o);
    if (ti >= L - (K - 1)) {
      nstate[size_t(ti - (L - (K - 1))) * C + c] = xv[K - 1];
    }
"""

_PREFILL_DYNAMIC_CONV_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (c >= C) return;
    const int L = int(x_shape[1]);
    const int ci = int(c);
    const int ti = int(t);
    const int head = ci / D;
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    const int sr = int(state_strides[1]);
    const int sc = int(state_strides[2]);
    const int dr = int(dyn_strides[1]);
    const int dc = int(dyn_strides[2]);
    const int wr = int(sw_strides[0]);
    const int wc = int(sw_strides[1]);
    float xv[K];
    for (int j = 0; j < K; j++) {
      const int r = ti + j;
      xv[j] = r < K - 1 ? static_cast<float>(state[r * sr + ci * sc])
                        : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc]);
    }
    // stock, lag = 0..K-1: window = xp[K-1-lag : K-1-lag+L];
    //   tap = static_w[lag] + dyn[..., lag]; term = window * tap; out = out + term
    const int db = ti * dr + head * K * dc;
    float acc = 0.0f;
    for (int lag = 0; lag < K; lag++) {
      const float tap = static_cast<float>(sw[lag * wr + ci * wc])
                      + static_cast<float>(dyn[db + lag * dc]);
      const float term = xv[K - 1 - lag] * tap;
      acc = lag == 0 ? term : acc + term;
    }
    // stock: (out + xf) * scale, then .astype(x.dtype)
    float o = acc + xv[K - 1];
    o = o * scale[0];
    out[size_t(ti) * C + c] = static_cast<TO>(o);
    if (ti >= L - (K - 1)) {
      nstate[size_t(ti - (L - (K - 1))) * C + c] = xv[K - 1];
    }
"""
_prefill_conv_kernels: dict = {}


def _prefill_conv_kernel(which: str):
    kern = _prefill_conv_kernels.get(which)
    if kern is None:
        static = which == "static"
        kern = mx.fast.metal_kernel(
            name=f"et_inkling2_prefill_{which}_conv",
            input_names=["x", "w", "state", "scale"] if static else ["x", "dyn", "sw", "state", "scale"],
            output_names=["out", "nstate"],
            source=_PREFILL_STATIC_CONV_SOURCE if static else _PREFILL_DYNAMIC_CONV_SOURCE,
            header=_PREFILL_CONV_HEADER,
            ensure_row_contiguous=False,
        )
        _prefill_conv_kernels[which] = kern
    return kern


def prefill_conv_supported(x: mx.array, state, k: int) -> bool:
    """Predicates of ``prefill_static_conv`` / ``prefill_dynamic_conv`` (else stock):
    GPU, one row, an evaluated-shape [1, k-1, C] FP32 array state, at least k-1 rows."""
    return (
        mx.default_device() == mx.gpu
        and isinstance(state, mx.array)
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[1] >= k - 1
        and state.shape == (1, k - 1, x.shape[2])
        and state.dtype == mx.float32
        and mx.issubdtype(x.dtype, mx.floating)
    )


def prefill_static_conv(x: mx.array, w: mx.array, state: mx.array, scale: float):
    """``model_impl._static_conv`` (array state) in one launch: returns the output and the
    window's last ``K - 1`` rows (the next state; array_equal to stock's ``xp[:, -(K-1):]``).

    VERDICT candidate (TASK native-prefill-glue-a, R1; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_CONV``)."""
    _, length, c = x.shape
    k = w.shape[-1]
    return _prefill_conv_kernel("static")(
        inputs=[x, w, state, mx.array([scale], dtype=mx.float32)],
        template=[("C", int(c)), ("K", int(k)), ("TW", w.dtype), ("TO", x.dtype)],
        grid=(c, length, 1),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[x.shape, (1, k - 1, c)],
        output_dtypes=[x.dtype, mx.float32],
    )


def prefill_dynamic_conv(x: mx.array, dyn: mx.array, static_w: mx.array, state: mx.array,
                         heads: int, scale: float):
    """``model_impl._dynamic_conv`` (array state) in one launch; ``dyn`` is the [1, L, heads * K]
    tap projection (a view is fine). Returns the output and the next state (see
    ``prefill_static_conv``).

    VERDICT candidate (TASK native-prefill-glue-a, R1; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_CONV``)."""
    _, length, c = x.shape
    k = static_w.shape[0]
    return _prefill_conv_kernel("dynamic")(
        inputs=[x, dyn, static_w, state, mx.array([scale], dtype=mx.float32)],
        template=[("C", int(c)), ("K", int(k)), ("D", int(c // heads)), ("TO", x.dtype)],
        grid=(c, length, 1),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[x.shape, (1, k - 1, c)],
        output_dtypes=[x.dtype, mx.float32],
    )


# TASK native-prefill-glue-b, R2: the prefill chunk's loop-message glue (``_mix_messages`` with
# ``rows_cut`` false, T > 16 rows) as ONE pass for the head and ONE for the tail. Stock runs it
# eagerly: the head is ``stack([unit_rms(x), unit_rms(message)], 1).astype(bf16).astype(f32)``
# (the strided message view is copied before its RMSNorm; R0: ~1019 MB per mix3 call at T = 2048),
# the tail ``(1 - tanh(gf)) * x + tanh(gg) * message`` (two tanh, 1 - f, two Multiply, Add; ~849
# MB). The head kernel is ``_RMS_SOURCE``'s per-row copy of MLX 0.32.4's ``rms_single_row`` (row
# reduction order is per row, so it does not depend on the row count) reading each x / message
# row in place through its strides and writing ``float(bf16(x * inv_mean))`` straight into the
# stacked [2N, rows, H] layout the down projection reads (compiled in the default contraction
# mode, like ``_RMS_SOURCE``). The tail computes the same four f32 ops per element, each
# separately rounded (FP contraction off, no fused multiply-add), with
# MLX's ``metal::precise::tanh``. Offsets are 32-bit (a [1, 2048, 4, 2304] message is 18.9 M
# elements).
_PREFILL_MIX_HEADER = """
#pragma clang fp contract(off)
"""

_PREFILL_MIX_HEAD_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int s = int(gid) / rows;       // stacked slot: 2 * input + (0 = x, 1 = message)
    const int r = int(gid) - s * rows;   // row = b * L + l
    const int ii = s >> 1;
    const int bi = r / L;
    const int li = r - bi * L;
    const device float* src;
    int es;
    if ((s & 1) != 0) {
      src = msg + ii * int(msg_strides[0]) + bi * int(msg_strides[1]) + li * int(msg_strides[2]);
      es = int(msg_strides[3]);
    } else {
      src = x + ii * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2]);
      es = int(x_strides[3]);
    }
    const int c0 = int(lid) * NR;
    float xv[NR];
    float acc = 0;
    if (c0 + NR <= D) {
      for (int i = 0; i < NR; i++) {
        float xi = src[(c0 + i) * es];
        xv[i] = xi;
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < NR; i++) {
        if ((c0 + i) < D) {
          float xi = src[(c0 + i) * es];
          xv[i] = xi;
          acc += xi * xi;
        }
      }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
      local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
      local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
      acc = simd_sum(local_sums[simd_lane_id]);
      if (simd_lane_id == 0) {
        local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* outr = out + size_t(gid) * D + c0;
    for (int i = 0; i < NR; i++) {
      if ((c0 + i) < D) {
        // stock: rms_norm (w = 1: 1 * float(x * inv_mean)), AsType bf16, AsType f32
        const float t = xv[i] * local_inv_mean[0];
        outr[i] = static_cast<float>(static_cast<TB>(t));
      }
    }
"""

_PREFILL_MIX_TAIL_SOURCE = """
    const uint j = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint ii = thread_position_in_grid.z;
    if (j >= uint(H)) return;
    const int L = int(x_shape[2]);
    const size_t rows = size_t(x_shape[1]) * size_t(L);
    const int ri = int(r);
    const int bi = ri / L;
    const int li = ri - bi * L;
    const int ji = int(j);
    const int ib = int(ii);
    const int gb = ib * int(gates_strides[0]) + ri * int(gates_strides[1]);
    const int gc = int(gates_strides[2]);
    // stock: gain = tanh(gates[..., :H]); forget = tanh(gates[..., H:])
    const float gain = metal::precise::tanh(gates[gb + ji * gc]);
    const float forget = metal::precise::tanh(gates[gb + (H + ji) * gc]);
    const float xv = x[ib * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2])
                       + ji * int(x_strides[3])];
    const float mv = msg[ib * int(msg_strides[0]) + bi * int(msg_strides[1])
                         + li * int(msg_strides[2]) + ji * int(msg_strides[3])];
    // stock: (1.0 - forget) * x + gain * message, every op a separately rounded f32 op
    const float a = 1.0f - forget;
    const float b = a * xv;
    const float c = gain * mv;
    out[(size_t(ib) * rows + size_t(ri)) * H + j] = b + c;
"""
_prefill_mix_kernels: dict = {}


def _prefill_mix_kernel(which: str):
    kern = _prefill_mix_kernels.get(which)
    if kern is None:
        head = which == "head"
        kern = mx.fast.metal_kernel(
            name=f"et_inkling2_prefill_mix_{which}",
            input_names=["x", "msg", "eps"] if head else ["gates", "x", "msg"],
            output_names=["out"],
            source=_PREFILL_MIX_HEAD_SOURCE if head else _PREFILL_MIX_TAIL_SOURCE,
            # The head is compiled like ``_RMS_SOURCE`` (default FP contraction, as MLX's
            # ``rms_single_row``: ``acc += xi * xi`` may be a fused multiply-add there too);
            # R2 v1 put contract(off) on the head as well and 31 of 12288 rows at T = 2048 moved
            # by one bf16 ULP (``runs/native-prefill-glue-b/r2/debug-split.log``).
            header="" if head else _PREFILL_MIX_HEADER,
            ensure_row_contiguous=False,
        )
        _prefill_mix_kernels[which] = kern
    return kern


def prefill_mix_supported(x: mx.array, message: mx.array) -> bool:
    """Predicates of ``prefill_mix_head`` / ``prefill_mix_tail`` (else stock): GPU, FP32
    [N, B, L, H] ``x`` and ``message`` of one shape, H <= 4096 (``rms_single_row``), and fewer
    than 2^31 elements per operand (32-bit offsets)."""
    return (
        mx.default_device() == mx.gpu
        and x.ndim == 4
        and tuple(message.shape) == tuple(x.shape)
        and x.dtype == mx.float32
        and message.dtype == mx.float32
        and x.shape[-1] <= 4096
        and 4 * x.size < (1 << 31)
    )


def prefill_mix_head(x: mx.array, message: mx.array, eps: float = 1e-6) -> mx.array:
    """``mx.stack([unit_rms(x), unit_rms(message)], 1).astype(bf16).astype(f32)`` reshaped to
    [2N, B * L, H], one launch; ``x`` / ``message`` may be strided views. array_equal to stock.

    VERDICT candidate (TASK native-prefill-glue-b, R2; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_MIX``)."""
    n, b, length, d = x.shape
    rows = b * length
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    return _prefill_mix_kernel("head")(
        inputs=[x, message, mx.array([eps], dtype=mx.float32)],
        template=[("D", int(d)), ("TB", mx.bfloat16)],
        grid=(2 * n * rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(2 * n, rows, d)],
        output_dtypes=[mx.float32],
    )[0]


# TASK native-prefill-glue-r2-c, R4: vectorized ``float4`` load/store + sliding ``x``
# deduplication for ``prefill_mix_head`` (prefill chunks only, ``model_impl.RUNTIME_P_MIX_HEAD_OPT``;
# decode and exact verify keep ``prefill_mix_head`` byte-for-byte unchanged). Paired with passing
# ``x_in`` as a view of ``mixed`` in ``Inkling2Layer._pre`` (broadcast 3x for sliding, strided 3
# columns for full), eliminating the [3, B, L, H] FP32 ``mx.stack`` copy (~56.6 MB x 1200 calls/e100k)
# and computing the shared sliding ``x`` unit-RMS once per row instead of 3x. Compiled in default FP
# contraction mode (like ``_PREFILL_MIX_HEAD_SOURCE`` / ``_RMS_SOURCE``) -> array_equal.
_PREFILL_MIX_HEAD_OPT_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int N = int(x_shape[0]);
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int c0 = int(lid) * NR;

    int is_msg, ii, r;
    if (DEDUP_X) {
        const int slot = int(gid) / rows;
        r = int(gid) - slot * rows;
        if (slot < N) {
            is_msg = 1;
            ii = slot;
        } else {
            is_msg = 0;
            ii = 0;
        }
    } else {
        const int s = int(gid) / rows;
        r = int(gid) - s * rows;
        is_msg = s & 1;
        ii = s >> 1;
    }
    const int bi = r / L;
    const int li = r - bi * L;
    const device float* src;
    int es;
    bool src_vec4;
    if (is_msg) {
        src = msg + int64_t(ii) * msg_strides[0] + int64_t(bi) * msg_strides[1]
              + int64_t(li) * msg_strides[2];
        es = int(msg_strides[3]);
        src_vec4 = (D % 4 == 0) && (es == 1)
            && ((msg_strides[0] & 3) == 0) && ((msg_strides[1] & 3) == 0)
            && ((msg_strides[2] & 3) == 0);
    } else {
        src = x + int64_t(ii) * x_strides[0] + int64_t(bi) * x_strides[1]
              + int64_t(li) * x_strides[2];
        es = int(x_strides[3]);
        src_vec4 = (D % 4 == 0) && (es == 1)
            && ((x_strides[0] & 3) == 0) && ((x_strides[1] & 3) == 0)
            && ((x_strides[2] & 3) == 0);
    }
    float xv[NR];
    float acc = 0.0f;
    if (c0 + NR <= D) {
        if (src_vec4) {
            const float4 v4 = *(const device float4*)(src + c0);
            for (int i = 0; i < NR; ++i) {
                float xi = v4[i];
                xv[i] = xi;
                acc += xi * xi;
            }
        } else {
            for (int i = 0; i < NR; ++i) {
                float xi = src[(c0 + i) * es];
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                float xi = src[(c0 + i) * es];
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv_mean[0];
    if (D % 4 == 0 && c0 + NR <= D) {
        float4 ov;
        for (int i = 0; i < NR; ++i) {
            ov[i] = static_cast<float>(static_cast<TB>(xv[i] * inv));
        }
        if (DEDUP_X && !is_msg) {
            for (int k = 0; k < N; ++k) {
                const size_t s_out = size_t(2 * k) * size_t(rows) + size_t(r);
                *(device float4*)(out + s_out * D + c0) = ov;
            }
        } else {
            const size_t s_out = size_t(2 * ii + is_msg) * size_t(rows) + size_t(r);
            *(device float4*)(out + s_out * D + c0) = ov;
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                const float o = static_cast<float>(static_cast<TB>(xv[i] * inv));
                if (DEDUP_X && !is_msg) {
                    for (int k = 0; k < N; ++k) {
                        const size_t s_out = size_t(2 * k) * size_t(rows) + size_t(r);
                        out[s_out * D + c0 + i] = o;
                    }
                } else {
                    const size_t s_out = size_t(2 * ii + is_msg) * size_t(rows) + size_t(r);
                    out[s_out * D + c0 + i] = o;
                }
            }
        }
    }
"""
_prefill_mix_head_opt_kernel = None


def prefill_mix_head_opt_supported(x: mx.array, message: mx.array) -> bool:
    """Predicates of ``prefill_mix_head_opt`` (same as ``prefill_mix_supported``)."""
    return prefill_mix_supported(x, message)


def prefill_mix_head_opt(
    x: mx.array,
    message: mx.array,
    eps: float = 1e-6,
    dedup_x: bool = False,
) -> mx.array:
    """Vectorized ``float4`` + optional sliding ``x`` deduplication variant of
    ``prefill_mix_head``. ``dedup_x=True`` requires all ``N`` slices of ``x`` along axis 0 to be
    identical (e.g. ``mx.broadcast_to`` of a single sliding column). ``array_equal`` to
    ``prefill_mix_head``.

    VERDICT candidate default ON (TASK native-prefill-glue-r2-c, R4; prefill chunks only,
    ``model_impl.RUNTIME_P_MIX_HEAD_OPT``; measured 2026-11-26, M5 Ultra,
    runs/native-prefill-glue-r2-c/r4/r4_results.json): synthetic 32/32 array_equal (D=2304 vec4
    and D=2306 scalar fallback, rows 17/64/1023/2048, sliding broadcast dedup, full strided, post
    N=1, non-unit inner stride es=2 fallback); real prefill per-call 140/140 mix_pre_sw + 28/28
    mix_pre_fu + 168/168 mix_post array_equal; whole-prefill logits/last-64-KV/576-conv
    array_equal on e1k/e10k/e100k; 0 calls on decode + exact verify; paired AB BA AB BA AB (MTP
    on, 0 swapouts): e100k TTFT 24.6725 -> 24.5690 s (+0.1334 s / +0.54% median, 5/5 positive,
    peak 39.63 -> 39.61 GB [39.57 GB in 4/5 pairs]), e10k TTFT 1.9465 -> 1.9357 s (+0.0093 s /
    +0.48%, 5/5 positive, peak 22.76 -> 22.71 GB), e1k TTFT 0.2416 -> 0.2393 s (+0.86%, peak
    20.95 -> 20.89 GB), e1k TPOT/256 8.572 -> 8.573 ms (+0.011%), tokens identical in all 30
    generations."""
    global _prefill_mix_head_opt_kernel
    if _prefill_mix_head_opt_kernel is None:
        _prefill_mix_head_opt_kernel = mx.fast.metal_kernel(
            name="et_inkling2_prefill_mix_head_opt",
            input_names=["x", "msg", "eps"],
            output_names=["out"],
            source=_PREFILL_MIX_HEAD_OPT_SOURCE,
            header="",
            ensure_row_contiguous=False,
        )
    n, b, length, d = x.shape
    rows = b * length
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    dedup = bool(dedup_x) and n > 1
    slots = (n + 1) if dedup else (2 * n)
    return _prefill_mix_head_opt_kernel(
        inputs=[x, message, mx.array([float(eps)], dtype=mx.float32)],
        template=[("D", int(d)), ("TB", mx.bfloat16), ("DEDUP_X", dedup)],
        grid=(slots * rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(2 * n, rows, d)],
        output_dtypes=[mx.float32],
    )[0]


def prefill_mix_tail(gates: mx.array, x: mx.array, message: mx.array) -> mx.array:
    """``(1 - tanh(gates[..., H:])) * x + tanh(gates[..., :H]) * message`` for the [N, B * L, 2H]
    FP32 ``gates`` and [N, B, L, H] ``x`` / ``message`` (views are fine), one launch, returns a
    contiguous [N, B, L, H] FP32 array. array_equal to stock.

    VERDICT candidate (TASK native-prefill-glue-b, R2; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_MIX``)."""
    n, b, length, h = x.shape
    rows = b * length
    return _prefill_mix_kernel("tail")(
        inputs=[gates, x, message],
        template=[("H", int(h))],
        grid=(h, rows, n),
        threadgroup=(min(256, h), 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]


# TASK native-prefill-glue-r2-c, R2: fuse ``prefill_mix_tail`` + ``rms_norm_fused`` into one
# pass (prefill chunks only, ``model_impl.RUNTIME_P_MIX_TAIL_RMS``; decode and verify never reach
# it). Eliminates the [N, B, L, H] FP32 intermediate round-trip (56.6 MB for N=3 / 18.9 MB for
# N=1 at L=2048, H=2304) and the separate RMSNorm launch across 2400 calls/e100k.
# Exact FP-contraction split: ``et_mix_elem_no_fma`` carries ``#pragma clang fp contract(off)``
# (exact match to ``prefill_mix_tail``), while the RMS sum ``acc += xi * xi`` and reduction run in
# default contraction mode (exact match to ``_RMS_SOURCE`` / MLX ``rms_single_row``).
_PREFILL_MIX_TAIL_RMS_HEADER = """
inline float et_mix_elem_no_fma(float g_in, float f_in, float xv, float mv) {
#pragma clang fp contract(off)
    const float gain = metal::precise::tanh(g_in);
    const float forget = metal::precise::tanh(f_in);
    const float a = 1.0f - forget;
    const float b = a * xv;
    const float c = gain * mv;
    return b + c;
}
"""

_PREFILL_MIX_TAIL_RMS_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int ib = int(gid) / rows;
    const int ri = int(gid) - ib * rows;
    const int bi = ri / L;
    const int li = ri - bi * L;
    const int c0 = int(lid) * NR;

    const device float* gp = gates + int64_t(ib) * gates_strides[0]
                           + int64_t(ri) * gates_strides[1];
    const int gc = int(gates_strides[2]);
    const device float* xp = x + int64_t(ib) * x_strides[0]
                           + int64_t(bi) * x_strides[1]
                           + int64_t(li) * x_strides[2];
    const int xc = int(x_strides[3]);
    const device float* mp = msg + int64_t(ib) * msg_strides[0]
                           + int64_t(bi) * msg_strides[1]
                           + int64_t(li) * msg_strides[2];
    const int mc = int(msg_strides[3]);

    const bool vec4 = (D % 4 == 0)
        && gc == 1 && xc == 1 && mc == 1
        && ((gates_strides[0] & 3) == 0) && ((gates_strides[1] & 3) == 0)
        && ((x_strides[0] & 3) == 0) && ((x_strides[1] & 3) == 0) && ((x_strides[2] & 3) == 0)
        && ((msg_strides[0] & 3) == 0) && ((msg_strides[1] & 3) == 0) && ((msg_strides[2] & 3) == 0);

    float xv[NR];
    float acc = 0.0f;
    if (c0 + NR <= D) {
        if (vec4) {
            const float4 g4 = *(const device float4*)(gp + c0);
            const float4 f4 = *(const device float4*)(gp + D + c0);
            const float4 x4 = *(const device float4*)(xp + c0);
            const float4 m4 = *(const device float4*)(mp + c0);
            for (int i = 0; i < NR; ++i) {
                float xi = et_mix_elem_no_fma(g4[i], f4[i], x4[i], m4[i]);
                xv[i] = xi;
                acc += xi * xi;
            }
        } else {
            for (int i = 0; i < NR; ++i) {
                const int ji = c0 + i;
                float xi = et_mix_elem_no_fma(gp[ji * gc], gp[(D + ji) * gc],
                                              xp[ji * xc], mp[ji * mc]);
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            const int ji = c0 + i;
            if (ji < D) {
                float xi = et_mix_elem_no_fma(gp[ji * gc], gp[(D + ji) * gc],
                                              xp[ji * xc], mp[ji * mc]);
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + static_cast<float>(eps[0]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device TW* wp = MULTI_W ? (ib == 0 ? w0 : (ib == 1 ? w1 : w2)) : w0;
    const int ws = MULTI_W
        ? (ib == 0 ? int(w0_strides[0]) : (ib == 1 ? int(w1_strides[0]) : int(w2_strides[0])))
        : int(w0_strides[0]);
    device TO* outr = out + size_t(gid) * D + c0;
    if (c0 + NR <= D) {
        for (int i = 0; i < NR; ++i) {
            const float wi = static_cast<float>(wp[(c0 + i) * ws]);
            const float t = xv[i] * local_inv_mean[0];
            outr[i] = static_cast<TO>(wi * t);
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                const float wi = static_cast<float>(wp[(c0 + i) * ws]);
                const float t = xv[i] * local_inv_mean[0];
                outr[i] = static_cast<TO>(wi * t);
            }
        }
    }
"""
_prefill_mix_tail_rms_kernel = None


def prefill_mix_tail_rms_supported(
    x: mx.array,
    message: mx.array,
    w0: mx.array,
    w1: mx.array | None = None,
    w2: mx.array | None = None,
) -> bool:
    """Predicates of ``prefill_mix_tail_rms`` (else unfused ``prefill_mix_tail`` + ``rms_norm_fused``):
    ``prefill_mix_supported(x, message)``, 32-bit gates offset (``8 * x.size < 2^31``), 1D floating
    weight(s) matching ``H`` (3 weights of matching shape/dtype when ``MULTI_W`` on ``N == 3``)."""
    if not (
        prefill_mix_supported(x, message)
        and 8 * x.size < (1 << 31)
        and w0.ndim == 1
        and w0.shape[0] == x.shape[3]
        and mx.issubdtype(w0.dtype, mx.floating)
    ):
        return False
    if w1 is not None or w2 is not None:
        return (
            w1 is not None
            and w2 is not None
            and x.shape[0] == 3
            and w1.shape == w0.shape
            and w2.shape == w0.shape
            and w1.dtype == w0.dtype
            and w2.dtype == w0.dtype
        )
    return True


def prefill_mix_tail_rms(
    gates: mx.array,
    x: mx.array,
    message: mx.array,
    w0: mx.array,
    eps: float,
    out_dtype,
    w1: mx.array | None = None,
    w2: mx.array | None = None,
) -> mx.array:
    """Fused ``rms_norm_fused(prefill_mix_tail(gates, x, message), w, eps, out_dtype)`` in one
    launch (``MULTI_W=True`` selects ``w0``/``w1``/``w2`` per ``n in 0..2`` for full-attention
    ``q/k/v_input_norm``; ``MULTI_W=False`` shares ``w0`` across ``n`` for sliding ``attn_norm``
    and post-MLP ``mlp_norm``). ``x`` and ``message`` may be strided views; returns contiguous
    ``[N, B, L, H]`` in ``out_dtype``. ``array_equal`` to the unfused sequence.

    VERDICT candidate default ON (TASK native-prefill-glue-r2-c, R2; prefill chunks only,
    ``model_impl.RUNTIME_P_MIX_TAIL_RMS``; measured 2026-11-26, M5 Ultra,
    runs/native-prefill-glue-r2-c/r2/r2_results.json): synthetic 48/48 array_equal (D=2304 vec4
    and D=2306 scalar fallback, rows 17/64/1023/2048, bf16/fp16, N=3 shared/multi & N=1 strided);
    real prefill per-call 140/140 mix_pre_sw + 28/28 mix_pre_fu + 168/168 mix_post array_equal;
    whole-prefill logits/KV/576-conv array_equal on e1k/e10k/e100k; 0 calls on decode + exact
    verify; paired AB BA AB BA AB (MTP on, 0 swapouts): e100k TTFT 24.8686 -> 24.6881 s (+0.1864 s
    / +0.75% median, 5/5 positive, peak 39.66 -> 39.63 GB), e10k TTFT 1.9670 -> 1.9464 s (+0.0223 s
    / +1.14%, 5/5 positive, peak 22.79 -> 22.76 GB), e1k TTFT 0.2443 -> 0.2418 s (+0.79%), e1k
    TPOT/256 8.595 -> 8.591 ms (-0.041%), tokens identical in all 30 generations."""
    global _prefill_mix_tail_rms_kernel
    if _prefill_mix_tail_rms_kernel is None:
        _prefill_mix_tail_rms_kernel = mx.fast.metal_kernel(
            name="et_inkling2_prefill_mix_tail_rms",
            input_names=["gates", "x", "msg", "w0", "w1", "w2", "eps"],
            output_names=["out"],
            header=_PREFILL_MIX_TAIL_RMS_HEADER,
            source=_PREFILL_MIX_TAIL_RMS_SOURCE,
            ensure_row_contiguous=False,
        )
    n, b, length, d = x.shape
    rows = b * length
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    multi_w = w1 is not None and w2 is not None
    eps_a = mx.array([float(eps)], dtype=mx.float32)
    return _prefill_mix_tail_rms_kernel(
        inputs=[gates, x, message, w0, w1 if multi_w else w0, w2 if multi_w else w0, eps_a],
        template=[
            ("D", int(d)),
            ("TW", w0.dtype),
            ("TO", out_dtype),
            ("MULTI_W", bool(multi_w)),
        ],
        grid=(n * rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )[0]


# TASK native-prefill-glue-b, R3: the prefill chunk's remaining eager glue chains as one pass
# each (prefill rows only, ``model_impl.RUNTIME_P_FUSED_EPI``; decode and verify never reach them).
# * gate_out: stock ``out.transpose(0, 2, 1, 3).reshape(b, L, -1)`` (a copy),
#   ``(out.astype(f32) * sigmoid(gate.astype(f32))).astype(gate.dtype)`` (AsType, AsType, Sigmoid,
#   Multiply, AsType). One kernel reads the head-major attention output and the strided gate in
#   place and applies MLX 0.32.4's ``Sigmoid`` body (unary_ops.h:
#   ``y = 1 / (1 + metal::precise::exp(metal::abs(x))); x < 0 ? y : 1 - y``), the f32 product and
#   the output cast, FP contraction off.
# * residual + unit-RMS: stock ``residual = h.astype(f32) + a.astype(f32)`` (the boundary layers:
#   ``a.astype(f32)``) and ``unit_rms(residual)``. One kernel copies ``_RMS_SOURCE`` (MLX
#   ``rms_single_row``, default contraction like the R2 head) with the residual formed in
#   registers (exact widenings and the same f32 add) and writes both the residual and its norm.
# * post residual: stock ``(residual + m.astype(f32)).astype(h.dtype)`` (AsType, Add, AsType).
_PREFILL_EPI_HEADER = """
#pragma clang fp contract(off)
"""

_PREFILL_GATE_OUT_SOURCE = """
    const uint c = thread_position_in_grid.x;   // channel = head * HD + d
    const uint r = thread_position_in_grid.y;   // row = b * L + l
    if (c >= uint(C)) return;
    const int64_t L = gate_shape[1];
    const int64_t ri = int64_t(r);
    const int64_t bi = ri / L;
    const int64_t li = ri - bi * L;
    const int64_t ci = int64_t(c);
    const int64_t hi = ci / HD;
    const int64_t di = ci - hi * HD;
    const float ov = static_cast<float>(attn[bi * attn_strides[0] + hi * attn_strides[1]
                                             + li * attn_strides[2] + di * attn_strides[3]]);
    const float gv = static_cast<float>(gate[bi * gate_strides[0] + li * gate_strides[1]
                                             + ci * gate_strides[2]]);
    // stock Sigmoid (f32): y = 1 / (1 + precise::exp(|x|)); x < 0 ? y : 1 - y
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
    const float sg = (gv < 0) ? y : 1.0f - y;
    // stock: Multiply (f32), AsType(gate.dtype)
    out[size_t(r) * C + c] = static_cast<T>(ov * sg);
"""

_PREFILL_RESIDUAL_RMS_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const float eps_v = static_cast<float>(eps[0]);
    const size_t base = size_t(gid) * D + lid * NR;
    float xv[NR];
    float acc = 0;
    if (lid * NR + NR <= D) {
      for (int i = 0; i < NR; i++) {
        // stock: h.astype(f32) + a.astype(f32) (boundary: a.astype(f32)), materialized in f32
        float xi = BOUNDARY ? static_cast<float>(a[base + i])
                            : static_cast<float>(h[base + i]) + static_cast<float>(a[base + i]);
        xv[i] = xi;
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < NR; i++) {
        if ((lid * NR + i) < D) {
          float xi = BOUNDARY ? static_cast<float>(a[base + i])
                              : static_cast<float>(h[base + i]) + static_cast<float>(a[base + i]);
          xv[i] = xi;
          acc += xi * xi;
        }
      }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
      local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
      local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
      acc = simd_sum(local_sums[simd_lane_id]);
      if (simd_lane_id == 0) {
        local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps_v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NR; i++) {
      if ((lid * NR + i) < D) {
        res[base + i] = xv[i];
        // stock rms_norm without weight (w = 1): 1 * float(x * inv_mean)
        const float t = xv[i] * local_inv_mean[0];
        nrm[base + i] = 1.0f * t;
      }
    }
"""

_PREFILL_RESIDUAL_OUT_SOURCE = """
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N)) return;
    // stock: (residual + m.astype(f32)).astype(h.dtype)
    out[i] = static_cast<T>(res[i] + static_cast<float>(m[i]));
"""
_prefill_epi_kernels: dict = {}


def _prefill_epi_kernel(which: str):
    kern = _prefill_epi_kernels.get(which)
    if kern is None:
        if which == "gate_out":
            kern = mx.fast.metal_kernel(
                name="et_inkling2_prefill_gate_out",
                input_names=["attn", "gate"],
                output_names=["out"],
                source=_PREFILL_GATE_OUT_SOURCE,
                header=_PREFILL_EPI_HEADER,
                ensure_row_contiguous=False,
            )
        elif which == "residual_rms":
            # Default FP contraction, like ``_RMS_SOURCE`` / MLX ``rms_single_row`` (see the R2
            # head: contract(off) on a copied reduction changes ``acc += xi * xi``).
            kern = mx.fast.metal_kernel(
                name="et_inkling2_prefill_residual_rms",
                input_names=["h", "a", "eps"],
                output_names=["res", "nrm"],
                source=_PREFILL_RESIDUAL_RMS_SOURCE,
            )
        else:
            kern = mx.fast.metal_kernel(
                name="et_inkling2_prefill_residual_out",
                input_names=["res", "m"],
                output_names=["out"],
                source=_PREFILL_RESIDUAL_OUT_SOURCE,
                header=_PREFILL_EPI_HEADER,
            )
        _prefill_epi_kernels[which] = kern
    return kern


def prefill_gate_out_supported(attn: mx.array, gate: mx.array) -> bool:
    """Predicates of ``prefill_gate_out`` (else stock): GPU, a [B, NH, L, HD] attention output
    and a [B, L, NH * HD] gate, both floating."""
    return (
        mx.default_device() == mx.gpu
        and attn.ndim == 4
        and gate.ndim == 3
        and attn.shape[0] == gate.shape[0]
        and attn.shape[2] == gate.shape[1]
        and attn.shape[1] * attn.shape[3] == gate.shape[2]
        and mx.issubdtype(attn.dtype, mx.floating)
        and mx.issubdtype(gate.dtype, mx.floating)
    )


def prefill_gate_out(attn: mx.array, gate: mx.array) -> mx.array:
    """``(attn.transpose(0, 2, 1, 3).reshape(b, L, -1).astype(f32)
    * sigmoid(gate.astype(f32))).astype(gate.dtype)``, one launch (views read in place, 64-bit
    offsets). array_equal to stock.

    VERDICT candidate (TASK native-prefill-glue-b, R3; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_EPI``)."""
    b, nh, length, hd = attn.shape
    c = nh * hd
    return _prefill_epi_kernel("gate_out")(
        inputs=[attn, gate],
        template=[("C", int(c)), ("HD", int(hd)), ("T", gate.dtype)],
        grid=(c, b * length, 1),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[(b, length, c)],
        output_dtypes=[gate.dtype],
    )[0]


def prefill_residual_supported(h: mx.array, a: mx.array) -> bool:
    """Predicates of ``prefill_residual_rms`` (else stock): GPU, h and a of one [B, L, H] shape,
    floating, H <= 4096 (``rms_single_row``)."""
    return (
        mx.default_device() == mx.gpu
        and h.ndim == 3
        and tuple(a.shape) == tuple(h.shape)
        and h.shape[-1] <= 4096
        and mx.issubdtype(h.dtype, mx.floating)
        and mx.issubdtype(a.dtype, mx.floating)
    )


def prefill_residual_rms(h: mx.array, a: mx.array, boundary: bool, eps: float = 1e-6):
    """``residual = h.astype(f32) + a.astype(f32)`` (``boundary``: ``a.astype(f32)``) and
    ``unit_rms(residual)``, one launch; returns both (FP32). array_equal to stock.

    VERDICT candidate (TASK native-prefill-glue-b, R3; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_EPI``)."""
    d = h.shape[-1]
    rows = h.size // d
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    return _prefill_epi_kernel("residual_rms")(
        inputs=[h, a, mx.array([eps], dtype=mx.float32)],
        template=[("D", int(d)), ("BOUNDARY", bool(boundary))],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[h.shape, h.shape],
        output_dtypes=[mx.float32, mx.float32],
    )


def prefill_residual_out(residual: mx.array, m: mx.array, dtype) -> mx.array:
    """``(residual + m.astype(f32)).astype(dtype)`` for an FP32 ``residual`` and ``m`` of the same
    shape, one launch. array_equal to stock.

    VERDICT candidate (TASK native-prefill-glue-b, R3; prefill chunks only,
    ``model_impl.RUNTIME_P_FUSED_EPI``)."""
    n = residual.size
    return _prefill_epi_kernel("residual_out")(
        inputs=[residual, m],
        template=[("N", int(n)), ("T", dtype)],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[residual.shape],
        output_dtypes=[dtype],
    )[0]


# ---------------------------------------------------------------------------------------------
# TASK native-verify-lmhead-screen-a (Stage 4, unit 3): the exact verify's lm_head epilogue and
# argmax, and the certified q8 screen of the verify lm_head.
#
# Compared value. Production computes, per verify row j and vocab row r, c = T(b) + bias[r] with
# b = the BF16 output of ``multirow_gemv`` and T = ``_softcap`` of the widened value (MLX
# astype -> divide -> tanh -> multiply), then ``mx.argmax`` (first index among equal maxima).
# T is evaluated once per BF16 bit pattern by those same MLX ops at prepare time
# (``Model.prepare_verify_head``): ``ttab[bits(b)]`` IS the production FP32 value, and
# ``ttab[bits(b)] + bias[r]`` is the same FP32 add. R0 (runs/.../r0/census.json): T is NOT
# monotone over BF16 (8 decreasing steps of MLX's tanh), so no step below relies on monotonicity.
#
# ArgMax rule (MLX 0.32.4 ``mx.argmax``, probed): init (-inf, index 0); NaN is the maximum (first NaN
# wins); otherwise strictly greater replaces, an equal value only with a smaller index.
# ---------------------------------------------------------------------------------------------
_ARGMAX_BETTER = """
static inline bool et_argmax_better(float v, uint i, float bv, uint bi) {
  // MLX 0.32.4 mx.argmax: NaN is the maximum (first NaN wins), then strictly greater, then the
  // smaller index among equal values (probe: runs/native-verify-lmhead-screen-a/r0/nan-probe.log)
  if (metal::isnan(bv)) return metal::isnan(v) && i < bi;
  if (metal::isnan(v)) return true;
  return v > bv || (v == bv && i < bi);
}
"""
_ARGMAX_COMBINE = """
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
"""

_ARGMAX_P1_SOURCE = """
    // pass 1: per (row, chunk) best (value, first index)
    const uint c = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0;
    const uint base = c * CH;
    for (uint k = 0; k < CH / TG; k++) {
      const uint i = base + k * TG + t;
      if (i < N) {
""" + """
        float v = VALUE_EXPR;
        if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
      }
    }
""" + _ARGMAX_COMBINE + """
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0;
""" + _ARGMAX_COMBINE + """
      if (lane == 0) { pv[r * NC + c] = bv; pi[r * NC + c] = bi; }
    }
"""

_ARGMAX_P2_SOURCE = """
    // pass 2: one threadgroup per row over the NC chunk partials (chunks in index order)
    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0;
    for (uint c = t; c < NC; c += TG) {
      float v = pv[r * NC + c];
      uint i = pi[r * NC + c];
      if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
""" + _ARGMAX_COMBINE + """
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0;
""" + _ARGMAX_COMBINE + """
      if (lane == 0) { out[r] = bi; }
    }
"""
_ARGMAX_TG = 256
_ARGMAX_CH = 2048
_argmax_kernels: dict = {}


def _argmax_kernel(which: str):
    kern = _argmax_kernels.get(which)
    if kern is None:
        if which == "p1_table":
            src = _ARGMAX_P1_SOURCE.replace(
                "VALUE_EXPR", "ttab[as_type<ushort>(vals[r * N + i])] + bias[i]")
            names = ["vals", "ttab", "bias"]
        elif which == "p1_plain":
            src = _ARGMAX_P1_SOURCE.replace("VALUE_EXPR", "static_cast<float>(vals[r * N + i])")
            names = ["vals"]
        else:
            src, names = _ARGMAX_P2_SOURCE, ["pv", "pi"]
        kern = mx.fast.metal_kernel(
            name=f"et_inkling2_argmax_{which}", input_names=names,
            output_names=["pv", "pi"] if which != "p2" else ["out"], source=src,
            header=_ARGMAX_BETTER)
        _argmax_kernels[which] = kern
    return kern


def argmax_rows(vals: mx.array, ttab: mx.array | None = None, bias: mx.array | None = None) -> mx.array:
    """First-index argmax over the last axis of a 2-D ``vals`` [R, N], two passes (chunk partials,
    then one threadgroup per row), uint32 [R] like ``mx.argmax``. With ``ttab``/``bias`` (``vals`` BF16) the compared
    value is ``ttab[bits(v)] + bias[i]`` (the production verify epilogue, see above); without, the
    widened value itself (``vals`` FP32: the draft's Markov-step argmax).

    VERDICT candidate (TASK native-verify-lmhead-screen-a, rung 0; ``model_impl.RUNTIME_V_ARGMAX_PAR``).
    ``mx.argmax`` over a [V] row is one threadgroup per row (43 us for V = 201,024, T1 R6d)."""
    rows, n = vals.shape
    nc = (n + _ARGMAX_CH - 1) // _ARGMAX_CH
    if ttab is not None:
        inputs, which = [vals, ttab, bias], "p1_table"
    else:
        inputs, which = [vals], "p1_plain"
    pv, pi = _argmax_kernel(which)(
        inputs=inputs,
        template=[("N", int(n)), ("NC", int(nc)), ("CH", _ARGMAX_CH), ("TG", _ARGMAX_TG)],
        grid=(nc * _ARGMAX_TG, rows, 1), threadgroup=(_ARGMAX_TG, 1, 1),
        output_shapes=[(rows, nc), (rows, nc)], output_dtypes=[mx.float32, mx.uint32])
    return _argmax_kernel("p2")(
        inputs=[pv, pi], template=[("NC", int(nc)), ("TG", _ARGMAX_TG)],
        grid=(_ARGMAX_TG, rows, 1), threadgroup=(_ARGMAX_TG, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.uint32])[0]


# --- certified q8 screen ------------------------------------------------------------------------
# For verify row x_j (BF16, widened exactly) and vocab row r: S = sum_k W[r,k] x_k (exact real);
# the production kernel's FP32 accumulation a satisfies |a - S| <= 77 u sum|W||x| (72 sequential
# FMAs + 5 shuffle levels, u = 2^-24). The screen copy is MLX's affine q8 g64 of the BF16 head
# (``mx.quantize``; deq = s q + b with BF16 s, b), E[r,g] >= max_g |W - deq| rounded UP to BF16
# (prepare time, FP32 with margins), so |S - D| <= sum_g E[r,g] ||x_g||_1 with D = sum deq x, and
# the screen's own FP32 evaluation of D has |l~ - D| <= 25 u M ||x||_1 (M = max 255|s| + |b|).
# Bound B = (1 + 2^-14) sum_g E ||x_g||_1 + CA ||x||_1, so a in [l~ - B, l~ + B].
# Selection: L* = max_r (l~ - B) over valid rows; v* = BF16 round-down of L*; the row attaining L*
# has b = bf16(a) >= v*, so its compared value is >= Tdn(v*) = min_{u >= v*} T(u). A row with
# l~ + B <= P[v*] (P = the BF16 value just below THR = min{u : Tup(u) >= Tdn(v*)}, Tup = running
# max) has b <= P, so its compared value <= Tup(b) < Tdn(v*): strictly below the max, it can be
# neither the max nor tied with it. Candidates = rows with l~ + B > P[v*] for any verify row; they
# are recomputed with the production kernel's per-row reduction (``_GATHER_GEMV_SOURCE``) and the
# first maximum in vocab order is taken over them. Certificate = 1 <= count <= CAP and every verify
# row's L* finite; otherwise every target is -1 and the caller takes the full pass.
_Q8_SCREEN_SOURCE = """
    // one simdgroup = TM vocab rows; lane = 8 consecutive K per 256-wide iteration (one g64 group
    // spans 8 lanes); every verify row of the cycle reads the weight once.
    constexpr int G = H / 64;
    constexpr int NIT = H / 256;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int base = (int(tg) * BM + int(sg)) * TM;
    threadgroup float tmax[BM][R];
    float acc[R][TM];
    float bnd[R][TM];
    float l1[R];
    for (int j = 0; j < R; j++) { l1[j] = 0; for (int m = 0; m < TM; m++) { acc[j][m] = 0; bnd[j][m] = 0; } }
    for (int it = 0; it < NIT; it++) {
      const int k0 = it * 256 + int(lane) * 8;
      const int g = k0 / 64;
      float xv[R][8];
      float xs[R];
      float xa[R];
      for (int j = 0; j < R; j++) {
        xs[j] = 0; xa[j] = 0;
        for (int t = 0; t < 8; t++) {
          float v = static_cast<float>(x[j * H + k0 + t]);
          xv[j][t] = v; xs[j] += v; xa[j] += metal::abs(v);
        }
        l1[j] += xa[j];
      }
      for (int m = 0; m < TM; m++) {
        const int row = min(base + m, V - 1);
        const uint2 q = *((const device uint2*)(wq + size_t(row) * (H / 4) + k0 / 4));
        const float s = static_cast<float>(sc[row * G + g]);
        const float b = static_cast<float>(bi[row * G + g]);
        const float e = static_cast<float>(err[row * G + g]);
        float qf[8];
        for (int t = 0; t < 4; t++) { qf[t] = float((q.x >> (8 * t)) & 0xffu); qf[4 + t] = float((q.y >> (8 * t)) & 0xffu); }
        for (int j = 0; j < R; j++) {
          float d = 0;
          for (int t = 0; t < 8; t++) d += qf[t] * xv[j][t];
          acc[j][m] += s * d + b * xs[j];
          bnd[j][m] += e * xa[j];
        }
      }
    }
    float lmax[R];
    for (int j = 0; j < R; j++) {
      const float tl1 = simd_sum(l1[j]);
      lmax[j] = -INFINITY;
      for (int m = 0; m < TM; m++) {
        const float a = simd_sum(acc[j][m]);
        const float B = simd_sum(bnd[j][m]) * (1.0f + 0x1p-14f) + ca[0] * tl1;
        const int row = base + m;
        const bool ok = row < VU;
        const float up = ok ? a + B : -INFINITY;
        const float lo = ok ? a - B : -INFINITY;
        if (lane == 0 && row < V) { upper[j * V + row] = up; }
        lmax[j] = metal::max(lmax[j], lo);
      }
    }
    if (lane == 0) { for (int j = 0; j < R; j++) tmax[sg][j] = lmax[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < R) {
      float mx_ = -INFINITY;
      for (int s2 = 0; s2 < BM; s2++) mx_ = metal::max(mx_, tmax[s2][lane]);
      tgmax[lane * NTG + tg] = mx_;
    }
"""

_SCREEN_LSTAR_SOURCE = """
    // one threadgroup per verify row: L* = max of the screen tiles' lower bounds; thr = P[v*]
    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    float m = -INFINITY;
    for (uint i = t; i < NTG; i += TG) m = metal::max(m, tgmax[j * NTG + i]);
    m = simd_max(m);
    if (lane == 0) sv[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      m = lane < TG / 32 ? sv[lane] : -INFINITY;
      m = simd_max(m);
      if (lane == 0) {
        float th = NAN;  // non-finite L* (non-finite x): no candidate, certificate fails
        if (metal::isfinite(m)) {
          uint u = as_type<uint>(m);
          uint hi = u >> 16;
          if ((u & 0xffffu) != 0u && (u >> 31) != 0u) hi += 1u;  // negative: round toward -inf
          th = ptab[hi & 0xffffu];
        }
        thr[j] = th;
      }
    }
"""

_SCREEN_SELECT_SOURCE = """
    // one thread per vocab row: keep it if it can beat any verify row's threshold
    const uint r = thread_position_in_grid.x;
    if (r >= V) return;
    bool keep = false;
    for (int j = 0; j < R; j++) keep = keep || (upper[j * V + r] > thr[j]);
    if (keep) {
      uint slot = atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
      if (slot < CAP) atomic_store_explicit(&cand[slot], r, memory_order_relaxed);
    }
"""

# The candidates' exact logits: ``_MULTIROW_GEMV_SOURCE`` with the output row's weight pointer read
# from the candidate list (rowp[tm] instead of matp + tm * matrix_ld); the per-(vocab row, verify
# row) arithmetic -- loads, FMA loop order, simd_shuffle_down tree -- is the original's.
_GATHER_GEMV_SOURCE = (
    _MULTIROW_GEMV_SOURCE
    .replace("""    if (out_row >= out_vec_size) return;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;
    const device T* matp = mat + size_t(out_row) * matrix_ld;
""", """    const uint n_cand = min(count[0], uint(out_vec_size));
    if (out_row >= int(n_cand)) return;
    const device T* rowp[TM];
    for (int tm = 0; tm < TM; tm++) {
      const int slot = min(out_row + tm, int(n_cand) - 1);
      rowp[tm] = mat + size_t(cand[slot]) * matrix_ld;
    }
""")
    .replace("""      int mat_offset = 0;
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = matp[mat_offset + bn + tn];
        }""", """      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = rowp[tm][bn + tn];
        }""")
    .replace("""        mat_offset += matrix_ld;
      }
      bn += blockN;""", """      }
      bn += blockN;""")
    .replace("""          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);""",
             """          inter[tn] = bn + tn < in_vec_size ? rowp[tm][bn + tn] : T(0);""")
)

assert "matp" not in _GATHER_GEMV_SOURCE and _GATHER_GEMV_SOURCE.count("rowp[tm][bn + tn]") == 2

_SCREEN_FINAL_SOURCE = """
    // one threadgroup per verify row: first maximum over the rechecked candidates
    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint n = count[0];
    bool cert = n >= 1u && n <= CAP;
    for (int jj = 0; jj < R; jj++) cert = cert && !metal::isnan(thr[jj]);  // every row's L* finite
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    if (cert) {
      for (uint s = t; s < n; s += TG) {
        const uint i = cand[s];
        const float v = ttab[as_type<ushort>(rech[j * CAP + s])] + bias[i];
        if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
      }
    }
""" + _ARGMAX_COMBINE + """
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
""" + _ARGMAX_COMBINE + """
      if (lane == 0) { out[j] = (cert && bi != 0xffffffffu) ? int(bi) : -1; }
    }
"""
# R0 tile sweep (r0/price2.json, dependent chain): TM 2 / BM 8 513 us, 4/8 523, 4/4 519, 2/16 521.
_SCREEN_TM = 2
_SCREEN_BM = 8
_SCREEN_CAP = 256
_screen_kernels: dict = {}


def _screen_kernel(which: str):
    kern = _screen_kernels.get(which)
    if kern is None:
        spec = {
            "q8": (["wq", "sc", "bi", "err", "x", "ca"], ["upper", "tgmax"], _Q8_SCREEN_SOURCE, False),
            "lstar": (["tgmax", "ptab"], ["thr"], _SCREEN_LSTAR_SOURCE, False),
            "select": (["upper", "thr"], ["count", "cand"], _SCREEN_SELECT_SOURCE, True),
            "gather": (["mat", "vec", "cand", "count"], ["out"], _GATHER_GEMV_SOURCE, False),
            "final": (["rech", "cand", "count", "ttab", "bias", "thr"], ["out"], _SCREEN_FINAL_SOURCE, False),
        }[which]
        kern = mx.fast.metal_kernel(name=f"et_inkling2_screen_{which}", input_names=spec[0],
                                    output_names=spec[1], source=spec[2], atomic_outputs=spec[3],
                                    header=_ARGMAX_BETTER if which == "final" else "")
        _screen_kernels[which] = kern
    return kern


def screen_argmax(w: mx.array, x: mx.array, screen: dict, *, tm: int | None = None,
                  bm: int | None = None, cap: int | None = None, parts: bool = False):
    """Certified first-index argmax of ``ttab[bits(x @ w.T as multirow_gemv's BF16)] + bias`` per
    row of ``x`` [R, K] (BF16), int32 [R]; -1 everywhere when the certificate fails (the caller
    then takes the full pass). ``screen`` = ``Model.prepare_verify_head``'s dict.

    VERDICT candidate (TASK native-verify-lmhead-screen-a, rung c; ``model_impl.RUNTIME_V_HEAD_SCREEN``)."""
    tm = tm or _SCREEN_TM
    bm = bm or _SCREEN_BM
    cap = cap or _SCREEN_CAP
    n_out, k = w.shape
    rows = x.shape[0]
    x = x.astype(w.dtype)
    per_tg = tm * bm
    ntg = (n_out + per_tg - 1) // per_tg
    upper, tgmax = _screen_kernel("q8")(
        inputs=[screen["wq"], screen["sc"], screen["bi"], screen["err"], x, screen["ca"]],
        template=[("R", rows), ("H", k), ("V", n_out), ("VU", screen["unpadded"]), ("TM", tm),
                  ("BM", bm), ("NTG", ntg)],
        grid=(ntg * 32 * bm, 1, 1), threadgroup=(32 * bm, 1, 1),
        output_shapes=[(rows, n_out), (rows, ntg)], output_dtypes=[mx.float32, mx.float32])
    thr = _screen_kernel("lstar")(
        inputs=[tgmax, screen["ptab"]], template=[("NTG", ntg), ("TG", 1024)],
        grid=(1024, rows, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]
    count, cand = _screen_kernel("select")(
        inputs=[upper, thr], template=[("R", rows), ("V", n_out), ("CAP", cap)],
        grid=(n_out, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1,), (cap,)], output_dtypes=[mx.uint32, mx.uint32], init_value=0)
    bm_g, bn_g, sm_g, sn_g, tm_g, tn_g = _gemv_params(n_out, k)
    rech = _screen_kernel("gather")(
        inputs=[w, x, cand, count],
        template=[("T", w.dtype), ("R", rows), ("IN", k), ("OUT", cap), ("BM", bm_g), ("BN", bn_g),
                  ("SM", sm_g), ("SN", sn_g), ("TM", tm_g), ("TN", tn_g)],
        grid=(((cap + bm_g * sm_g * tm_g - 1) // (bm_g * sm_g * tm_g)) * 32 * bn_g * bm_g, 1, 1),
        threadgroup=(32 * bn_g * bm_g, 1, 1),
        output_shapes=[(rows, cap)], output_dtypes=[w.dtype])[0]
    out = _screen_kernel("final")(
        inputs=[rech, cand, count, screen["ttab"], screen["bias"], thr],
        template=[("CAP", cap), ("TG", 256), ("R", rows)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.int32])[0]
    if parts:
        return out, {"upper": upper, "tgmax": tgmax, "thr": thr, "count": count, "cand": cand, "rech": rech}
    return out
