"""Clef GPU+ANE frontier for the Apple M1 Pro (ANE campaign `stk004-a04-int8-columns`) for all 32 layers.

C14 (the previous engine frontier, unchanged GPU kernels for the GDN mixers, the attention
projections and the GPU share of each MLP) with 5632 of each MLP's 12288 intermediate columns on the
Apple Neural Engine: gate and up as per-channel int8 1x1 convolutions, SiLU as 0.5*v*(1+tanh(v/2)),
SwiGLU factors normalised before their product, down as K-split int8 convolutions, 512-token tiles,
one Core ML program per layer (~69 MB of int8 weights each); the two shares are summed on the GPU.
The GPU share keeps contiguous Q4 slices of its 6656 columns. Shared Metal sources come from the pinned MetalInfer package. The launch geometry,
Neural Engine split and scheduling remain specific to this target.

Original campaign source before this migration (SHA-256):
a9cbb11f8dff81dea9e68273613033a0ff40835a4562e583361763618cb52213

Steel and scalar operator source: Copyright Apple Inc., MIT License (notice in the source).
The depthwise convolution follows MLX v0.32.3 depthwise_conv_1d (Copyright 2023-2024 Apple Inc.,
MIT License). The gated delta recurrence adapts MLX-VLM 0.7.4 (Copyright 2025 Prince Canuma, MIT License; the
notice is at the end of this file).
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.activations import swiglu
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta
import metalinfer


_DOWN_DECODE_SOURCE = metalinfer.read_gpu_source("q4_transpose_decode_f16.metal")


# One packed word (eight weights) per thread, [N, K] FP16 out. Same expression as MLX
# affine_dequantize with FP16 scales: scale * d + bias in half, scales widened from BF16.
_MLP_DECODE_SOURCE = metalinfer.read_gpu_source("q4_row_decode_f16.metal")


_PAD_SOURCE = metalinfer.read_gpu_source("pad_rows_f16.metal")


_GEMM_HEADER = metalinfer.read_include("simdgroup_mma.h")


# r14's NN tile with steel's unpipelined K loop and K and N as templates. Rows >= T are zero padding
# and are not stored; each FP32 accumulator is rounded once to BF16.
_GEMM_SOURCE = metalinfer.read_gpu_source("f16_gemm_bf16_steel.metal")

# S13's K loop on MLX's class-g FP16 NN tile (bm64 bn64 bk16 wm1 wn2, steel BlockMMA
# coordinates): 64 threads, each SIMD group owns rows i * 8 and columns sg * 8 + j * 16.
_WN2_BODY = metalinfer.read_gpu_source("f16_gemm_bf16_wn2.metal")

# Low half: weight stride and output width are both the half width.
_WN2_SOURCE = r"""
    constexpr int WS = N, OFF = 0;
""" + _WN2_BODY

# High half: g12's copy of the low half's output into columns [0, NW), then the tile
# over weight columns [NW, N) with weight stride NW.
_WN2_HI_SOURCE = (
    metalinfer.read_gpu_source("f16_gemm_bf16_wn2_copy_low.metal")
    + "    constexpr int WS = NW, OFF = NW;\n"
    + _WN2_BODY
)


# The high half: g12's tile over weight columns [NW, N) with weight stride NW,
# plus a copy of the low half's output into columns [0, NW).
_GEMM_HI_SOURCE = r"""
    {
        const int r = int(thread_index_in_threadgroup) / 8;
        const int c = int(threadgroup_position_in_grid.x) * 64 +
                      (int(thread_index_in_threadgroup) % 8) * 8;
        const int base = int(threadgroup_position_in_grid.y) * 64;
        for (int i = r; i < 64; i += 16) {
            const int row = base + i;
            if (row < T) {
                *reinterpret_cast<device uint4*>(out + row * N + c) =
                    *reinterpret_cast<const device uint4*>(lo + row * NW + c);
            }
        }
    }

    constexpr int BK = 16, LA = 24, LB = 72;
    const int lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int tid = thread_index_in_threadgroup;
    const int row0 = int(threadgroup_position_in_grid.y) * 64;
    const int col0 = int(threadgroup_position_in_grid.x) * 64;
    const int qid = lane / 4;
    const int lm = (qid & 4) + ((lane / 2) % 4);
    const int ln = (qid & 2) * 2 + (lane % 2) * 2;
    const int wm = (sg / 2) * 8;
    const int wn = (sg % 2) * 8;
    const int ar = tid / 2, ac = (tid % 2) * 8;
    const int br = tid / 8, bc = (tid % 8) * 8;
    threadgroup half as[64 * LA];
    threadgroup half bs[BK * LB];
    float2 c[4][4] = {};

    // Steel's K loop: copy one K tile between two barriers, then multiply.
    for (int k0 = 0; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *reinterpret_cast<threadgroup half4*>(as + ar * LA + ac) =
            *reinterpret_cast<const device half4*>(x + (row0 + ar) * K + k0 + ac);
        *reinterpret_cast<threadgroup half4*>(as + ar * LA + ac + 4) =
            *reinterpret_cast<const device half4*>(x + (row0 + ar) * K + k0 + ac + 4);
        *reinterpret_cast<threadgroup half4*>(bs + br * LB + bc) =
            *reinterpret_cast<const device half4*>(weight + (k0 + br) * NW + col0 + bc);
        *reinterpret_cast<threadgroup half4*>(bs + br * LB + bc + 4) =
            *reinterpret_cast<const device half4*>(weight + (k0 + br) * NW + col0 + bc + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < BK; kk += 8) {
            float2 a[4], b[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const int offset = (wm + lm + i * 16) * LA + kk + ln;
                a[i] = float2(as[offset], as[offset + 1]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int offset = (kk + lm) * LB + wn + ln + j * 16;
                b[j] = float2(bs[offset], bs[offset + 1]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                #pragma clang loop unroll(full)
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = (i % 2) ? 3 - jj : jj;
                    c[i][j] = g07_mma(a[i], b[j], c[i][j]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const int row = row0 + wm + lm + i * 16;
        if (row < T) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int col = col0 + wn + ln + j * 16;
                out[row * N + NW + col] = static_cast<bfloat16_t>(c[i][j].x);
                out[row * N + NW + col + 1] = static_cast<bfloat16_t>(c[i][j].y);
            }
        }
    }
"""


# r06's transposed decode with g05's BF16 affine expression. The BF16 values
# are widened to FP16, exactly within the normal FP16 range.
_PROJ_DECODE_SOURCE = metalinfer.read_gpu_source("q4_transpose_decode_bf16.metal")


_A13_STEEL_HEADER = metalinfer.read_include("steel_gate_swiglu.h")

_A13_GATE_SOURCE = metalinfer.read_gpu_source("f16_gate_swiglu.metal")


def _c14_create_mlp(mlp):
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj

    down_decode = mx.fast.metal_kernel(
        name="r06_down_decode_transpose",
        input_names=["weight", "scales", "biases"],
        output_names=["out"], source=_DOWN_DECODE_SOURCE,
    )

    pad_input = mx.fast.metal_kernel(
        name="r10_pad_input_half",
        input_names=["h"], output_names=["out"], source=_PAD_SOURCE,
    )

    word_decode = mx.fast.metal_kernel(
        name="s22_mlp_word_decode",
        input_names=["weight", "scales", "biases"],
        output_names=["out"], source=_MLP_DECODE_SOURCE,
    )

    gate_swiglu = mx.fast.metal_kernel(
        name="a13_steel_gate_swiglu",
        input_names=["x", "weight", "up", "iterations"], output_names=["out"],
        source=_A13_GATE_SOURCE, header=_A13_STEEL_HEADER,
    )
    gate_iterations = mx.array([gate.weight.shape[1] * 8 // 32], dtype=mx.int32)

    def decode(p):
        if p.group_size != 64 or p.bits != 4 or p.mode != "affine":
            raise ValueError("Clef MLP decode expects affine Q4, group 64")
        rows, words = p.weight.shape
        return word_decode(
            inputs=[p.weight, p.scales, p.biases],
            grid=(rows * words, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, words * 8)], output_dtypes=[mx.float16],
        )[0]

    def decode_down():
        rows, packed_cols = down.weight.shape
        cols = packed_cols * 8
        return down_decode(
            inputs=[down.weight, down.scales, down.biases],
            template=[("N", rows), ("K", cols), ("R0", 0)],
            grid=(cols // 64 * 256, rows // 32, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(cols, rows)], output_dtypes=[mx.float16],
        )[0]

    def run(h):
        tokens, width = h.shape[1:]
        padded = (tokens + 63) // 64 * 64
        if padded == tokens:
            x = h.astype(mx.float16)
        else:
            x = pad_input(
                inputs=[h], template=[("T", tokens), ("D", width)],
                grid=(padded * width, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, padded, width)], output_dtypes=[mx.float16],
            )[0]
        rows = up.weight.shape[0]
        u = x @ decode(up).reshape(rows // 2, -1).reshape(rows, -1).T
        n = up.weight.shape[0]
        u = u.reshape(1, padded, n // 2, 2).reshape(1, padded, n)
        # Preserve S35's input-to-activation depths while merging gate and SwiGLU.
        gate_weight = decode(gate).reshape(rows // 2, -1)
        gate_weight = gate_weight.reshape(rows // 4, -1).reshape(rows, -1)
        gate_x = x.reshape(padded, width)
        gate_x = gate_x.reshape(padded, width // 2, 2).reshape(1, padded, width)
        activation = gate_swiglu(
            inputs=[gate_x, gate_weight, u, gate_iterations],
            template=[("K", width), ("N", n)],
            grid=(n // 32 * 32, padded // 64 * 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, padded, n)], output_dtypes=[mx.float16],
        )[0]
        y = activation @ decode_down()
        return y[:, :tokens, :].astype(mx.bfloat16)

    return run


def _g20_linear(proj, wn2=False):
    gemm = mx.fast.metal_kernel(
        name="s28_gemm_wn2" if wn2 else "s13_gemm_steel_loop", input_names=["x", "weight"],
        output_names=["out"], source=_WN2_SOURCE if wn2 else _GEMM_SOURCE, header=_GEMM_HEADER,
    )

    gemm_hi = mx.fast.metal_kernel(
        name="s28_gemm_hi_wn2" if wn2 else "s13_gemm_hi_steel_loop", input_names=["weight", "lo", "x"],
        output_names=["out"], source=_WN2_HI_SOURCE if wn2 else _GEMM_HI_SOURCE, header=_GEMM_HEADER,
    )
    threads = 64 if wn2 else 128

    decode = mx.fast.metal_kernel(
        name="g18_decode_bf16_values_half_transpose_rows",
        input_names=["weight", "scales", "biases"],
        output_names=["out"], source=_PROJ_DECODE_SOURCE,
    )

    pad_input = mx.fast.metal_kernel(
        name="g07_pad_input_half",
        input_names=["h"], output_names=["out"], source=_PAD_SOURCE,
    )

    def decode_half(width, half, offset):
        return decode(
            inputs=[proj.weight, proj.scales, proj.biases],
            template=[("N", half), ("K", width), ("R0", offset)],
            grid=(width // 64 * 256, half // 32, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(width, half)], output_dtypes=[mx.float16],
        )[0]

    def run(x):
        tokens, width = x.shape[1:]
        rows = proj.weight.shape[0]
        half = rows // 2
        padded = (tokens + 63) // 64 * 64
        h = pad_input(
            inputs=[x], template=[("T", tokens), ("D", width)],
            grid=(padded * width, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, padded, width)], output_dtypes=[mx.float16],
        )[0]
        lo = gemm(
            inputs=[h, decode_half(width, half, 0)],
            template=[("T", tokens), ("K", width), ("N", half)],
            grid=(half // 64 * threads, padded // 64, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(1, tokens, half)], output_dtypes=[mx.bfloat16],
        )[0]
        # Inputs are listed weight-first so MLX's BFS tape dispatches this decode
        # after the low-half GEMM; it reads no earlier output, so no barrier.
        return gemm_hi(
            inputs=[decode_half(width, half, half), lo, h],
            template=[("T", tokens), ("K", width), ("NW", half), ("N", rows)],
            grid=(half // 64 * threads, padded // 64, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(1, tokens, rows)], output_dtypes=[mx.bfloat16],
        )[0]

    return run


def _single_linear(proj):
    """k/v: one full-width decode and one S13 GEMM writing BF16, without g18's halves."""
    gemm = mx.fast.metal_kernel(
        name="s13_gemm_steel_loop", input_names=["x", "weight"],
        output_names=["out"], source=_GEMM_SOURCE, header=_GEMM_HEADER,
    )

    decode = mx.fast.metal_kernel(
        name="g18_decode_bf16_values_half_transpose_rows",
        input_names=["weight", "scales", "biases"],
        output_names=["out"], source=_PROJ_DECODE_SOURCE,
    )

    pad_input = mx.fast.metal_kernel(
        name="g07_pad_input_half",
        input_names=["h"], output_names=["out"], source=_PAD_SOURCE,
    )

    def run(x):
        tokens, width = x.shape[1:]
        rows = proj.weight.shape[0]
        padded = (tokens + 63) // 64 * 64
        h = pad_input(
            inputs=[x], template=[("T", tokens), ("D", width)],
            grid=(padded * width, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, padded, width)], output_dtypes=[mx.float16],
        )[0]
        weight = decode(
            inputs=[proj.weight, proj.scales, proj.biases],
            template=[("N", rows), ("K", width), ("R0", 0)],
            grid=(width // 64 * 256, rows // 32, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(width, rows)], output_dtypes=[mx.float16],
        )[0]
        return gemm(
            inputs=[h, weight],
            template=[("T", tokens), ("K", width), ("N", rows)],
            grid=(rows // 64 * 128, padded // 64, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, tokens, rows)], output_dtypes=[mx.bfloat16],
        )[0]

    return run


def create_linear(proj, site):
    if site in ("attn.k_proj", "attn.v_proj"):
        return _single_linear(proj)
    return _g20_linear(proj, wn2=site in ("gdn.in_proj_qkv", "attn.q_proj", "gdn.in_proj_z", "gdn.out_proj", "attn.o_proj"))


def eight_lane_recurrence():
    """Advance eight value rows per SIMD group, each lane holding two rows of 16 keys."""
    kernel = mx.fast.metal_kernel(
        name="s12_gdn_packed_lookahead",
        input_names=["q", "k", "v", "g", "beta", "state", "length"],
        output_names=["y", "next_state"],
        source=metalinfer.read_gpu_source("gated_delta_eight_lanes.metal"),
    )

    def recurrent(q, k, v, g, beta, state):
        batch, length, heads, width = q.shape
        if not (
            batch == 1 and heads == 16 and width == 128
            and k.shape == q.shape and v.shape == (1, length, 32, 128)
            and g.shape == beta.shape == (1, length, 32)
            and state.shape == (1, 32, 128, 128)
            and q.dtype == k.dtype == v.dtype == beta.dtype == mx.bfloat16
            and g.dtype == state.dtype == mx.float32
        ):
            raise ValueError("Clef eight-lane recurrence input contract differs")
        return kernel(
            inputs=[q, k, v, g, beta, state, length],
            template=[("InT", q.dtype), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32)],
            grid=(32, 16, 32), threadgroup=(32, 4, 1),
            output_shapes=[v.shape, state.shape], output_dtypes=[q.dtype, state.dtype],
        )

    return recurrent


_CAUSAL_CONV_SOURCE = metalinfer.read_gpu_source("causal_depthwise_conv.metal")


def create_gdn_core(gdn):
    convolution = mx.fast.metal_kernel(
        name="s31_causal_depthwise_conv",
        input_names=["x", "weight", "length", "kernel_size"],
        output_names=["out"], source=_CAUSAL_CONV_SOURCE,
    )
    recurrence = eight_lane_recurrence()

    def core(mixed_qkv, z, b, a):
        batch, length, _ = mixed_qkv.shape
        z = z.reshape(batch, length, -1, gdn.head_v_dim)
        time_threads = min(32, 1 << (length.bit_length() - 1))
        conv_out = nn.silu(convolution(
            inputs=[mixed_qkv, gdn.conv1d.weight, length, gdn.conv_kernel_size],
            template=[("InT", mixed_qkv.dtype), ("C", 8192)],
            grid=(gdn.conv_dim, length, 1),
            threadgroup=(1024 // time_threads, time_threads, 1),
            output_shapes=[mixed_qkv.shape], output_dtypes=[mixed_qkv.dtype],
        )[0])
        q, k, v = [
            tensor.reshape(batch, length, heads, width)
            for tensor, heads, width in zip(
                mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
                [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
            )
        ]
        q, k = gdn._normalize_qk(q, k)
        g, beta = _compute_g_beta(gdn.A_log, a, b, gdn.dt_bias)
        state = mx.zeros((batch, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
        out, _ = recurrence(q, k, v, g, beta, state)
        return gdn.norm(out, z).reshape(batch, length, -1)

    return core


import numpy as np
from . import ane   # engine copy: the owner helper lives in this package (harness: control/ane.py)

_ANE_FRACTION = 5632 / 12288   # 69.2 MB of int8 weights per layer
_TILE = 512
_FACTOR_SCALE = 16.0
_DOWN_ABS_SUM_LIMIT = 8192.0


class _Q4View:
    def __init__(self, p, rows=None, cols=None):
        w, s, b = p.weight, p.scales, p.biases
        if rows is not None:
            w, s, b = w[rows[0]:rows[1]], s[rows[0]:rows[1]], b[rows[0]:rows[1]]
        if cols is not None:
            w, s, b = w[:, cols[0] // 8:cols[1] // 8], s[:, cols[0] // 64:cols[1] // 64], b[:, cols[0] // 64:cols[1] // 64]
        self.weight, self.scales, self.biases = mx.contiguous(w), mx.contiguous(s), mx.contiguous(b)
        self.group_size, self.bits, self.mode = 64, 4, "affine"


class _MLPView:
    def __init__(self, mlp, c):
        self.gate_proj = _Q4View(mlp.gate_proj, rows=(0, c))
        self.up_proj = _Q4View(mlp.up_proj, rows=(0, c))
        self.down_proj = _Q4View(mlp.down_proj, cols=(0, c))


def _dense(p, rows=None, cols=None):
    w = mx.dequantize(p.weight, p.scales, p.biases, group_size=64, bits=4)
    if rows is not None:
        w = w[rows[0]:rows[1]]
    if cols is not None:
        w = w[:, cols[0]:cols[1]]
    return np.asarray(w.astype(mx.float16))


def _int8_per_channel(w):
    # Symmetric per-row int8 with FP16 scales, as coremltools' linear_symmetric per_channel (lessons L4).
    w = w.astype(np.float32)
    scale = (np.abs(w).max(axis=1, keepdims=True) / 127.0).astype(np.float16)
    q = np.clip(np.rint(w / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale


def _int8_weight(q, scale):
    # Per conv output channel, the graph that L4/L5 measured on the ANE.
    return ane.mb.constexpr_blockwise_shift_scale(
        data=q.reshape(*q.shape, 1, 1), scale=scale.reshape(-1, 1, 1, 1))


def _ane_mlp_program(mlp, c):
    qg, sg = _int8_per_channel(_dense(mlp.gate_proj, rows=(c, 12288)))
    qu, su = _int8_per_channel(_dense(mlp.up_proj, rows=(c, 12288)))
    wd = _dense(mlp.down_proj, cols=(c, 12288))
    n = qg.shape[0]
    parts = -(-n // 4096)
    sizes = [n // parts] * parts
    starts = [i * sizes[0] for i in range(parts)]
    down = [_int8_per_channel(wd[:, start:start + width]) for start, width in zip(starts, sizes)]
    # Bound the dot products of the int8 weights the ANE actually uses.
    row_sums = sum(sd[:, 0].astype(np.float64) * np.abs(qd.astype(np.float64)).sum(axis=1) for qd, sd in down)
    max_row_sum = max(1.0, float(row_sums.max()))
    factor_cap = 2.0 ** np.floor(np.log2(min(_FACTOR_SCALE, np.sqrt(_DOWN_ABS_SUM_LIMIT / max_row_sum))))
    if factor_cap < 1.0:
        raise ValueError("ANE down weights require factor scales outside the FP16 range")

    def build(x):
        g = ane.mb.conv(x=x, weight=_int8_weight(qg, sg))
        u = ane.mb.conv(x=x, weight=_int8_weight(qu, su))
        half = ane.mb.mul(x=g, y=np.float16(0.5))
        s = ane.mb.mul(x=half, y=ane.mb.add(x=ane.mb.tanh(x=half), y=np.float16(1.0)))
        s_max = ane.mb.reduce_max(x=ane.mb.abs(x=s), axes=[1], keep_dims=True)
        u_max = ane.mb.reduce_max(x=ane.mb.abs(x=u), axes=[1], keep_dims=True)
        s_scale = ane.mb.maximum(
            x=ane.mb.mul(x=s_max, y=np.float16(1.0 / factor_cap)),
            y=np.float16(1.0 / _FACTOR_SCALE), name="gate_scale")
        u_scale = ane.mb.maximum(
            x=ane.mb.mul(x=u_max, y=np.float16(1.0 / factor_cap)),
            y=np.float16(1.0 / _FACTOR_SCALE), name="up_scale")
        # Normalize before multiplication so a large SwiGLU product cannot overflow first.
        a = ane.mb.mul(x=ane.mb.real_div(x=s, y=s_scale), y=ane.mb.real_div(x=u, y=u_scale))
        xs = ane.mb.split(x=a, split_sizes=sizes, axis=1) if parts > 1 else [a]
        ys = [ane.mb.conv(x=xs[i], weight=_int8_weight(qd, sd)) for i, (qd, sd) in enumerate(down)]
        y = ys[0]
        for z in ys[1:]:
            y = ane.mb.add(x=y, y=z)
        return ane.mb.identity(x=y, name="y"), s_scale, u_scale
    key = "mlp-int8pc-factor-norm8192-v1-" + ane.weights_key(qg, sg, qu, su, *(a for qs in down for a in qs)) + f"-c{c}-T{_TILE}"
    return ane.compile_program(build, [("x", (1, 4096, 1, _TILE))], key)


def _to_channels_first_tiles(x):
    # Every tile's input in one evaluation, so no predict thread exists before the GPU share is queued.
    tokens, channels = x.shape[1:]
    tiles = -(-tokens // _TILE)
    if tiles * _TILE > tokens:
        x = mx.pad(x, [(0, 0), (0, tiles * _TILE - tokens), (0, 0)])
    packed = mx.contiguous(mx.transpose(x[0].reshape(tiles, _TILE, channels), (0, 2, 1)).astype(mx.float16))
    return [tile.reshape(1, channels, 1, _TILE) for tile in np.asarray(packed)]


def _from_channels_first_gpu(result, tokens):
    channels = result["y"].shape[1]
    packed = mx.array(result["y"]).reshape(channels, -1)
    rows = mx.transpose(packed)[:tokens].astype(mx.float32)
    s_scale = mx.array(result["gate_scale"]).reshape(-1, 1)[:tokens].astype(mx.float32)
    u_scale = mx.array(result["up_scale"]).reshape(-1, 1)[:tokens].astype(mx.float32)
    # Restore on the GPU in FP32; the product of the scales can exceed FP16.
    rows = (rows * s_scale) * u_scale
    return mx.contiguous(rows[None].astype(mx.bfloat16))


def create_mlp(mlp):
    c = 12288 - int(round(12288 * _ANE_FRACTION / 256)) * 256
    gpu = _c14_create_mlp(_MLPView(mlp, c))
    model = _ane_mlp_program(mlp, c)

    def run(h):
        tokens = h.shape[1]
        y = gpu(h)
        feeds = _to_channels_first_tiles(h)
        mx.async_eval(y)
        jobs = [ane.Async(model, {"x": feed}) for feed in feeds]
        parts = [_from_channels_first_gpu(job.result(), min(_TILE, tokens - i * _TILE)) for i, job in enumerate(jobs)]
        return y + mx.concatenate(parts, axis=1)

    return run


# ---- fixed by TASK.md: do not edit below this line ----
class _Slot(nn.Module):
    def __init__(self, run):
        super().__init__()
        self._run = run

    def __call__(self, *args):
        return self._run(*args)


class _GDN(nn.Module):
    def __init__(self, gdn):
        super().__init__()
        self.in_proj_qkv = _Slot(create_linear(gdn.in_proj_qkv, "gdn.in_proj_qkv"))
        self.in_proj_z = _Slot(create_linear(gdn.in_proj_z, "gdn.in_proj_z"))
        self.in_proj_b, self.in_proj_a = gdn.in_proj_b, gdn.in_proj_a
        self.out_proj = _Slot(create_linear(gdn.out_proj, "gdn.out_proj"))
        self._core = create_gdn_core(gdn)

    def __call__(self, x, mask=None, cache=None):
        if mask is not None or cache is not None:
            raise ValueError("prefill without mask or cache only")
        y = self._core(self.in_proj_qkv(x), self.in_proj_z(x), self.in_proj_b(x), self.in_proj_a(x))
        return self.out_proj(y)


def create(stack):
    for layer in stack.layers:
        layer.mlp = _Slot(create_mlp(layer.mlp))
        if layer.is_linear:
            layer.linear_attn = _GDN(layer.linear_attn)
        else:
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(attn, name, _Slot(create_linear(getattr(attn, name), "attn." + name)))
    return stack.run

# The gated delta recurrence adapts MLX-VLM 0.7.4 language.py,
# revision 00093678a1f6bd513212d94778ffc381d6d731bf. MIT License:
# Copyright © 2025 Prince Canuma
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
