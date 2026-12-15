"""Clef M4 GPU+ANE frontier (M4 ANE campaign `stk011-m4a012-fp16-1248`) for all 32 layers.

The M1 Pro lane's frontier design rebuilt for the M4 (Apple M4, 10-core GPU, 16-core Neural Engine):
- MLP neurons are split by the error their int8 Neural Engine encoding would add (A14): the 5632 lowest
  run on the ANE as per-channel int8, the next 1248 on the ANE as FP16, the other 5408 on the GPU with
  C14's kernels; one fused kernel writes the GPU share's input and the channels-first ANE tiles, one
  fused kernel restores the ANE share and adds it to the GPU share.
- One Core ML program per layer (~100 MB of weights each, 3.2 GB over 32 layers; the M4 showed no
  resident limit up to 4 GB), 128-token tiles, every tile of a layer in one Core ML batch prediction.
- Attention and Gated DeltaNet projections run as Metal 4 MPP matmul2d GEMMs (m4a005); the GDN mixers
  keep C14's kernels.
Shared Metal sources come from the pinned MetalInfer package. The launch geometry,
Neural Engine split and scheduling remain specific to this target.

Original campaign source before this migration (SHA-256):
a96b3afddc59ba3326288b843258378c3fdc60d60174a8cadc4225580acb7533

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

    # Decode down once, in create, and keep this share's neurons; every call reuses the FP16 matrix.
    cached_down = mx.take(decode_down(), mlp.neurons, axis=0)
    mx.eval(cached_down)
    cached_up = decode(up)
    mx.eval(cached_up)

    # x: the layer input as FP16 rows padded to 64, written by create_mlp's handoff kernel.
    def run(x, tokens):
        padded, width = x.shape[1:]
        rows = cached_up.shape[0]
        u = x @ cached_up.reshape(rows // 2, -1).reshape(rows, -1).T
        n = cached_up.shape[0]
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
        y = activation @ cached_down
        return y[:, :tokens, :]

    return run


_MPP_HEADER = metalinfer.read_include("metal_tensor_mpp.h")


_MPP_BODY = metalinfer.read_gpu_source("mpp_f16_gemm_bf16.metal")


_MPP_SOURCE = r"""
    constexpr int WS = N, OFF = 0;
""" + _MPP_BODY


_MPP_HI_SOURCE = (
    metalinfer.read_gpu_source("mpp_f16_gemm_bf16_copy_low.metal")
    + "    constexpr int WS = NW, OFF = NW;\n"
    + _MPP_BODY
)


def _g20_linear(proj):
    gemm = mx.fast.metal_kernel(
        name="m4_mpp_projection_lo", input_names=["x", "weight"],
        output_names=["out"], source=_MPP_SOURCE, header=_MPP_HEADER,
    )

    gemm_hi = mx.fast.metal_kernel(
        name="m4_mpp_projection_hi", input_names=["weight", "lo", "x"],
        output_names=["out"], source=_MPP_HI_SOURCE, header=_MPP_HEADER,
    )
    threads = 128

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
    """k/v: one full-width decode and one MPP GEMM writing BF16."""
    gemm = mx.fast.metal_kernel(
        name="m4_mpp_projection_single", input_names=["x", "weight"],
        output_names=["out"], source=_MPP_SOURCE, header=_MPP_HEADER,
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
    return _g20_linear(proj)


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


import os

import numpy as np
from . import ane   # engine copy: the owner helper lives in this package (harness: control/ane.py)


def _env_neuron_count(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer neuron count, got {raw!r}")
    if not 0 <= value <= 12288:
        raise ValueError(f"{name} must be within 0..12288, got {value}")
    return value


# The default split keeps 5632 int8 + 1248 FP16 = 6880 of the 12288 intermediate neurons on
# the Neural Engine (69.2 + 30.7 = 99.92 MB of ANE weights per layer) and the remaining 5408
# on the GPU. #599 measured the larger 7168/1248 share (8416 total, 68.5%) on one registered
# case (inventory-064-zh, T=1873, 1024-2047): median +9.72%, 5/5 ABBA blocks, A/A floor 3.61%.
# It remains opt-in, not the default: the registered gate (qualify / gate.faithful / controls /
# bench.paired) is NOT RUN (the m4 DATA_ROOT is absent), the magnitude lower bound reaches only
# the floor, and the 542-request semantic review is unrun. #601's owner review therefore kept
# the default unchanged.
#   CLEF_ANE_INT8=7168            the 68.5% opt-in share (#599)
#   CLEF_ANE_INT8=8352            the 78.125% extension (still opt-in)
#   CLEF_ANE=off                  the GPU-only rollback: no ANE share at all
_ANE_INT8 = _env_neuron_count("CLEF_ANE_INT8", 5632)
_ANE_FP16 = _env_neuron_count("CLEF_ANE_FP16", 1248)
if os.environ.get("CLEF_ANE", "").strip().lower() in ("off", "0", "gpu-only", "gpu_only"):
    if os.environ.get("CLEF_ANE_INT8") or os.environ.get("CLEF_ANE_FP16"):
        raise ValueError("CLEF_ANE=off conflicts with an explicit CLEF_ANE_INT8/CLEF_ANE_FP16")
    _ANE_INT8 = _ANE_FP16 = 0
if (_ANE_INT8 == 0) != (_ANE_FP16 == 0):
    raise ValueError("the ANE share is all-or-nothing: int8 and FP16 counts must both be zero "
                     "(GPU-only) or both nonzero")
if _ANE_INT8 + _ANE_FP16 > 12288:
    raise ValueError(f"the ANE share exceeds the 12288 intermediate neurons: "
                     f"{_ANE_INT8} + {_ANE_FP16}")
_TILE = 128
_FACTOR_SCALE = 16.0
_DOWN_ABS_SUM_LIMIT = 8192.0


class _Q4Rows:
    def __init__(self, p, neurons):
        self.weight, self.scales, self.biases = (mx.take(a, neurons, axis=0) for a in (p.weight, p.scales, p.biases))
        self.group_size, self.bits, self.mode = 64, 4, "affine"


class _MLPView:
    # Gate/up rows of the GPU share's neurons; down stays whole and is gathered after its decode.
    def __init__(self, mlp, neurons):
        self.gate_proj = _Q4Rows(mlp.gate_proj, neurons)
        self.up_proj = _Q4Rows(mlp.up_proj, neurons)
        self.down_proj, self.neurons = mlp.down_proj, neurons


def _dense(p):
    w = mx.dequantize(p.weight, p.scales, p.biases, group_size=64, bits=4)
    return np.asarray(w.astype(mx.float16))


def _int8_per_channel(w):
    # Symmetric per-row int8 with FP16 scales, as coremltools' linear_symmetric per_channel (lessons L4).
    w = w.astype(np.float32)
    scale = (np.abs(w).max(axis=1, keepdims=True) / 127.0).astype(np.float16)
    q = np.clip(np.rint(w / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale


def _row_stats(w):
    # Per row: squared norm and squared error of its int8 per-channel encoding, in row blocks.
    norm, err = [], []
    for block in np.array_split(w, 16):
        block = block.astype(np.float32)
        q, scale = _int8_per_channel(block)
        e = block - q * scale.astype(np.float32)
        norm.append(np.einsum("ij,ij->i", block, block, dtype=np.float64))
        err.append(np.einsum("ij,ij->i", e, e, dtype=np.float64))
    return np.concatenate(norm), np.concatenate(err)


def _column_stats(w):
    # Per down column: squared norm; and the squared rounding error per-row int8 steps add to any column.
    norm, steps = np.zeros(w.shape[1]), []
    for block in np.array_split(w, 16):
        block = block.astype(np.float32)
        norm += np.einsum("ij,ij->j", block, block, dtype=np.float64)
        steps.append(np.abs(block).max(axis=1).astype(np.float64) / 127.0)
    return norm, float((np.concatenate(steps) ** 2).sum() / 12.0)


def _split_neurons(mlp, int8_count, fp16_count):
    """(GPU, ANE int8, ANE FP16) neuron indices, ranked by the error their int8 ANE encoding would add:
    the int8_count lowest go to the ANE as int8, the next fp16_count to the ANE as FP16, the rest to the GPU.

    For isotropic inputs and small SwiGLU activations (a = g u / 2), neuron j's expected squared output
    error on the ANE is proportional to |d_j|^2 (|u_j|^2 e(g_j) + |g_j|^2 e(u_j)) + |g_j|^2 |u_j|^2 e(d):
    squared norms of its gate/up rows and down column, e the squared int8 rounding error.
    """
    ng, eg = _row_stats(_dense(mlp.gate_proj))
    nu, eu = _row_stats(_dense(mlp.up_proj))
    nd, ed = _column_stats(_dense(mlp.down_proj))
    order = np.argsort(nd * (nu * eg + ng * eu) + ng * nu * ed, kind="stable")
    ane = int8_count + fp16_count
    return np.sort(order[ane:]), np.sort(order[:int8_count]), np.sort(order[int8_count:ane])


def _int8_weight(q, scale):
    # Per conv output channel, the graph that L4/L5 measured on the ANE.
    return ane.mb.constexpr_blockwise_shift_scale(
        data=q.reshape(*q.shape, 1, 1), scale=scale.reshape(-1, 1, 1, 1))


# The down projection's equal-width conv chunking is load-bearing for speed, not for
# correctness: a chunk exactly 4096 wide runs 2.1-2.4x slower on the Neural Engine at every
# layer and sequence length (#299, remapping what #298 read as a package-size cliff), while
# computing the right answer, so no census or byte guard can catch it. Refuse that width here
# so the next change of `_ANE_INT8` fails loudly instead of shipping the trap.
_DOWN_CHUNK_COLLAPSE_WIDTH = 4096


def _down_chunks(n):
    """(start, width) of each equal-width down-projection conv chunk for `n` int8 neurons.

    The chunk count keeps every conv input under the collapse width; equal widths mean `n`
    alone decides whether the split is safe: 5632 -> 2 x 2816, 7168 -> 2 x 3584 and
    8352 -> 3 x 2784 are fine, 8192 -> 2 x 4096 collapses.
    """
    if n <= 0:
        raise ValueError("the GPU-only split builds no ANE down projection")
    parts = -(-n // _DOWN_CHUNK_COLLAPSE_WIDTH)
    width = n // parts
    if width == _DOWN_CHUNK_COLLAPSE_WIDTH:
        raise ValueError(
            f"ANE int8 share {n} splits the down projection into {parts} chunks of "
            f"{width}, the width that runs 2.1-2.4x slow on the Neural Engine (#299); "
            "pick a count whose equal split avoids it, as 8352 -> 3 x 2784 does")
    if width * parts != n:
        raise ValueError(f"ANE int8 share {n} does not split evenly into {parts} chunks")
    return [(i * width, width) for i in range(parts)]


def _ane_mlp_program(mlp, neurons, fp16_neurons):
    qg, sg = _int8_per_channel(_dense(mlp.gate_proj)[neurons])
    qu, su = _int8_per_channel(_dense(mlp.up_proj)[neurons])
    fg = _dense(mlp.gate_proj)[fp16_neurons]
    fu = _dense(mlp.up_proj)[fp16_neurons]
    fd = _dense(mlp.down_proj)[:, fp16_neurons]
    wd = _dense(mlp.down_proj)[:, neurons]
    n, nf = qg.shape[0], fg.shape[0]
    chunks = _down_chunks(n)
    parts = len(chunks)
    sizes = [width for _, width in chunks]
    down = [_int8_per_channel(wd[:, start:start + width]) for start, width in chunks]
    # Bound the dot products of the int8 and FP16 weights the ANE actually uses.
    row_sums = sum(sd[:, 0].astype(np.float64) * np.abs(qd.astype(np.float64)).sum(axis=1) for qd, sd in down)
    row_sums = row_sums + np.abs(fd.astype(np.float64)).sum(axis=1)
    max_row_sum = max(1.0, float(row_sums.max()))
    factor_cap = 2.0 ** np.floor(np.log2(min(_FACTOR_SCALE, np.sqrt(_DOWN_ABS_SUM_LIMIT / max_row_sum))))
    if factor_cap < 1.0:
        raise ValueError("ANE down weights require factor scales outside the FP16 range")

    def swish(v):
        half = ane.mb.mul(x=v, y=np.float16(0.5))
        return ane.mb.mul(x=half, y=ane.mb.add(x=ane.mb.tanh(x=half), y=np.float16(1.0)))

    def peak(v, w):
        return ane.mb.maximum(
            x=ane.mb.reduce_max(x=ane.mb.abs(x=v), axes=[1], keep_dims=True),
            y=ane.mb.reduce_max(x=ane.mb.abs(x=w), axes=[1], keep_dims=True))

    def build(x):
        g = ane.mb.conv(x=x, weight=_int8_weight(qg, sg))
        u = ane.mb.conv(x=x, weight=_int8_weight(qu, su))
        gf = ane.mb.conv(x=x, weight=fg.reshape(nf, 4096, 1, 1))
        uf = ane.mb.conv(x=x, weight=fu.reshape(nf, 4096, 1, 1))
        s, sf = swish(g), swish(gf)
        # One per-token scale pair over both tiers, so the merge restores them together.
        s_max, u_max = peak(s, sf), peak(u, uf)
        s_scale = ane.mb.maximum(
            x=ane.mb.mul(x=s_max, y=np.float16(1.0 / factor_cap)),
            y=np.float16(1.0 / _FACTOR_SCALE), name="gate_scale")
        u_scale = ane.mb.maximum(
            x=ane.mb.mul(x=u_max, y=np.float16(1.0 / factor_cap)),
            y=np.float16(1.0 / _FACTOR_SCALE), name="up_scale")
        # Normalize before multiplication so a large SwiGLU product cannot overflow first.
        a = ane.mb.mul(x=ane.mb.real_div(x=s, y=s_scale), y=ane.mb.real_div(x=u, y=u_scale))
        af = ane.mb.mul(x=ane.mb.real_div(x=sf, y=s_scale), y=ane.mb.real_div(x=uf, y=u_scale))
        xs = ane.mb.split(x=a, split_sizes=sizes, axis=1) if parts > 1 else [a]
        ys = [ane.mb.conv(x=xs[i], weight=_int8_weight(qd, sd)) for i, (qd, sd) in enumerate(down)]
        ys.append(ane.mb.conv(x=af, weight=fd.reshape(4096, nf, 1, 1)))
        y = ys[0]
        for z in ys[1:]:
            y = ane.mb.add(x=y, y=z)
        return ane.mb.identity(x=y, name="y"), s_scale, u_scale
    key = ("mlp-int8pc-fp16tier-errsplit-norm8192-v1-"
           + ane.weights_key(qg, sg, qu, su, *(a for qs in down for a in qs), fg, fu, fd) + f"-n{n}-f{nf}-T{_TILE}")
    return ane.compile_program(build, [("x", (1, 4096, 1, _TILE))], key)


# One pass over the layer input writes both shares' inputs: the GPU share's FP16 rows padded to
# ROWS (C14's pad expression) and every ANE tile channels first, zero past the N real tokens.
_HANDOFF_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = thread_position_in_threadgroup.y;
    const uint channel_base = threadgroup_position_in_grid.x * 32;
    const uint token_base = threadgroup_position_in_grid.y * 32;
    threadgroup half block[32][33];
    for (uint i = 0; i < 8; ++i) {
        const uint token = token_base + row + 4 * i;
        const uint channel = channel_base + lane;
        const half value = token < N ? half(float(h[token * C + channel])) : half(0);
        block[row + 4 * i][lane] = value;
        if (token < ROWS) {
            x[token * C + channel] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) {
        const uint channel = channel_base + row + 4 * i;
        const uint token = token_base + lane;
        packed[((token / TILE) * C + channel) * TILE + token % TILE] = block[lane][row + 4 * i];
    }
"""


_MERGE_OUTPUT_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = thread_position_in_threadgroup.y;
    const uint channel_base = threadgroup_position_in_grid.x * 32;
    const uint token_base = threadgroup_position_in_grid.y * 32;
    // TILE is a multiple of 32, so these 32 tokens come from one ANE tile.
    const uint tile_base = (token_base / TILE) * C * TILE + token_base % TILE;
    threadgroup float transposed[32][33];
    for (uint i = 0; i < 8; ++i) {
        const uint channel = channel_base + row + 4 * i;
        const uint token = token_base + lane;
        transposed[row + 4 * i][lane] = token < N
            ? static_cast<float>(ane_y[tile_base + channel * TILE + lane]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) {
        const uint token = token_base + row + 4 * i;
        const uint channel = channel_base + lane;
        if (token < N) {
            const float restored = (transposed[lane][row + 4 * i]
                * static_cast<float>(gate_scale[token]))
                * static_cast<float>(up_scale[token]);
            out[token * C + channel] = static_cast<OT>(
                static_cast<float>(gpu_y[token * C + channel]) + restored);
        }
    }
"""


def create_mlp(mlp):
    if _ANE_INT8 + _ANE_FP16 == 0:
        # GPU-only rollback (CLEF_ANE=off): the whole 12288-neuron MLP stays on the GPU, no
        # ANE program is built, and the handoff/merge pair disappears with it. The input cast
        # and zero padding are exactly what the handoff kernel did for the GPU share.
        gpu_only = _c14_create_mlp(_MLPView(mlp, mx.arange(12288, dtype=mx.int32)))

        def run_gpu_only(h):
            tokens = h.shape[1]
            padded = (tokens + 63) // 64 * 64
            x = h.astype(mx.float16)
            if padded != tokens:
                x = mx.pad(x, [(0, 0), (0, padded - tokens), (0, 0)])
            return gpu_only(x, tokens)

        return run_gpu_only
    gpu_neurons, int8_neurons, fp16_neurons = _split_neurons(mlp, _ANE_INT8, _ANE_FP16)
    gpu = _c14_create_mlp(_MLPView(mlp, mx.array(gpu_neurons.astype(np.int32))))
    model = _ane_mlp_program(mlp, int8_neurons, fp16_neurons)
    handoff = mx.fast.metal_kernel(
        name="a14_mlp_handoff", input_names=["h"], output_names=["x", "packed"],
        source=_HANDOFF_SOURCE,
    )
    merge = mx.fast.metal_kernel(
        name="a14_merge_mlp_tiles", input_names=["gpu_y", "ane_y", "gate_scale", "up_scale"],
        output_names=["out"], source=_MERGE_OUTPUT_SOURCE,
    )

    def run(h):
        tokens = h.shape[1]
        padded = (tokens + 63) // 64 * 64
        tiles = -(-tokens // _TILE)
        x, packed = handoff(
            inputs=[h], template=[("N", tokens), ("ROWS", padded), ("C", 4096), ("TILE", _TILE)],
            grid=(4096, tiles * _TILE // 32 * 4, 1), threadgroup=(32, 4, 1),
            output_shapes=[(1, padded, 4096), (tiles, 4096, _TILE)],
            output_dtypes=[mx.float16, mx.float16],
        )
        y = gpu(x, tokens)
        # Two submissions: the GPU share is queued behind the handoff before the CPU waits for it.
        mx.async_eval(packed)
        mx.async_eval(y)
        # One Core ML batch prediction (predictionsFromBatch) over every tile, on one worker thread.
        feeds = [{"x": tile.reshape(1, 4096, 1, _TILE)} for tile in np.asarray(packed)]
        results = ane.Async(model, feeds).result()
        # One merge writes the request-owned output for every tile, so no concatenation follows.
        return merge(
            inputs=[y] + [mx.array(np.stack([r[k] for r in results])) for k in ("y", "gate_scale", "up_scale")],
            template=[("C", 4096), ("TILE", _TILE), ("N", tokens), ("OT", mx.bfloat16)],
            grid=(4096, -(-tokens // 32) * 4, 1), threadgroup=(32, 4, 1),
            output_shapes=[(1, tokens, 4096)], output_dtypes=[mx.bfloat16],
        )[0]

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
