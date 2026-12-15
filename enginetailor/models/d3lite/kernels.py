"""Metal kernels of the d3-lite execution options, as `mx.fast.metal_kernel` callables.

Sources in `native/`, read at first use; Git identifies them, so they carry no digest:

  gated_delta_four_values.metal, gated_delta_eight_lanes.metal, causal_depthwise_conv.metal, rope_half_split.metal
      ApxInf (Apache-2.0) `crates/apxinf-mlx/native` at f140b1179821dcd5b6b84eff84e1fe50313c0e46. Names, inputs,
      outputs, templates, grids and threadgroups are its Rust wrappers' (`gated_delta.rs`, `causal_conv.rs`,
      `half_split_rope.rs`), so these callables run the same primitive as ApxInf's engine.
  gdn_fused_prep.metal
      Graft (2026-10-23): the GDN operand chain (causal conv, SiLU, q/k/v split, q/k l2norm) over one read of the
      raw in_proj_qkv row; its convolution is ApxInf's tap order. The source carries its op-by-op account.

Importing this module does not import MLX.
"""
import math
import struct
from pathlib import Path

NATIVE = Path(__file__).with_name('native')
APXINF_PIN = 'f140b1179821dcd5b6b84eff84e1fe50313c0e46'
KERNELS = {
    'gated_delta_four_values': {'source': 'gated_delta_four_values.metal', 'name': 'apxinf_gated_delta_four_values',
                                'inputs': ['q', 'k', 'v', 'g', 'beta', 'state', 'length'], 'outputs': ['y', 'next_state']},
    'gated_delta_eight_lanes': {'source': 'gated_delta_eight_lanes.metal', 'name': 'apxinf_gated_delta_eight_lanes',
                                'inputs': ['q', 'k', 'v', 'g', 'beta', 'state', 'length'], 'outputs': ['y', 'next_state']},
    'causal_depthwise_conv': {'source': 'causal_depthwise_conv.metal', 'name': 'apxinf_causal_depthwise_conv',
                              'inputs': ['x', 'weight', 'length', 'kernel_size'], 'outputs': ['out']},
    'rope_half_split': {'source': 'rope_half_split.metal', 'name': 'apxinf_rope_half_split',
                        'inputs': ['x', 'position_ids', 'inv_freq'], 'outputs': ['x_out']},
    'gdn_fused_prep': {'source': 'gdn_fused_prep.metal', 'name': 'graft_gdn_fused_prep',
                       'inputs': ['x', 'weight', 'length'], 'outputs': ['q', 'k', 'v']},
}
LAYOUTS = ('four_values', 'eight_lanes')
I32_MAX = 2 ** 31 - 1
U32_MAX = 2 ** 32 - 1
EPSILON = 1e-6
PREP_TIME = 8                            # prompt rows one fused_prep threadgroup covers along y
_CACHE = {}


def read_source(name):
    """One `.metal` source from `native/`."""
    return (NATIVE / KERNELS[name]['source']).read_bytes().decode()


def f32_literal(value):
    """`value` as the f32 literal ApxInf's Rust wrappers substitute: `format!("{v:.12e}f")` of the f32 value."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError('the literal must be finite and positive')
    f32 = struct.unpack('<f', struct.pack('<f', value))[0]
    mantissa, exponent = f'{f32:.12e}'.split('e')
    return f'{mantissa}e{int(exponent)}f'


def _kernel(name, templates, substitute=None):
    """The `mx.fast.metal_kernel` for one source, substitution and template set, built once and cached."""
    import mlx.core as mx

    slot = (name, tuple(sorted((substitute or {}).items())), tuple((k, str(v)) for k, v in templates))
    kernel = _CACHE.get(slot)
    if kernel is None:
        spec = KERNELS[name]
        source = read_source(name)
        for key, value in (substitute or {}).items():
            source = source.replace(key, value)
        kernel = mx.fast.metal_kernel(name=spec['name'], input_names=spec['inputs'], output_names=spec['outputs'],
                                      source=source, header='', ensure_row_contiguous=True, atomic_outputs=False)
        _CACHE[slot] = kernel
    return kernel


def gated_delta(q, k, v, g, beta, state, layout='four_values'):
    """BF16/FP32 gated delta recurrence over a whole prompt, one launch (Rust `GatedDeltaRecurrence`).

    For each value head and time step `t`, with `S` the `[Dv, Dk]` state: `S = g_t S`,
    `S += k_t (beta_t (v_t - S k_t))^T`, `y_t = S q_t`. Inputs: BF16 `q`, `k` `[1, L, Hk, Dk]`, `v` `[1, L, Hv, Dv]`,
    `beta` `[1, L, Hv]`; FP32 `g` `[1, L, Hv]` and `state` `[1, Hv, Dv, Dk]`. Returns BF16 `y` `[1, L, Hv, Dv]` and the
    FP32 final state. `layout` is `four_values` (Dv a multiple of 16) or `eight_lanes` (Dv a multiple of 32).
    """
    import mlx.core as mx

    if layout not in LAYOUTS:
        raise ValueError(f'gated delta layout must be one of {LAYOUTS}, not {layout!r}')
    rows = 4 if layout == 'four_values' else 8
    shape = tuple(q.shape)
    if len(shape) != 4 or shape[0] != 1:
        raise ValueError('gated delta q must be [1, L, Hk, Dk]')
    _, length, hk, dk = shape
    vshape = tuple(v.shape)
    if len(vshape) != 4 or vshape[0] != 1:
        raise ValueError('gated delta v must be [1, L, Hv, Dv]')
    _, value_length, hv, dv = vshape
    if (length == 0
            or tuple(k.shape) != shape
            or value_length != length
            or tuple(g.shape) != (1, length, hv)
            or tuple(beta.shape) != tuple(g.shape)
            or tuple(state.shape) != (1, hv, dv, dk)
            or any(a.dtype != mx.bfloat16 for a in (q, k, v, beta))
            or any(a.dtype != mx.float32 for a in (g, state))
            or dk == 0
            or dk % 32 != 0
            or dv == 0
            or dv % (4 * rows) != 0
            or hk == 0
            or hv % hk != 0
            or any(n > I32_MAX for n in (length, dk, dv, hk, hv))):
        raise ValueError('gated delta requires BF16 q/k/v/beta, FP32 g/state, one batch, '
                         'Dk a multiple of 32, Dv a multiple of 16 (32 for eight lanes) '
                         'and Hv a multiple of Hk')
    for extent, message in (
        (length * hk * dk - 1, 'gated delta q/k index exceeds u32'),
        (length * hv - 1, 'gated delta g/beta index exceeds u32'),
        (length * hv * dv - 1, 'gated delta v/y index exceeds u32'),
        (hv * dv * dk - 1, 'gated delta state index exceeds u32'),
    ):
        if extent > U32_MAX:
            raise ValueError(message)
    templates = [('InT', mx.bfloat16), ('Dk', dk), ('Dv', dv), ('Hk', hk), ('Hv', hv)]
    y, next_state = _kernel(f'gated_delta_{layout}', templates)(
        inputs=[q, k, v, g, beta, state, mx.array(length, dtype=mx.int32)],
        template=templates,
        grid=(32, dv // rows, hv),
        threadgroup=(32, 4, 1),
        output_shapes=[vshape, tuple(state.shape)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return y, next_state


def causal_conv(x, weight):
    """BF16 causal depthwise convolution with zero history, one launch (Rust `CausalDepthwiseConv`).

    `out[t, c] = sum_i x[t + i - (S - 1), c] * w[c, i]` for `x [1, L, C]` and weight `[C, S, 1]`, accumulated in FP32
    in tap order and rounded once to BF16. Equals a depthwise convolution over `S - 1` zero rows followed by `x`.
    """
    import mlx.core as mx

    shape = tuple(x.shape)
    if len(shape) != 3 or shape[0] != 1:
        raise ValueError('causal convolution input must be [1, L, C]')
    _, length, channels = shape
    wshape = tuple(weight.shape)
    if len(wshape) != 3 or wshape[2] != 1:
        raise ValueError('causal convolution weight must be [C, S, 1]')
    weight_channels, taps = wshape[0], wshape[1]
    if (weight_channels != channels
            or x.dtype != mx.bfloat16
            or weight.dtype != mx.bfloat16
            or length == 0
            or channels == 0
            or taps == 0
            or length * channels > I32_MAX
            or channels * taps > I32_MAX):
        raise ValueError('causal convolution requires BF16 [1, L, C] and [C, S, 1] with extents within i32')
    # The largest power of two not above L, capped at 32, rows of time per threadgroup of 1024 threads.
    time = 1 << min(length.bit_length() - 1, 5)
    templates = [('InT', mx.bfloat16), ('C', channels)]
    out = _kernel('causal_depthwise_conv', templates)(
        inputs=[x, weight, mx.array(length, dtype=mx.int32), mx.array(taps, dtype=mx.int32)],
        template=templates,
        grid=(channels, length, 1),
        threadgroup=(1024 // time, time, 1),
        output_shapes=[shape],
        output_dtypes=[mx.bfloat16],
    )
    return out[0]


def half_split_rope(x, positions, inv_freq, rotary_dim):
    """Partial rotary embedding over `x [B, H, T, D]`, one launch (Rust `HalfSplitRope`).

    The first `rotary_dim` features rotate in half-split pairs `(i, i + rotary_dim / 2)` and the rest are copied.
    Each angle is `position[b, t] * inv_freq[i]` in FP32 and each output is rounded once to the input dtype.
    Arguments follow the Rust `call`: `x`, I32 `[B, T]` `positions`, F32 `[rotary_dim / 2]` `inv_freq`; `rotary_dim`
    is the Rust constructor's (`HalfSplitRope::new`), positive and even. d3's attention passes 64 of 256 features.
    """
    import mlx.core as mx

    if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > I32_MAX:
        raise ValueError('rotary dimension must be positive and even')
    shape = tuple(x.shape)
    if len(shape) != 4:
        raise ValueError('rotary input must be [B, H, T, D]')
    batch, heads, length, width = shape
    if width < rotary_dim // 2:
        raise ValueError('rotary dimension exceeds the feature width')
    slots = width - rotary_dim // 2
    work = batch * heads * length * slots
    if work <= 0 or work > I32_MAX:
        raise ValueError('rotary work size is empty or exceeds i32')
    if (rotary_dim > width
            or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
            or tuple(positions.shape) != (batch, length)
            or positions.dtype != mx.int32
            or tuple(inv_freq.shape) != (rotary_dim // 2,)
            or inv_freq.dtype != mx.float32
            or x.size > I32_MAX):
        raise ValueError('rotary embedding requires float [B, H, T, D], I32 [B, T] positions '
                         'and F32 [rotary_dim / 2] inverse frequencies')
    templates = [('T', x.dtype), ('ROTARY_DIM', rotary_dim)]
    out = _kernel('rope_half_split', templates)(
        inputs=[x, positions, inv_freq],
        template=templates,
        grid=(work, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[x.dtype],
    )
    return out[0]


def fused_prep(qkv, weight, key_heads, key_dim, value_heads, value_dim):
    """BF16 `[1, T, C]` raw qkv and `[C, S, 1]` weight -> BF16 q, k `[1, T, Hk, Dk]` and v `[1, T, Hv, Dv]`.

    `C` is `2 * Hk * Dk + Hv * Dv`: q, k and v are contiguous, in that order, as `in_proj_qkv` writes them. The
    convolution is ApxInf's tap order (tap `i` reads row `t + i - (S - 1)`, zero before row 0) and kernel size 4. q
    carries the l2norm's `Dk ** -0.5` scale and k the unit scale, as the executor's rms_norm chain does.
    """
    import mlx.core as mx

    shape = tuple(qkv.shape)
    if len(shape) != 3 or shape[0] != 1:
        raise ValueError('gdn_fused_prep input must be [1, T, C]')
    _, length, channels = shape
    wshape = tuple(weight.shape)
    if len(wshape) != 3 or wshape[2] != 1:
        raise ValueError('gdn_fused_prep weight must be [C, S, 1]')
    taps = wshape[1]
    key_dim, value_dim = int(key_dim), int(value_dim)
    key_heads, value_heads = int(key_heads), int(value_heads)
    if (wshape[0] != channels
            or taps != 4
            or qkv.dtype != mx.bfloat16
            or weight.dtype != mx.bfloat16
            or length == 0
            or key_heads == 0
            or value_heads == 0
            or value_heads % key_heads != 0
            or key_dim % 32 != 0
            or value_dim % 32 != 0
            or key_dim == 0
            or value_dim == 0
            or channels != 2 * key_heads * key_dim + value_heads * value_dim
            or length * channels > I32_MAX
            or channels * taps > I32_MAX):
        raise ValueError('gdn_fused_prep requires BF16 [1, T, C] qkv and [C, 4, 1] weight, C = 2 Hk Dk + Hv Dv, '
                         'Dk and Dv multiples of 32, Hv a multiple of Hk, extents within i32')
    templates = [('InT', mx.bfloat16), ('C', channels), ('Dk', key_dim), ('Dv', value_dim),
                 ('Hk', key_heads), ('Hv', value_heads), ('S', taps)]
    time = min(PREP_TIME, length)
    substitute = {'EPSILON': f32_literal(EPSILON), 'QSCALE': f32_literal(key_dim ** -0.5), 'KSCALE': '1.0f'}
    q, k, v = _kernel('gdn_fused_prep', templates, substitute)(
        inputs=[qkv, weight, mx.array(length, dtype=mx.int32)],
        template=templates,
        grid=(32, length, value_heads),
        threadgroup=(32, time, 1),
        output_shapes=[(1, length, key_heads, key_dim), (1, length, key_heads, key_dim),
                       (1, length, value_heads, value_dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return q, k, v
