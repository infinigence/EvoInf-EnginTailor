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
Below the line is the frontier source byte for byte (harness clef-stack-ane-m4-20261017,
candidates/stk011-m4a012-fp16-1248.py, SHA-256
a96b3afddc59ba3326288b843258378c3fdc60d60174a8cadc4225580acb7533) with one change: `import ane`
reads this package's `ane` module.

Owner evidence (M4 mini 16 GB, 2026-10-18): the 164-request at-risk decision watch passed with one
accepted confident flip (agent_trace_observability_000036 / needs_review), judged against the M1 Pro
stock record; same-session ABCCBA retime of 32-layer complete requests: 2225.9 ms weighted vs
m4a005 2398.7 ms (0.928x) and m4a011 2226.5 ms; stock 3689 ms and the M1 Pro frontier 2614 ms in the same day's
version test. The larger 7168/1248 share remains an opt-in candidate (`CLEF_ANE_INT8=7168`), not
the default: #599 measured it +9.72% on `inventory-064-zh` (T=1873, 1024-2047), but the registered
gate is unrun, its magnitude lower bound reaches only the A/A floor, and the 542-request semantic
review is unrun (#601's owner review kept the default unchanged).

Embedded Steel and scalar operator source: Copyright Apple Inc., MIT License (notice in the source).
The depthwise convolution follows MLX v0.32.3 depthwise_conv_1d (Copyright 2023-2024 Apple Inc.,
MIT License). The gated delta recurrence adapts MLX-VLM 0.7.4 (Copyright 2025 Prince Canuma, MIT License; the
notice is at the end of this file).
"""
# ---- frontier source below, unchanged except the `ane` import ----
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.activations import swiglu
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta


_DOWN_DECODE_SOURCE = r"""
    threadgroup half tile[32][65];
    const uint tid = thread_position_in_threadgroup.x;
    const uint k0 = threadgroup_position_in_grid.x * 64;
    const uint n0 = threadgroup_position_in_grid.y * 32;
    const uint row = tid / 8;
    const uint word = tid % 8;
    const uint packed = weight[(n0 + row) * (K / 8) + k0 / 8 + word];
    const uint group = (n0 + row) * (K / 64) + k0 / 64;
    const half scale = half(float(scales[group]));
    const half bias = half(float(biases[group]));
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        const uint8_t nibble = (packed >> (4 * i)) & 0x0f;
        tile[row][word * 8 + i] = scale * nibble + bias;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_row = (tid % 8) * 4;
    const uint out_col = tid / 8;
    device half4* vectors = reinterpret_cast<device half4*>(out);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        const uint col = out_col + j * 32;
        const half4 value = half4(tile[out_row][col], tile[out_row + 1][col],
                                 tile[out_row + 2][col], tile[out_row + 3][col]);
        vectors[((k0 + col) * N + n0 + out_row) / 4] = value;
    }
"""


# One packed word (eight weights) per thread, [N, K] FP16 out. Same expression as MLX
# affine_dequantize with FP16 scales: scale * d + bias in half, scales widened from BF16.
_MLP_DECODE_SOURCE = r"""
    const uint i = thread_position_in_grid.x;
    const uint packed = weight[i];
    const uint group = i / 8;
    const half scale = half(float(scales[group]));
    const half bias = half(float(biases[group]));
    half4 lo, hi;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        lo[j] = scale * half((packed >> (4 * j)) & 0x0f) + bias;
        hi[j] = scale * half((packed >> (4 * j + 16)) & 0x0f) + bias;
    }
    device half4* vectors = reinterpret_cast<device half4*>(out);
    vectors[2 * i] = lo;
    vectors[2 * i + 1] = hi;
"""


_PAD_SOURCE = r"""
    const uint i = thread_position_in_grid.x;
    out[i] = i < T * D ? half(float(h[i])) : half(0);
"""


_GEMM_HEADER = r"""
#include <metal_simdgroup_matrix>

// Fragment coordinates and FP32 arithmetic follow MLX 0.32.3 Steel mma.h.
// Copyright 2024 Apple Inc. Used under the MLX MIT license.
inline float2 g07_mma(float2 a, float2 b, float2 c) {
    metal::simdgroup_float8x8 am, bm, cm, dm;
    am.thread_elements()[0] = a.x;
    am.thread_elements()[1] = a.y;
    bm.thread_elements()[0] = b.x;
    bm.thread_elements()[1] = b.y;
    cm.thread_elements()[0] = c.x;
    cm.thread_elements()[1] = c.y;
    metal::simdgroup_multiply_accumulate(dm, am, bm, cm);
    return float2(dm.thread_elements()[0], dm.thread_elements()[1]);
}
"""


# r14's NN tile with steel's unpipelined K loop and K and N as templates. Rows >= T are zero padding
# and are not stored; each FP32 accumulator is rounded once to BF16.
_GEMM_SOURCE = r"""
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
            *reinterpret_cast<const device half4*>(weight + (k0 + br) * N + col0 + bc);
        *reinterpret_cast<threadgroup half4*>(bs + br * LB + bc + 4) =
            *reinterpret_cast<const device half4*>(weight + (k0 + br) * N + col0 + bc + 4);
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
                out[row * N + col] = static_cast<bfloat16_t>(c[i][j].x);
                out[row * N + col + 1] = static_cast<bfloat16_t>(c[i][j].y);
            }
        }
    }
"""

# S13's K loop on MLX's class-g FP16 NN tile (bm64 bn64 bk16 wm1 wn2, steel BlockMMA
# coordinates): 64 threads, each SIMD group owns rows i * 8 and columns sg * 8 + j * 16.
_WN2_BODY = r"""
    constexpr int BK = 16, LA = 24, LB = 72;
    const int lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int tid = thread_index_in_threadgroup;
    const int row0 = int(threadgroup_position_in_grid.y) * 64;
    const int col0 = int(threadgroup_position_in_grid.x) * 64;
    const int qid = lane / 4;
    const int lm = (qid & 4) + ((lane / 2) % 4);
    const int ln = (qid & 2) * 2 + (lane % 2) * 2;
    const int wn = sg * 8;
    const int ar = tid;
    const int br = tid / 4, bc = (tid % 4) * 16;
    threadgroup half as[64 * LA];
    threadgroup half bs[BK * LB];
    float2 c[8][4] = {};

    // Steel's K loop: copy one K tile between two barriers, then multiply.
    for (int k0 = 0; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int v = 0; v < 16; v += 4) {
            *reinterpret_cast<threadgroup half4*>(as + ar * LA + v) =
                *reinterpret_cast<const device half4*>(x + (row0 + ar) * K + k0 + v);
            *reinterpret_cast<threadgroup half4*>(bs + br * LB + bc + v) =
                *reinterpret_cast<const device half4*>(weight + (k0 + br) * WS + col0 + bc + v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < BK; kk += 8) {
            float2 a[8], b[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                const int offset = (lm + i * 8) * LA + kk + ln;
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
            for (int i = 0; i < 8; ++i) {
                #pragma clang loop unroll(full)
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = (i % 2) ? 3 - jj : jj;
                    c[i][j] = g07_mma(a[i], b[j], c[i][j]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        const int row = row0 + lm + i * 8;
        if (row < T) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int col = col0 + wn + ln + j * 16;
                out[row * N + OFF + col] = static_cast<bfloat16_t>(c[i][j].x);
                out[row * N + OFF + col + 1] = static_cast<bfloat16_t>(c[i][j].y);
            }
        }
    }
"""

# Low half: weight stride and output width are both the half width.
_WN2_SOURCE = r"""
    constexpr int WS = N, OFF = 0;
""" + _WN2_BODY

# High half: g12's copy of the low half's output into columns [0, NW), then the tile
# over weight columns [NW, N) with weight stride NW.
_WN2_HI_SOURCE = r"""
    {
        const int r = int(thread_index_in_threadgroup) / 8;
        const int c = int(threadgroup_position_in_grid.x) * 64 +
                      (int(thread_index_in_threadgroup) % 8) * 8;
        const int base = int(threadgroup_position_in_grid.y) * 64;
        for (int i = r; i < 64; i += 8) {
            const int row = base + i;
            if (row < T) {
                *reinterpret_cast<device uint4*>(out + row * N + c) =
                    *reinterpret_cast<const device uint4*>(lo + row * NW + c);
            }
        }
    }
    constexpr int WS = NW, OFF = NW;
""" + _WN2_BODY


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
_PROJ_DECODE_SOURCE = r"""
    threadgroup half tile[32][65];
    const uint tid = thread_position_in_threadgroup.x;
    const uint k0 = threadgroup_position_in_grid.x * 64;
    const uint n0 = threadgroup_position_in_grid.y * 32;
    const uint row = tid / 8;
    const uint word = tid % 8;
    const uint packed = weight[(R0 + n0 + row) * (K / 8) + k0 / 8 + word];
    const uint group = (R0 + n0 + row) * (K / 64) + k0 / 64;
    const bfloat16_t scale = scales[group];
    const bfloat16_t bias = biases[group];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        const uint8_t d = (packed >> (4 * i)) & 0x0f;
        const bfloat16_t w = scale * d + bias;
        tile[row][word * 8 + i] = half(float(w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_row = (tid % 8) * 4;
    const uint out_col = tid / 8;
    device half4* vectors = reinterpret_cast<device half4*>(out);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        const uint col = out_col + j * 32;
        const half4 value = half4(tile[out_row][col], tile[out_row + 1][col],
                                 tile[out_row + 2][col], tile[out_row + 3][col]);
        vectors[((k0 + col) * N + n0 + out_row) / 4] = value;
    }
"""


_A13_STEEL_HEADER = r"""/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/

// Begin installed mlx/backend/metal/kernels/steel/gemm/loader.h
// Copyright © 2024 Apple Inc.



// Begin installed mlx/backend/metal/kernels/steel/defines.h
// Copyright © 2024 Apple Inc.


#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")

// End mlx/backend/metal/kernels/steel/defines.h

///////////////////////////////////////////////////////////////////////////////
// Loading helper
///////////////////////////////////////////////////////////////////////////////

namespace mlx {
namespace steel {

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short alignment = 1,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct BlockLoader {
  STEEL_CONST short n_rows = (BROWS + TROWS - 1) / TROWS;
  STEEL_CONST short vec_size = n_reads;

  // Leading dimension for src
  const int src_ld;
  const int tile_stride;

  // Thread location indices
  const short thread_idx;
  const short bi;
  const short bj;

  // threadgroup and device memory
  threadgroup T* dst;
  const device T* src;

  struct alignas(alignment * sizeof(T)) ReadVector {
    uint8_t v[sizeof(T) * vec_size];
  };

  /* Constructor */
  METAL_FUNC BlockLoader(
      const device T* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? BCOLS : BROWS* src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size*(thread_idx % TCOLS)),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * src_ld + bj) {}

  /* Apply operation to threadgroup without bound checking */
  template <typename UnaryOp>
  METAL_FUNC void apply_inplace_op(thread const UnaryOp& op) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = op.apply(dst[i * dst_ld + j]);
      }
    }
  }

  /* Load from device memory into threadgroup memory - without bound checking */
  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      *((threadgroup ReadVector*)(&dst[i * dst_ld])) =
          *((const device ReadVector*)(&src[i * src_ld]));
    }
  }

  /* Load from device memory into threadgroup memory - with bound checking */
  METAL_FUNC void load_safe(short2 src_tile_dim) const thread {
    src_tile_dim = src_tile_dim - short2(bj, bi);

    // Skip loading if thread has no valid reads
    if (src_tile_dim.x <= 0 || src_tile_dim.y <= 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BROWS; i += TROWS) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
          dst[i * dst_ld + j] = T(0);
        }
      }
      return;
    }

    // Use fast thread memory for bound checks
    bool tmp_idx[vec_size];
    T tmp_val[vec_size];

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      // Make sure tmp_idx only contains valid indices
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_idx[j] = (i < src_tile_dim.y) && (j < src_tile_dim.x);
      }

      // Read valid indices into tmp_val
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = src[(tmp_idx[j] ? i * src_ld + j : 0)];
      }

      // Zero out unneeded values
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = tmp_idx[j] ? tmp_val[j] : T(0);
      }

      // Copy values to threadgroup memory
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = tmp_val[j];
      }
    }
  }

  /* Iteration helper */
  METAL_FUNC void next() thread {
    src += tile_stride;
  }
};

} // namespace steel
} // namespace mlx

// End mlx/backend/metal/kernels/steel/gemm/loader.h

// Begin installed mlx/backend/metal/kernels/steel/gemm/mma.h
// Copyright © 2024 Apple Inc.


#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>


// Begin installed mlx/backend/metal/kernels/steel/gemm/transforms.h
// Copyright © 2024 Apple Inc.



// Begin installed mlx/backend/metal/kernels/steel/utils.h
// Copyright © 2024 Apple Inc.


#include <metal_stdlib>

METAL_FUNC ulong2 elem_to_loc_broadcast(
    uint elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    int ndim) {
  ulong loc_a{0};
  ulong loc_b{0};
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    int pos_in_dim = (elem % shape[i]);
    elem /= shape[i];
    loc_a += pos_in_dim * a_strides[i];
    loc_b += pos_in_dim * b_strides[i];
  }
  return ulong2(loc_a, loc_b);
}

METAL_FUNC ulong3 elem_to_loc_broadcast(
    uint elem,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    constant const int64_t* c_strides,
    int ndim) {
  ulong loc_a{0};
  ulong loc_b{0};
  ulong loc_c{0};
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    int pos_in_dim = (elem % shape[i]);
    elem /= shape[i];
    loc_a += pos_in_dim * a_strides[i];
    loc_b += pos_in_dim * b_strides[i];
    loc_c += pos_in_dim * c_strides[i];
  }
  return ulong3(loc_a, loc_b, loc_c);
}

// End mlx/backend/metal/kernels/steel/utils.h

///////////////////////////////////////////////////////////////////////////////
// Transforms and Epilogues
///////////////////////////////////////////////////////////////////////////////

namespace mlx {
namespace steel {

template <typename OutT, typename InT>
struct TransformNone {
  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }

  static METAL_FUNC OutT apply(InT x, OutT) {
    return static_cast<OutT>(x);
  }
};

template <typename OutT, typename InT>
struct TransformAdd {
  TransformAdd(const float, const float) thread {}

  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }

  static METAL_FUNC OutT apply(InT x, OutT c) {
    return static_cast<OutT>(x) + c;
  }
};

template <typename OutT, typename InT>
struct TransformAxpby {
  const float alpha;
  const float beta;

  TransformAxpby(const float alpha_, const float beta_) thread : alpha(alpha_),
                                                                 beta(beta_) {}

  static METAL_FUNC OutT apply(InT x) {
    return static_cast<OutT>(x);
  }

  METAL_FUNC OutT apply(InT x, OutT c) const thread {
    return static_cast<OutT>(
        x * static_cast<InT>(alpha) + (static_cast<OutT>(beta) * c));
  }
};

template <typename T>
struct AccumHelper {
  typedef float accum_type;
};

struct BlockSwizzle {
  static METAL_FUNC int2
  swizzle(uint3 tid [[threadgroup_position_in_grid]], const int swizzle_log) {
    const int tid_x = (tid.x) >> swizzle_log;
    const int tid_y =
        ((tid.y) << swizzle_log) + ((tid.x) & ((1 << swizzle_log) - 1));
    return int2(tid_x, tid_y);
  }
};

} // namespace steel
} // namespace mlx
// End mlx/backend/metal/kernels/steel/gemm/transforms.h

// Begin installed mlx/backend/metal/kernels/steel/utils/integral_constant.h
// Copyright © 2024 Apple Inc.


#include <metal_stdlib>

// Begin installed mlx/backend/metal/kernels/steel/utils/type_traits.h
// Copyright © 2024 Apple Inc.


#include <metal_stdlib>

#pragma METAL internals : enable

namespace metal {

template <typename T>
struct is_empty : metal::bool_constant<__is_empty(T)> {};

#ifdef __cpp_variable_templates
template <typename T>
constexpr constant bool is_empty_v = is_empty<T>::value;
#endif

template <typename... Ts>
struct make_void {
  typedef void type;
};

template <typename... Ts>
using void_t = typename make_void<Ts...>::type;

template <class T>
struct is_static : metal::bool_constant<is_empty<remove_cv_t<T>>::value> {};

template <typename T>
struct pointer_element {};

template <typename T>
struct pointer_element<thread T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<device T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<constant T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<threadgroup T*> {
  using type = remove_cv_t<T>;
};

template <typename T>
using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;

} // namespace metal

#pragma METAL internals : disable
// End mlx/backend/metal/kernels/steel/utils/type_traits.h

#pragma METAL internals : enable

namespace mlx {
namespace steel {

///////////////////////////////////////////////////////////////////////////////
// Integral constant with casting
///////////////////////////////////////////////////////////////////////////////

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;

  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};

template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;

template <class T>
struct is_integral : bool_constant<metal::is_integral<T>::value> {};

template <class T, T v>
struct is_integral<integral_constant<T, v>>
    : bool_constant<metal::is_integral<T>::value> {};

template <typename T>
constexpr constant bool is_integral_v = is_integral<T>::value;

template <int val>
using Int = integral_constant<int, val>;

///////////////////////////////////////////////////////////////////////////////
// Binary Operators on Integral constants
///////////////////////////////////////////////////////////////////////////////

#define integral_const_binop(__op__, __operator__)          \
  template <typename T, T tv, typename U, U uv>             \
  METAL_FUNC constexpr auto __operator__(                   \
      integral_constant<T, tv>, integral_constant<U, uv>) { \
    constexpr auto res = tv __op__ uv;                      \
    using res_t = metal::remove_addrspace_t<decltype(res)>; \
    return integral_constant<res_t, res>{};                 \
  }

integral_const_binop(+, operator+);
integral_const_binop(-, operator-);
integral_const_binop(*, operator*);
integral_const_binop(/, operator/);

integral_const_binop(==, operator==);
integral_const_binop(!=, operator!=);
integral_const_binop(<, operator<);
integral_const_binop(>, operator>);
integral_const_binop(<=, operator<=);
integral_const_binop(>=, operator>=);

integral_const_binop(&&, operator&&);
integral_const_binop(||, operator||);

template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(true_type, T) {
  return true_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(T, true_type) {
  return true_type{};
}

template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(false_type, T) {
  return false_type{};
}

template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(T, false_type) {
  return false_type{};
}

// Dispatch utilities
template <typename F>
void dispatch_bool(bool v, F f) {
  if (v) {
    f(true_type{});
  } else {
    f(false_type{});
  }
}

template <int start, int stop, int step, typename F>
constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}

#undef integral_const_binop

///////////////////////////////////////////////////////////////////////////////
// Reduction operators
///////////////////////////////////////////////////////////////////////////////

template <typename T>
METAL_FUNC constexpr T sum(T x) {
  return x;
}

template <typename T, typename... Us>
METAL_FUNC constexpr auto sum(T x, Us... us) {
  return x + sum(us...);
}

} // namespace steel
} // namespace mlx

#pragma METAL internals : disable

// End mlx/backend/metal/kernels/steel/utils/integral_constant.h

using namespace metal;

///////////////////////////////////////////////////////////////////////////////
// MMA helper
///////////////////////////////////////////////////////////////////////////////

namespace mlx {
namespace steel {

template <typename T, int kFragRows_, int kFragCols_>
struct BaseMMAFrag {
  static_assert(
      kFragRows_ == 8,
      "Only 8 x 8 fragment matrices are currently supported");
  static_assert(
      kFragCols_ == 8,
      "Only 8 x 8 fragment matrices are currently supported");
};

template <typename T>
struct BaseMMAFrag<T, 8, 8> {
  STEEL_CONST int kFragRows = 8;
  STEEL_CONST int kFragCols = 8;

  STEEL_CONST int kElemsPerFrag = (kFragRows * kFragCols) / 32;

  STEEL_CONST int kElemRows = 1;
  STEEL_CONST int kElemCols = 2;

  static_assert(
      kElemRows * kElemCols == kElemsPerFrag,
      "MMAFrag shape is not consistent with MMAFrag size");

  typedef metal::simdgroup_matrix<T, kFragRows, kFragCols> mat_type;
  typedef metal::vec<T, kElemsPerFrag> frag_type;

  METAL_FUNC static constexpr short2 get_coord(
      ushort simd_lane_id [[thread_index_in_simdgroup]]) {
    const short qid = simd_lane_id / 4;
    const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
    const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
    return short2{fn, fm};
  }

  template <typename SrcPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  load(thread frag_type& dst, SrcPtrType src, StrX str_x, StrY str_y) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * kElemCols + j] = static_cast<T>(src[i * str_x + j * str_y]);
      }
    }
  }

  template <
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void load_safe(
      thread frag_type& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[(off_x + i) * str_x + (off_y + j) * str_y]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <typename DstPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  store(const thread frag_type& src, DstPtrType dst, StrX str_x, StrY str_y) {
    using U = pointer_element_t<DstPtrType>;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * str_x + j * str_y] = static_cast<U>(src[i * kElemCols + j]);
      }
    }
  }

  template <
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void store_safe(
      const thread frag_type& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    using U = pointer_element_t<DstPtrType>;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[(off_x + i) * str_x + (off_y + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename StartX,
      typename StopX,
      typename StartY,
      typename StopY,
      typename OffX,
      typename OffY>
  METAL_FUNC static constexpr void store_slice(
      const thread frag_type& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      StartX start_x,
      StopX stop_x,
      StartY start_y,
      StopY stop_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    using U = pointer_element_t<DstPtrType>;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < stop_x && (off_x + i) >= start_x &&
            (off_y + j) < stop_y && (off_y + j) >= start_y) {
          dst[(off_x + i) * str_x + (off_y + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  METAL_FUNC static constexpr void mma(
      thread frag_type& D,
      thread frag_type& A,
      thread frag_type& B,
      thread frag_type& C) {
    mat_type D_mat;
    mat_type A_mat;
    mat_type B_mat;
    mat_type C_mat;

    reinterpret_cast<thread frag_type&>(A_mat.thread_elements()) = A;
    reinterpret_cast<thread frag_type&>(B_mat.thread_elements()) = B;
    reinterpret_cast<thread frag_type&>(C_mat.thread_elements()) = C;

    mma(D_mat, A_mat, B_mat, C_mat);

    D = reinterpret_cast<thread frag_type&>(D_mat.thread_elements());
  }

  METAL_FUNC static constexpr void mma(
      thread mat_type& D,
      thread mat_type& A,
      thread mat_type& B,
      thread mat_type& C) {
    simdgroup_multiply_accumulate(D, A, B, C);
  }
};

template <
    typename T,
    int kTileRows_,
    int kTileCols_,
    class MMAFrag_ = BaseMMAFrag<T, 8, 8>>
struct MMATile {
  using MMAFrag_t = MMAFrag_;
  using elem_type = T;
  STEEL_CONST int kFragRows = MMAFrag_t::kFragRows;
  STEEL_CONST int kFragCols = MMAFrag_t::kFragCols;
  STEEL_CONST int kElemsPerFrag = MMAFrag_t::kElemsPerFrag;

  STEEL_CONST int kTileRows = kTileRows_;
  STEEL_CONST int kTileCols = kTileCols_;

  STEEL_CONST int kRows = kTileRows * kFragRows;
  STEEL_CONST int kCols = kTileCols * kFragCols;

  STEEL_CONST int kNumFrags = kTileRows * kTileCols;
  STEEL_CONST int kElemsPerTile = kNumFrags * kElemsPerFrag;

  typedef typename MMAFrag_t::mat_type mat_type;
  typedef typename MMAFrag_t::frag_type frag_type;

  frag_type val_frags[kNumFrags] = {frag_type(0)};

  METAL_FUNC MMATile() thread {}

  METAL_FUNC constexpr void clear() thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
      thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC mat_type mat_at(const short i, const short j) thread {
    mat_type val_mat;
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < kElemsPerFrag; ++ii) {
      val_mat.thread_elements()[ii] = frag_at(i, j)[ii];
    }
    return val_mat;
  }

  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }

  METAL_FUNC const thread elem_type* elems() const thread {
    return reinterpret_cast<const thread elem_type*>(val_frags);
  }

  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(
                src[(i * kFragRows) * w_x * str_x +
                    (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }

  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void store(threadgroup U* dst) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(
                dst[(i * kFragRows) * w_x * str_x +
                    (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }

  template <typename U, int w_x, int w_y>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(src[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }

  template <typename U, int w_x, int w_y>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(dst[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }

  template <typename U, int w_x, int w_y>
  METAL_FUNC void load_safe(
      const device U* src,
      const int ld,
      const short2 src_tile_dims) thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load_safe(
            frag_at(i, j),
            src,
            ld,
            Int<1>{},
            src_tile_dims.y,
            src_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }

  template <typename U, int w_x, int w_y>
  METAL_FUNC void store_safe(
      device U* dst,
      const int ld,
      const short2 dst_tile_dims) const thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store_safe(
            frag_at(i, j),
            dst,
            ld,
            Int<1>{},
            dst_tile_dims.y,
            dst_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }

  template <typename U, int w_x, int w_y>
  METAL_FUNC void store_slice(
      device U* dst,
      const int ld,
      const short2 start,
      const short2 stop) const thread {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store_slice(
            frag_at(i, j),
            dst,
            ld,
            Int<1>{},
            start.y,
            stop.y,
            start.x,
            stop.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
};

template <typename T, typename U, int M, int N, int K>
METAL_FUNC void tile_matmad(
    thread MMATile<T, M, N>& D,
    thread MMATile<U, M, K>& A,
    thread MMATile<U, K, N>& B,
    thread MMATile<T, M, N>& C) {
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < M; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < N; ++n) {
      short n_serp = (m % 2) ? (N - 1 - n) : n;
      STEEL_PRAGMA_UNROLL
      for (short k = 0; k < K; ++k) {
        MMATile<T, M, N>::MMAFrag_t::mma(
            D.frag_at(m, n_serp),
            A.frag_at(m, k),
            B.frag_at(k, n_serp),
            C.frag_at(m, n_serp));
      }
    }
  }
}

template <typename InT>
struct TransformNone<complex64_t, InT> {
  static METAL_FUNC complex64_t apply(complex64_t x) {
    return x;
  }
  static METAL_FUNC complex64_t apply(complex64_t x, complex64_t) {
    return x;
  }
};

template <
    typename T,
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    short lda_tgp,
    short ldb_tgp,
    typename AccumType = float,
    typename Epilogue = TransformNone<U, AccumType>>
struct BlockMMA {
  // MMAFrag size
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;

  // Warp tile simdgroup matrix strides along M
  STEEL_CONST short TM_stride = kFragSize * WM;
  // Warp tile simdgroup matrix strides along M
  STEEL_CONST short TN_stride = kFragSize * WN;

  // Warp tile size along M
  STEEL_CONST short TM = BM / (kFragSize * WM);
  // Warp tile size along N
  STEEL_CONST short TN = BN / (kFragSize * WN);

  // Threadgroup A strides
  STEEL_CONST short A_str_m = transpose_a ? 1 : lda_tgp; // M
  STEEL_CONST short A_str_k = transpose_a ? lda_tgp : 1; // K

  // Threadgroup B strides
  STEEL_CONST short B_str_k = transpose_b ? 1 : ldb_tgp; // K
  STEEL_CONST short B_str_n = transpose_b ? ldb_tgp : 1; // N

  // Threadgroup strides along K
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;

  // Simdgroup matrices
  MMATile<AccumType, TM, 1, MMAFrag_acc_t> Atile;
  MMATile<AccumType, 1, TN, MMAFrag_acc_t> Btile;
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile;

  // Offsets within threadgroup
  short sm;
  short sn;

  short As_offset;
  short Bs_offset;

  /* Constructor */
  METAL_FUNC BlockMMA(
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread {
    // Determine thread position in simdgroup matrix
    short tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);

    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;

    // Determine thread and simdgroup offset
    As_offset = (tm + sm) * A_str_m + (sn)*A_str_k; // M, K
    Bs_offset = (sm)*B_str_k + (tn + sn) * B_str_n; // K, N

    sm += tm;
    sn += tn;
  }

  /* (BM, BK) X (BK, BN) multiply accumulate function */
  METAL_FUNC void mma(const threadgroup T* As, const threadgroup T* Bs) thread {
    // Adjust for simdgroup and thread location
    As += As_offset;
    Bs += Bs_offset;

    // Iterate over BK in blocks of kFragSize
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);

      Atile.template load<T, WM, 1, A_str_m, A_str_k>(As);

      simdgroup_barrier(mem_flags::mem_none);

      Btile.template load<T, 1, WN, B_str_k, B_str_n>(Bs);

      simdgroup_barrier(mem_flags::mem_none);

      tile_matmad(Ctile, Atile, Btile, Ctile);

      // Progress to next simdgroup tile
      As += tile_stride_a;
      Bs += tile_stride_b;
    }
  }

  /* Store results from simdgroup_matrix results into device memory */
  METAL_FUNC void store_result(device U* D, const int ldd) thread {
    // Apply epilogue
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }

    // Adjust for simdgroup and thread location
    D += sm * ldd + sn;

    Ctile.template store<U, WM, WN>(D, ldd);
  }

  METAL_FUNC void store_result_slice(
      device U* D,
      const int ldd,
      short2 start,
      short2 stop) thread {
    // Apply epilogue
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }

    D += sm * ldd + sn;
    start -= short2(sn, sm);
    stop -= short2(sn, sm);

    // TODO: Check the start as well
    if (stop.y <= 0 || stop.x <= 0) {
      return;
    }

    Ctile.template store_slice<U, WM, WN>(D, ldd, start, stop);
  }

  METAL_FUNC void
  store_result_safe(device U* D, const int ldd, short2 dst_tile_dims) thread {
    // Apply epilogue
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = Epilogue::apply(Ctile.elems()[i]);
    }

    // Adjust for simdgroup and thread location
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    Ctile.template store_safe<U, WM, WN>(D, ldd, dst_tile_dims);
  }

  /* Apply epilogue */
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = epilogue_op.apply(Ctile.elems()[i]);
    }
  }

  /* Apply epilogue */
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue(
      const device U* C,
      const int ldc,
      const int fdc,
      thread const BinaryEpilogue& epilogue_op) thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;

    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        // Get accumulated result and associated offset in C
        thread auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;

        // Apply epilogue
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile)::kElemsPerFrag; k++) {
          accum[k] = epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
        }
      }
    }
  }

  /* Apply epilogue */
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue_safe(
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const BinaryEpilogue& epilogue_op) thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        // Get accumulated result and associated offset in C
        thread auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;

        constexpr short kelems = decltype(Ctile)::kElemsPerFrag;

        // Read C
        U c_elems[kelems] = {0};

        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          if ((j * TN_stride + k) < dst_tile_dims.x) {
            c_elems[k] = C[offset_c + k * fdc];
          }
        }

        // Apply epilogue
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          accum[k] = epilogue_op.apply(accum[k], c_elems[k]);
        }
      }
    }
  }

  /* Store results from simdgroup_matrix results into device memory */
  METAL_FUNC void store_result(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      thread const Epilogue& epilogue_op) const thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;

    constexpr short kelems = decltype(Ctile)::kElemsPerFrag;

    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        // Get accumulated result and associated offset in C
        thread const auto& accum = Ctile.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        int offset_d = (i * TM_stride) * ldd + (j * TN_stride);

        // Apply epilogue
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          D[offset_d + k] = epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
        }
      }
    }
  }

  METAL_FUNC void store_result_safe(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const Epilogue& epilogue_op) const thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    constexpr short kelems = decltype(Ctile)::kElemsPerFrag;

    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < TN; j++) {
          // Get accumulated result and associated offset in C
          thread const auto& accum = Ctile.frag_at(i, j);
          int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
          int offset_d = (i * TM_stride) * ldd + (j * TN_stride);

          // Apply epilogue
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < kelems; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[offset_d + k] =
                  epilogue_op.apply(accum[k], C[offset_c + k * fdc]);
            }
          }
        }
      }
    }
  }
};

template <
    typename U,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    short lda_tgp,
    short ldb_tgp,
    typename AccumType,
    typename Epilogue>
struct BlockMMA<
    complex64_t,
    U,
    BM,
    BN,
    BK,
    WM,
    WN,
    transpose_a,
    transpose_b,
    lda_tgp,
    ldb_tgp,
    AccumType,
    Epilogue> {
  static_assert(
      metal::is_same_v<AccumType, float>,
      "BlockMMA<complex64_t,...> expects float accumulators");
  static_assert(
      metal::is_same_v<U, complex64_t>,
      "For complex BlockMMA, U must be complex64_t; use a different epilogue for projections");
  // MMAFrag size
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;

  // Warp tile simdgroup matrix strides along M
  STEEL_CONST short TM_stride = kFragSize * WM;
  // Warp tile simdgroup matrix strides along M
  STEEL_CONST short TN_stride = kFragSize * WN;

  // Warp tile size along M
  STEEL_CONST short TM = BM / (kFragSize * WM);
  // Warp tile size along N
  STEEL_CONST short TN = BN / (kFragSize * WN);

  // Threadgroup A strides
  STEEL_CONST short A_str_m = transpose_a ? 1 : lda_tgp; // M
  STEEL_CONST short A_str_k = transpose_a ? lda_tgp : 1; // K

  // Threadgroup B strides
  STEEL_CONST short B_str_k = transpose_b ? 1 : ldb_tgp; // K
  STEEL_CONST short B_str_n = transpose_b ? ldb_tgp : 1; // N

  // Threadgroup strides along K
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;

  // When indexing complex as float[2]
  STEEL_CONST short A_str_m_f = A_str_m * 2;
  STEEL_CONST short A_str_k_f = A_str_k * 2;
  STEEL_CONST short B_str_k_f = B_str_k * 2;
  STEEL_CONST short B_str_n_f = B_str_n * 2;
  STEEL_CONST short tile_stride_a_f = tile_stride_a * 2;
  STEEL_CONST short tile_stride_b_f = tile_stride_b * 2;

  // Accumulators (real/imag)
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile_r;
  MMATile<AccumType, TM, TN, MMAFrag_acc_t> Ctile_i;

  // Offsets within threadgroup
  short sm, sn;
  short As_offset, Bs_offset;

  /* Constructor */
  METAL_FUNC BlockMMA(
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread {
    // Determine thread position in simdgroup matrix
    short tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);

    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;

    // Determine thread and simdgroup offset
    As_offset = (tm + sm) * A_str_m + (sn)*A_str_k; // (M,K)
    Bs_offset = (sm)*B_str_k + (tn + sn) * B_str_n; // (K,N)

    sm += tm;
    sn += tn;
  }

  /* Karatsuba MMA: 3 real MMAs per K-chunk */
  METAL_FUNC void mma(
      const threadgroup complex64_t* As,
      const threadgroup complex64_t* Bs) thread {
    // Adjust for simdgroup and thread location
    As += As_offset;
    Bs += Bs_offset;
    threadgroup const float* As_f =
        reinterpret_cast<threadgroup const float*>(As);
    threadgroup const float* Bs_f =
        reinterpret_cast<threadgroup const float*>(Bs);

    // Iterate over BK in blocks of kFragSize
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);

      MMATile<AccumType, TM, 1, MMAFrag_acc_t> Ar, Ai;
      Ar.template load<float, WM, 1, A_str_m_f, A_str_k_f>(As_f + 0);
      Ai.template load<float, WM, 1, A_str_m_f, A_str_k_f>(As_f + 1);

      simdgroup_barrier(mem_flags::mem_none);

      MMATile<AccumType, 1, TN, MMAFrag_acc_t> Br, Bi;
      Br.template load<float, 1, WN, B_str_k_f, B_str_n_f>(Bs_f + 0);
      Bi.template load<float, 1, WN, B_str_k_f, B_str_n_f>(Bs_f + 1);

      simdgroup_barrier(mem_flags::mem_none);

      // P = Ar*Br ; Q = Ai*Bi ; R = (Ar+Ai)*(Br+Bi)
      MMATile<AccumType, TM, TN, MMAFrag_acc_t> P, Q, R;

      tile_matmad(P, Ar, Br, P);
      tile_matmad(Q, Ai, Bi, Q);

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(Ar)::kElemsPerTile; ++i)
        Ar.elems()[i] += Ai.elems()[i];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(Br)::kElemsPerTile; ++i)
        Br.elems()[i] += Bi.elems()[i];

      tile_matmad(R, Ar, Br, R);

      // C_r += P - Q ; C_i -= Q
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(Ctile_r)::kElemsPerTile; ++i) {
        const auto p = P.elems()[i];
        const auto q = Q.elems()[i];
        const auto r = R.elems()[i];
        Ctile_r.elems()[i] += (p - q);
        Ctile_i.elems()[i] += (r - p - q);
      }

      // Progress to next simdgroup tile
      As_f += tile_stride_a_f;
      Bs_f += tile_stride_b_f;
    }
  }

  /* Store results from simdgroup_matrix results into device memory */
  METAL_FUNC void store_result(device U* D, const int ldd) thread {
    // Adjust for simdgroup and thread location
    D += sm * ldd + sn;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread const auto& r = Ctile_r.frag_at(i, j);
        thread const auto& im = Ctile_i.frag_at(i, j);
        int off = (i * TM_stride) * ldd + (j * TN_stride);
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; k++) {
          D[off + k] = Epilogue::apply(complex64_t(r[k], im[k]));
        }
      }
    }
  }

  METAL_FUNC void store_result_slice(
      device U* D,
      const int ldd,
      short2 start,
      short2 stop) thread {
    D += sm * ldd + sn;
    start -= short2(sn, sm);
    stop -= short2(sn, sm);

    if (stop.y <= 0 || stop.x <= 0)
      return;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; ++i) {
      const int row = i * TM_stride;
      if (row >= start.y && row < stop.y) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < TN; ++j) {
          const int off = row * ldd + (j * TN_stride);
          thread const auto& r = Ctile_r.frag_at(i, j);
          thread const auto& im = Ctile_i.frag_at(i, j);

          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; ++k) {
            const int col = j * TN_stride + k;
            if (col >= start.x && col < stop.x) {
              D[off + k] = Epilogue::apply(complex64_t(r[k], im[k]));
            }
          }
        }
      }
    }
  }

  METAL_FUNC void
  store_result_safe(device U* D, const int ldd, short2 dst_tile_dims) thread {
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < TN; j++) {
          int off = (i * TM_stride) * ldd + (j * TN_stride);
          thread const auto& r = Ctile_r.frag_at(i, j);
          thread const auto& im = Ctile_i.frag_at(i, j);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[off + k] = Epilogue::apply(complex64_t(r[k], im[k]));
            }
          }
        }
      }
    }
  }

  /* Apply epilogue */
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile_r)::kElemsPerTile; i++) {
      complex64_t out = epilogue_op.apply(
          complex64_t(Ctile_r.elems()[i], Ctile_i.elems()[i]));
      Ctile_r.elems()[i] = out.real;
      Ctile_i.elems()[i] = out.imag;
    }
  }

  /* Apply epilogue */
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue(
      const device U* C,
      const int ldc,
      const int fdc,
      thread const BinaryEpilogue& epilogue_op) thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;

    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        // Get accumulated result and associated offset in Cr, Ci
        thread auto& r = Ctile_r.frag_at(i, j);
        thread auto& im = Ctile_i.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;

        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile_r)::kElemsPerFrag; k++) {
          complex64_t out = epilogue_op.apply(
              complex64_t(r[k], im[k]), C[offset_c + k * fdc]);
          r[k] = out.real;
          im[k] = out.imag;
        }
      }
    }
  }

  /* Apply epilogue */
  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue_safe(
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const BinaryEpilogue& epilogue_op) thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        // Get accumulated result and associated offset in Cr, Ci
        thread auto& r = Ctile_r.frag_at(i, j);
        thread auto& im = Ctile_i.frag_at(i, j);
        int offset_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;

        constexpr short kelems = decltype(Ctile_r)::kElemsPerFrag;
        complex64_t tmp[kelems];

        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          if ((j * TN_stride + k) < dst_tile_dims.x &&
              (i * TM_stride) < dst_tile_dims.y) {
            tmp[k] = C[offset_c + k * fdc];
          } else {
            tmp[k] = complex64_t(0.0f, 0.0f);
          }
        }

        // Apply epilogue
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          complex64_t out = epilogue_op.apply(complex64_t(r[k], im[k]), tmp[k]);
          r[k] = out.real;
          im[k] = out.imag;
        }
      }
    }
  }

  /* Store results from simdgroup_matrix results into device memory */
  METAL_FUNC void store_result(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      thread const Epilogue& epilogue_op) const thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;

    constexpr short kelems = decltype(Ctile_r)::kElemsPerFrag;

    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        // Get accumulated result and associated offset in Cr, Ci
        thread const auto& r = Ctile_r.frag_at(i, j);
        thread const auto& im = Ctile_i.frag_at(i, j);
        int off_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
        int off_d = (i * TM_stride) * ldd + (j * TN_stride);

        // Apply epilogue
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          D[off_d + k] =
              epilogue_op.apply(complex64_t(r[k], im[k]), C[off_c + k * fdc]);
        }
      }
    }
  }

  METAL_FUNC void store_result_safe(
      device U* D,
      const int ldd,
      const device U* C,
      const int ldc,
      const int fdc,
      short2 dst_tile_dims,
      thread const Epilogue& epilogue_op) const thread {
    // Adjust for simdgroup and thread location
    C += (sm)*ldc + (sn)*fdc;
    D += (sm)*ldd + sn;
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    constexpr short kelems = decltype(Ctile_r)::kElemsPerFrag;

    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; i++) {
      if (i * TM_stride < dst_tile_dims.y) {
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < TN; j++) {
          // Get accumulated result and associated offset in Cr, Ci
          thread const auto& r = Ctile_r.frag_at(i, j);
          thread const auto& im = Ctile_i.frag_at(i, j);
          int off_c = (i * TM_stride) * ldc + (j * TN_stride) * fdc;
          int off_d = (i * TM_stride) * ldd + (j * TN_stride);

          // Apply epilogue
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < kelems; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              D[off_d + k] = epilogue_op.apply(
                  complex64_t(r[k], im[k]), C[off_c + k * fdc]);
            }
          }
        }
      }
    }
  }
};

} // namespace steel
} // namespace mlx

// End mlx/backend/metal/kernels/steel/gemm/mma.h

struct A13Sigmoid {
  template <typename T>
  T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};

struct A13Multiply {
  template <typename T>
  T operator()(T x, T y) thread {
    return x * y;
  }
};

struct A13SwiGLU {
    static METAL_FUNC half apply(float accum, half up) {
        half gate = half(accum);
        half sigmoid = A13Sigmoid()(gate);
        half silu = A13Multiply()(gate, sigmoid);
        return A13Multiply()(silu, up);
    }
};
"""

_A13_GATE_SOURCE = r"""
    using namespace mlx::steel;
    using loader_a_t = BlockLoader<half, 64, 32, 40, true, 128>;
    using loader_b_t = BlockLoader<half, 32, 32, 40, true, 128>;
    using mma_t = BlockMMA<half, half, 64, 32, 32, 2, 2,
                          false, true, 40, 40, float, A13SwiGLU>;
    const ushort simd_lane_id = thread_index_in_simdgroup;
    const ushort simd_group_id = simdgroup_index_in_threadgroup;
    const int c_row = int(threadgroup_position_in_grid.y) * 64;
    const int c_col = int(threadgroup_position_in_grid.x) * 32;
    threadgroup half As[64 * 40];
    threadgroup half Bs[32 * 40];
    threadgroup_barrier(mem_flags::mem_none);
    thread mma_t mma_op(simd_group_id, simd_lane_id);
    thread loader_a_t loader_a(x + size_t(c_row) * K, K, As, simd_group_id, simd_lane_id);
    thread loader_b_t loader_b(weight + size_t(c_col) * K, K, Bs, simd_group_id, simd_lane_id);
    const int gemm_k_iterations = iterations[0];
    for (int k = 0; k < gemm_k_iterations; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_unsafe();
      loader_b.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    threadgroup_barrier(mem_flags::mem_none);
    const size_t offset = size_t(c_row) * N + c_col;
    thread const A13SwiGLU epilogue = {};
    mma_op.store_result(out + offset, N, up + offset, N, 1, epilogue);
"""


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
            template=[("N", rows), ("K", cols)],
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


_MPP_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""


_MPP_BODY = r"""
    constexpr int BM = 64, BN = 64, BK = 64;
    const int M = int(x_shape[1]);
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    const int col0 = int(threadgroup_position_in_grid.x) * BN;
    const uint tid = thread_position_in_threadgroup.x;
    alignas(16) threadgroup float ctile[BM * BN];

    metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline>
        ta((device half*)x, metal::dextents<int32_t, 2>(K, M));
    metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tw((device half*)weight, metal::dextents<int32_t, 2>(WS, K));
    auto ma = ta.slice(0, row0);
    auto mb = tw.slice(col0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto accum = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ma)>,
        metal::remove_addrspace_t<decltype(mb)>, float>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }
    for (int kk = 0; kk < K; kk += BK) {
        auto left = ta.slice(kk, row0);
        auto right = tw.slice(col0, kk);
        op.run(left, right, accum);
    }
    metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tc(ctile, metal::dextents<int32_t, 2>(BN, BM));
    accum.store(tc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < BM * BN; i += 128) {
        const int row = row0 + i / BN;
        if (row < T) {
            out[row * N + OFF + col0 + i % BN] = static_cast<bfloat16_t>(ctile[i]);
        }
    }
"""


_MPP_SOURCE = r"""
    constexpr int WS = N, OFF = 0;
""" + _MPP_BODY


_MPP_HI_SOURCE = r"""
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
    constexpr int WS = NW, OFF = NW;
""" + _MPP_BODY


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
        source=r'''
            uint n = thread_position_in_grid.z;
            uint b = n / Hv, hv = n % Hv, hk = hv / (Hv / Hk);
            uint lane = thread_position_in_threadgroup.x;
            uint kg = lane % 8;
            uint dv = 8 * thread_position_in_grid.y + 2 * (lane / 8);
            int L = length;
            float2 s[Dk / 8];
            for (int i = 0; i < Dk / 8; ++i) {
                uint dk = (Dk / 8) * kg + i;
                s[i] = float2(state[(n * Dv + dv) * Dk + dk],
                              state[(n * Dv + dv + 1) * Dk + dk]);
            }
            // Each word holds two BF16 values, widened exactly at use.
            const device uint* kw = reinterpret_cast<const device uint*>(k);
            const device uint* qw = reinterpret_cast<const device uint*>(q);
            uint kc[Dk / 16], qc[Dk / 16];
            uint qbase0 = ((b * L + 0) * Hk + hk) * Dk + (Dk / 8) * kg;
            uint vbase0 = ((b * L + 0) * Hv + hv) * Dv + dv;
            for (int i = 0; i < Dk / 16; ++i) {
                kc[i] = kw[qbase0 / 2 + i];
                qc[i] = qw[qbase0 / 2 + i];
            }
            float gc = float(g[(b * L + 0) * Hv + hv]);
            InT bc = beta[(b * L + 0) * Hv + hv];
            InT vc0 = v[vbase0];
            InT vc1 = v[vbase0 + 1];
            for (int t = 0; t < L; ++t) {
                int tn = min(t + 1, L - 1);
                uint qnext = ((b * L + tn) * Hk + hk) * Dk + (Dk / 8) * kg;
                uint vnext = ((b * L + tn) * Hv + hv) * Dv + dv;
                uint kn[Dk / 16], qn[Dk / 16];
                for (int i = 0; i < Dk / 16; ++i) {
                    kn[i] = kw[qnext / 2 + i];
                    qn[i] = qw[qnext / 2 + i];
                }
                float gn = float(g[(b * L + tn) * Hv + hv]);
                InT bn = beta[(b * L + tn) * Hv + hv];
                InT vn0 = v[vnext];
                InT vn1 = v[vnext + 1];

                uint vbase = ((b * L + t) * Hv + hv) * Dv + dv;
                float decay = gc;
                float2 kv = 0.0f;
                for (int i = 0; i < Dk / 8; ++i) {
                    s[i] = s[i] * decay;
                    kv += s[i] * as_type<float>((i & 1) ? (kc[i / 2] & 0xffff0000u) : (kc[i / 2] << 16));
                }
                for (ushort m = 1; m < 8; m <<= 1) {
                    kv.x += simd_shuffle_xor(kv.x, m);
                    kv.y += simd_shuffle_xor(kv.y, m);
                }
                float2 value = float2(vc0, vc1);
                float2 delta = (value - kv) * float(bc);
                float2 out = 0.0f;
                for (int i = 0; i < Dk / 8; ++i) {
                    s[i] = s[i] + as_type<float>((i & 1) ? (kc[i / 2] & 0xffff0000u) : (kc[i / 2] << 16)) * delta;
                    out += s[i] * as_type<float>((i & 1) ? (qc[i / 2] & 0xffff0000u) : (qc[i / 2] << 16));
                }
                for (ushort m = 1; m < 8; m <<= 1) {
                    out.x += simd_shuffle_xor(out.x, m);
                    out.y += simd_shuffle_xor(out.y, m);
                }
                if (kg == 0) {
                    y[vbase] = InT(out.x);
                    y[vbase + 1] = InT(out.y);
                }
                for (int i = 0; i < Dk / 16; ++i) {
                    kc[i] = kn[i];
                    qc[i] = qn[i];
                }
                gc = gn;
                bc = bn;
                vc0 = vn0;
                vc1 = vn1;
            }
            for (int i = 0; i < Dk / 8; ++i) {
                uint dk = (Dk / 8) * kg + i;
                next_state[(n * Dv + dv) * Dk + dk] = s[i].x;
                next_state[(n * Dv + dv + 1) * Dk + dk] = s[i].y;
            }
        ''',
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


_CAUSAL_CONV_SOURCE = r"""
    const int c = thread_position_in_grid.x;
    const int t = thread_position_in_grid.y;
    if (t >= length) return;
    auto w = weight + c * kernel_size;
    float acc = 0.0;
    for (int i = 0; i < kernel_size; ++i) {
        const int row = t + i - (kernel_size - 1);
        const InT value = row >= 0 ? x[row * 8192 + c] : InT(0);
        acc += static_cast<float>(value) * w[i];
    }
    out[t * 8192 + c] = static_cast<InT>(acc);
"""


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
            template=[("InT", mixed_qkv.dtype)],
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
