# SPDX-License-Identifier: Apache-2.0
"""Full-attention prefill on the M5 tensor units (NAX) with the relative-bias
band, per-query sinks and causality computed in-kernel.

TASK native-prefill-full-attention-b, Rung 2. The kernel body is MLX 0.32.4's
``attention_nax`` (``mlx/backend/metal/kernels/steel/attn/kernels/
steel_attention_nax.h``, MIT, Copyright Apple Inc.) with its function
constants fixed (``do_causal`` on, no mask array, no ``save_lse``) and three
changes, none of which alters the set of keys or their logits:

* the zero-value sink starts each row's online softmax (``max = log2e*sink``,
  ``sum = 1``), as MLX's own ``has_sinks`` path does, but per query row instead
  of per head (the stock path carries it as a zero K/V row plus a mask column);
* key blocks within ``R`` of the query block add ``log2e * rel[i, h, d]`` for
  ``0 <= d < R`` -- the same bf16 value, scaled the same way, that the stock
  path's additive mask adds -- and every other visible key adds nothing (the
  stock mask adds exactly ``+0``);
* future keys are removed by the causal test (stock: ``-inf`` mask entries).

So per row the logits are bit-identical to the stock route's; only the fp32
summation grouping differs (no extra sink column shifting the key tiles), the
faithful class. No mask is materialized, no K/V is concatenated and the visit
is one dispatch, so the cost is the unmasked NAX attention's.

Kill switch: ``ENGINETAILOR_INKLING2_FULL_NAX=0`` (or ``kernels._FULL_NAX =
False``) restores ``_masked_attention``.
"""

from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx

_INCLUDE_ROOT = Path(mx.__file__).resolve().parent / "include"
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')


def _inline(rel: str, seen: set) -> str:
    """Inline MLX's quoted kernel headers (the JIT compiler has no include path)."""
    if rel in seen:
        return ""
    seen.add(rel)
    out = []
    for line in (_INCLUDE_ROOT / rel).read_text().splitlines():
        m = _INCLUDE_RE.match(line)
        if m:
            out.append(_inline(m.group(1), seen))
        elif line.strip() == "#pragma once":
            continue
        else:
            out.append(line)
    return "\n".join(out)


_KERNEL_FN = r"""
namespace inkling2_nax {

using namespace mlx::steel;

struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); }
};

template <typename T, int BQ, int BK, int BD, int BV, int WM, int WN, int HQ, int HKV, int R>
METAL_FUNC void banded_attention(
    const device T* Q, const device T* K, const device T* V,
    const device T* rel, const device T* sinks, device T* O,
    const constant int64_t* q_strides, const constant int64_t* k_strides,
    const constant int64_t* v_strides, const constant int64_t* rel_strides,
    const constant int64_t* sink_strides, const int qL, const int kL,
    const float scale, uint simd_lane_id, uint simd_group_id, uint3 tid) {
  using AccumType = float;
  (void)simd_lane_id;
  ulong3 tidl{tid.x, tid.y, tid.z};
  const int b = int(tid.z);
  const int h = int(tid.y);
  const int qL_off = kL - qL;
  const int NQ_aligned = qL / BQ;
  const int qL_rem = qL - NQ_aligned * BQ;
  const int NK = (kL + BK - 1) / BK;
  const int NK_aligned = kL / BK;
  const int kL_rem = kL - NK_aligned * BK;
  const bool align_Q = qL_rem == 0;
  const bool align_K = kL_rem == 0;
  const int q_ld = int(q_strides[2]);
  const int k_ld = int(k_strides[2]);
  const int v_ld = int(v_strides[2]);
  constexpr int o_ld = HQ * BV;

  Q += tidl.z * q_strides[0] + tidl.y * q_strides[1] + tidl.x * BQ * q_strides[2];
  const ulong kv_head_idx = ulong(h / (HQ / HKV));
  K += tidl.z * k_strides[0] + kv_head_idx * k_strides[1];
  V += tidl.z * v_strides[0] + kv_head_idx * v_strides[1];
  // O is [B, L, HQ, BV] (the attention output's consumer layout).
  O += tidl.z * ulong(qL) * o_ld + tidl.y * BV + tidl.x * BQ * ulong(o_ld);

  const metal::uniform<float> scale2 =
      make_uniform(scale) * make_uniform(1.44269504089f);

  constexpr short kU = 16;
  constexpr int kNWarps = WM * WN;
  static_assert(BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0, "BQ");
  constexpr int TQ = BQ / (kNWarps * kU);
  constexpr int TD = BD / kU;
  constexpr int TV = BV / kU;
  constexpr short TK = BK / kU;
  static_assert(TQ == 1, "Check TQ");
  using otile_t = NAXTile<AccumType, TQ, TV>;
  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * simd_group_id;
  Q += tm * q_ld;

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  constexpr short kRowsPT = otile_t::kRowsPerThread;
  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  // Per-query zero-value sink: the row's softmax starts at its logit.
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    int r = int(tid.x) * BQ + tm + i * otile_t::kFragRowsJump + sm;
    r = r < qL ? r : qL - 1;
    const AccumType s = static_cast<AccumType>(
        sinks[b * sink_strides[0] + r * sink_strides[1] + h * sink_strides[2]]);
    max_score[i] = M_LOG2E_F * s;
    sum_score[i] = 1;
  }

  // Causal: the last key block any row of this query block can see.
  int kb_lim;
  int kb_min_causal;
  {
    int q_max = (int(tid.x) + 1) * BQ + qL_off;
    kb_lim = min(NK, (q_max + BK - 1) / BK);
    int q_min = max(0, int(tid.x) * BQ + qL_off);
    kb_min_causal = q_min / BK;
  }
  // Key blocks whose last key is within R of the block's first query carry
  // the relative bias; all earlier keys are bias-free (stock mask adds +0).
  const int band_first_col = int(tid.x) * BQ + qL_off - R + 1;

  const bool is_last_q = int(tid.x) == NQ_aligned;
  const short lim_rows_q = qL_rem - tm;
  const short lim_rows_k = kL_rem;

  for (int kb = 0; kb < kb_lim; kb++) {
    const int is_last_k = (kb == NK_aligned);

    using stile_t = NAXTile<AccumType, TQ, TK>;
    stile_t Stile;
    Stile.clear();

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
        for (short id = 0; id < TD; id++) {
          NAXTile<T, 1, 1> Qtile;
          NAXTile<T, 2, 1> Ktile;
          const int Q_load_off = iq * kU * q_ld + id * kU;
          const int K_load_off = ik * kU * k_ld + id * kU;
          if (!align_Q && is_last_q) {
            Qtile.load_rows(Q + Q_load_off, q_ld, lim_rows_q - iq * kU);
          } else {
            Qtile.load(Q + Q_load_off, q_ld);
          }
          if (!align_K && is_last_k) {
            Ktile.load_rows(K + K_load_off, k_ld, lim_rows_k - ik * kU);
          } else {
            Ktile.load(K + K_load_off, k_ld);
          }
          stile_t::NAXFrag_t::mma(
              Stile.frag_at(iq, ik), Stile.frag_at(iq, ik + 1),
              Qtile.frag_at(0, 0), metal::false_type{},
              Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= float(scale2);
    }

    if (!align_K && is_last_k) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < kL_rem) ? fg[loc] : neg_inf;
            }
          }
        }
      }
    }

    if (kb >= kb_min_causal) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;
      const int base_row = int(tid.x) * BQ + qL_off + tm;
      const int base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const auto c = base_col + ik * kU + jj + sn;
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
          }
        }
      }
    }

    if (kb * BK + BK - 1 >= band_first_col) {
      const int base_row = int(tid.x) * BQ + tm;
      const int base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const int r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const int c = base_col + ik * kU + jj + sn;
              const int dist = qL_off + r - c;
              const auto loc = ii * stile_t::kFragThrCols + jj;
              if (dist >= 0 && dist < R && r < qL && c < kL) {
                fg[loc] += M_LOG2E_F * AccumType(rel[
                    b * rel_strides[0] + r * rel_strides[1] +
                    h * rel_strides[2] + dist * rel_strides[3]]);
              }
            }
          }
        }
      }
    }

    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        if constexpr (BV == 128) {
          if (id == 4) {
            threadgroup_barrier(mem_flags::mem_none);
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int V_load_off = ik * kU * v_ld + id * kU;
          if (!align_K && is_last_k) {
            Vtile.load_rows(V + V_load_off, v_ld, lim_rows_k - ik * kU);
          } else {
            Vtile.load(V + V_load_off, v_ld);
          }
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1),
              Stile.frag_at(iq, ik), metal::false_type{},
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
        }
      }
    }

    K += BK * k_ld;
    V += BK * v_ld;
  }

  threadgroup_barrier(mem_flags::mem_none);

  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }
  Otile.template row_bin_op<MulOp>(rcp);

  O += tm * o_ld;
  if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0)
      return;
    Otile.store_rows(O, o_ld, lim_rows_q);
  } else {
    Otile.store(O, o_ld);
  }
}

}  // namespace inkling2_nax
"""

_BODY = """
    inkling2_nax::banded_attention<T, BQ, BK, 128, 128, 4, 1, HQ, HKV, R>(
        q, k, v, rel, sink, out, q_strides, k_strides, v_strides,
        rel_strides, sink_strides, dims[0], dims[1], scale[0],
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
        threadgroup_position_in_grid);
"""

# NAX tile shape of MLX's own bf16 D=128 attention_nax instantiation.
_BQ = 64
_BK = 32
_kernel = None


def _header() -> str:
    seen: set = set()
    parts = [
        _inline("mlx/backend/metal/kernels/steel/attn/nax.h", seen),
        _inline("mlx/backend/metal/kernels/steel/utils.h", seen),
    ]
    return "\n".join(parts) + _KERNEL_FN


def nax_full_attention(q, k, v, rel, sink, *, scale):
    """Full-attention (window 0) prefill block; same arguments/result as
    ``kernels._masked_attention(q, k, v, rel, sink, scale, 0, None)``.

    q: [B, Hq, L, 128] (the last L of S keys); k, v: [B, Hkv, S, 128];
    rel: [B, L, Hq, R]; sink: [B, L, Hq]. Returns [B, Hq, L, 128] (a transposed
    view of a [B, L, Hq, 128] buffer).
    """
    global _kernel
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="enginetailor_inkling2_full_nax",
            input_names=["q", "k", "v", "rel", "sink", "dims", "scale"],
            output_names=["out"],
            source=_BODY,
            header=_header(),
            ensure_row_contiguous=False,
        )
    dims = mx.array([length, s], dtype=mx.int32)
    out = _kernel(
        inputs=[q, k, v, rel, sink, dims, mx.array([scale], dtype=mx.float32)],
        template=[
            ("T", q.dtype),
            ("BQ", _BQ),
            ("BK", _BK),
            ("HQ", hq),
            ("HKV", hkv),
            ("R", rel.shape[-1]),
        ],
        grid=(((length + _BQ - 1) // _BQ) * 128, hq, b),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, length, hq, d)],
        output_dtypes=[q.dtype],
    )[0]
    return out.transpose(0, 2, 1, 3)
