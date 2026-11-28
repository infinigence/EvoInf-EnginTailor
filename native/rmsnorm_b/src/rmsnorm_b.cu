// rmsnorm_b.cu -- self-developed fused add-RMSNorm kernel for Qwen3-4B on SM100
// (sm_100), BF16, hidden = 2560. Candidate B (independent optimized).
//
// Algorithm reference (READ ONLY, not linked): the register-per-token fused
// add-RMSNorm shape is a well-known memory-bound pattern; we consulted SGLang
// jit_kernel/csrc/elementwise/fused_add_rmsnorm.cuh (Apache-2.0, sglang 0.5.15)
// and NVIDIA CUB block-reduce docs for the reduction structure ONLY. All source
// here is our own; no OSS object code is linked. See RESULT.md provenance.
//
// Design (memory-bound elementwise + reduction):
//   * one CTA per token row; each thread owns ONE wide vector read with a single
//     256-bit load (V256 = 16 bf16, "LDG.E.ENL2.256" on sm_100) when the row and
//     base pointers tile into 32-byte vectors, else a 128-bit load (V128 = 8
//     bf16). For hidden=2560 the 256-bit path uses 160 threads = 5 warps/CTA and
//     issues one L1 request/warp/tensor (32 sectors) -- 8x fewer L1 requests than
//     a scalar/128-bit load, which is what saturates HBM bandwidth here;
//   * inline (no pointer-helper) union access keeps the vectors in registers so
//     ptxas actually emits the wide LDG/STG (a pointer parameter or bf16x2
//     struct-array silently degrades to scalar 32-bit LDG.E);
//   * fp32 accumulation; warp-shuffle reduce -> shared -> single-warp CTA reduce;
//   * the bf16-rounded residual is held in registers across the reduction, so
//     the norm reads exactly the value written back (reference parity) with no
//     second global load.
//
// Numerics: matches enginetailor/ops/rmsnorm.py:add_reference. residual write-back is
// bit-exact to the reference's bf16 (residual+input); the normed output differs
// only by fp32 reduction order (<= 1 bf16 ULP class), gated by teacher-forced
// top-1 >= 98% end to end.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "rmsnorm_b.h"

namespace {

using pack_t = __nv_bfloat162;  // 2 bf16 = 4 bytes

// Explicit vector load/store units. Inline union access (below) makes ptxas
// emit wide LDG.128 (V128) / LDG.256 (V256, "LDG.E.ENL2.256" on sm_100) instead
// of the scalar 32-bit LDG.E it emits for a bf16x2 struct-array or when the
// packs are reached through a pointer parameter. NP = packs per thread.
struct __align__(32) u256 {
  uint4 a, b;
};
union V128 {
  using raw_t = uint4;
  uint4 raw;
  pack_t p[4];
};
union V256 {
  using raw_t = u256;
  u256 raw;
  pack_t p[8];
};

__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  }
  return x;
}

// CTA reduce of the per-thread partial sum-of-squares -> rsqrt(mean+eps). Only
// touches shared floats, so it does not spill the vector unions to memory.
__device__ __forceinline__ float cta_rsqrt(float partial, float* s_warp,
                                           int tid, int num_warps,
                                           float inv_hidden, float eps) {
  const int lane = tid & 31, wid = tid >> 5;
  float wsum = warp_reduce_sum(partial);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) s_warp[0] = rsqrtf(v * inv_hidden + eps);
  }
  __syncthreads();
  return s_warp[0];
}

// One CTA per token. Each active thread owns one V (NP packs = NP*2 bf16), read
// with a single wide load. The add/round/reduce/scale is INLINE (no pointer
// helper) so the union stays in registers and the loads/stores stay vectorized.
// Matches enginetailor/ops/rmsnorm.add_reference: residual := round(res+in) (bit-exact),
// input := round(float(res') * rsqrt(mean(res'^2)+eps) * float(weight)).
template <typename V, int NP>
__global__ void k_fars(__nv_bfloat16* __restrict__ input,
                       __nv_bfloat16* __restrict__ residual,
                       const __nv_bfloat16* __restrict__ weight,
                       int vec_count, long row_stride_vec,
                       float inv_hidden, float eps) {
  using raw_t = typename V::raw_t;
  __shared__ float s_warp[32];
  const int tid = threadIdx.x;
  const long row = blockIdx.x;

  raw_t* p_in = reinterpret_cast<raw_t*>(input) + row * row_stride_vec;
  raw_t* p_res = reinterpret_cast<raw_t*>(residual) + row * row_stride_vec;
  const raw_t* p_w = reinterpret_cast<const raw_t*>(weight);

  V xr;
  float partial = 0.0f;
  const bool active = tid < vec_count;
  if (active) {
    V vi, vr;
    vi.raw = p_in[tid];   // wide load; thread tid <-> vector tid (coalesced)
    vr.raw = p_res[tid];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
      float2 a = __bfloat1622float2(vi.p[j]);
      float2 b = __bfloat1622float2(vr.p[j]);
      float2 s = make_float2(a.x + b.x, a.y + b.y);  // exact fp32 sum of two bf16
      pack_t sb = __float22bfloat162_rn(s);           // round-to-nearest-even bf16
      xr.p[j] = sb;
      float2 sf = __bfloat1622float2(sb);             // reduce over the bf16 residual
      partial += sf.x * sf.x + sf.y * sf.y;
    }
    p_res[tid] = xr.raw;  // running residual (bit-exact to reference's bf16 add)
  }

  const float inv = cta_rsqrt(partial, s_warp, tid, blockDim.x >> 5,
                              inv_hidden, eps);

  if (active) {
    V vw, vo;
    vw.raw = p_w[tid];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
      float2 sf = __bfloat1622float2(xr.p[j]);
      float2 wf = __bfloat1622float2(vw.p[j]);
      // (x * rsqrt) * weight, all fp32, one rounding -- reference op order.
      float2 o = make_float2(sf.x * inv * wf.x, sf.y * inv * wf.y);
      vo.p[j] = __float22bfloat162_rn(o);
    }
    p_in[tid] = vo.raw;  // input := normed projection input
  }
}

}  // namespace

extern "C" rmsb_status_t rmsb_fused_add_rmsnorm(void* input,
                                                void* residual,
                                                const void* weight,
                                                long n_tokens,
                                                long hidden,
                                                long row_stride,
                                                rmsb_dtype_t dtype,
                                                float eps,
                                                void* stream) {
  if (input == nullptr || residual == nullptr || weight == nullptr) {
    return RMSB_ERR_NULLPTR;
  }
  if (dtype != RMSB_DTYPE_BF16) {
    return RMSB_ERR_UNSUPPORTED_DTYPE;
  }
  if (hidden <= 0 || n_tokens <= 0 || (hidden % 8) != 0) {
    return RMSB_ERR_UNSUPPORTED_SHAPE;
  }
  if (row_stride < hidden || (row_stride % 8) != 0) {
    return RMSB_ERR_UNSUPPORTED_SHAPE;
  }
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  dim3 grid(static_cast<unsigned int>(n_tokens));

  // Prefer the 256-bit path (16 bf16/thread -> one LDG.256, 32 sectors in one L1
  // request) when the row and the base pointers tile into whole 32-byte vectors;
  // else 128-bit (8 bf16/thread). hidden=2560 + fresh contiguous bf16 tensors
  // (256-byte aligned) take the 256-bit path (160 threads/CTA).
  const bool aligned32 =
      (hidden % 16 == 0) && (row_stride % 16 == 0) &&
      ((reinterpret_cast<uintptr_t>(input) % 32) == 0) &&
      ((reinterpret_cast<uintptr_t>(residual) % 32) == 0) &&
      ((reinterpret_cast<uintptr_t>(weight) % 32) == 0);

  int vec_count, threads;
  long row_stride_vec;
  if (aligned32 && (hidden / 16) <= 1024) {
    vec_count = static_cast<int>(hidden / 16);
    threads = ((vec_count + 31) / 32) * 32;
    row_stride_vec = row_stride / 16;
    k_fars<V256, 8><<<grid, dim3(threads), 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(input),
        reinterpret_cast<__nv_bfloat16*>(residual),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        vec_count, row_stride_vec, inv_hidden, eps);
  } else if ((hidden / 8) <= 1024) {
    vec_count = static_cast<int>(hidden / 8);
    threads = ((vec_count + 31) / 32) * 32;
    row_stride_vec = row_stride / 8;
    k_fars<V128, 4><<<grid, dim3(threads), 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(input),
        reinterpret_cast<__nv_bfloat16*>(residual),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        vec_count, row_stride_vec, inv_hidden, eps);
  } else {
    return RMSB_ERR_UNSUPPORTED_SHAPE;  // hidden > 8192: outside the shape family
  }

  if (cudaGetLastError() != cudaSuccess) {
    return RMSB_ERR_LAUNCH;
  }
  return RMSB_OK;
}

extern "C" const char* rmsb_version(void) {
  return "rmsnorm_b 1.0 (fused add-RMSNorm, bf16, sm_100, register-per-token)";
}
