// SPDX-License-Identifier: Apache-2.0
// Derived from SGLang (https://github.com/sgl-project/sglang), Apache-2.0:
//   csrc/elementwise/fused_add_rmsnorm.cuh and
//   per_token_group_quant_8bit_v2.cuh.
// Modified from upstream -- changes: both are folded into one launch that
// emits group-128 UE8M0 fp8 plus a row-major fp32 scale. See NOTICE.
//
// Fused (residual-add) RMSNorm + group-128 UE8M0 fp8 activation quant for the
// enginetailor fp8 batched-prefill path.
//
// TASK qwen3-4b-sm100-fp8-quant-fuse. On the DeepGEMM fp8 batched prefill the
// qkv-input and gate_up-input activation quants each read the bf16 output of an
// SGL `fused_add_rmsnorm`, then re-read it in a standalone group-quant kernel:
//   1. sglang.jit_kernel.norm.fused_add_rmsnorm      (fused_add_rmsnorm.cuh)
//   2. sglang_per_token_group_quant_fp8(..ue8m0..)   (per_token_group_quant_8bit_v2.cuh)
// This kernel folds BOTH into ONE launch: residual += delta; x = rmsnorm(residual)*w
// (bf16); then group-128 UE8M0 quant of x -> fp8 xq + a per-group fp32 power-of-two
// scale (deep_gemm.ceil_to_ue8m0 == fast_pow2(fast_log2_ceil)). The scale is emitted
// in the ROW-MAJOR fp32 UE8M0 form; the host wrapper packs it to DeepGEMM's
// column-major TMA-aligned int32 layout with the ~1.6us `get_mn_major_tma_aligned_
// packed_ue8m0_tensor` op (cheaper than the eliminated bf16-x write+reread).
//
// BIT-EXACT BY CONSTRUCTION vs the two-kernel [SGL fused_add_rmsnorm -> v2 quant]
// path (which the teacher-forced gate accepts at stage-4 503/512 = 98.2%):
//   * the residual add + fp32 square-sum reduction + rms are copied verbatim from
//     fused_add_rmsnorm.cuh (kCastXBeforeOutMul=false), so the bf16 normed x is
//     byte-identical to the SGL twin's output;
//   * the group amax is a MAX (order-independent) so it is identical regardless of
//     reduction layout; the ue8m0 scale (fast_log2_ceil/fast_pow2) and the fp8 cast
//     (fmul2_rn + __nv_cvt_float2_to_fp8x2 SATFINITE E4M3) are copied verbatim from
//     the v2 quant kernel, so xq matches given the same bf16 x.
// So DeepGEMM receives byte-identical (xq, scale) to [SGL-twin-norm + dg quant].
//
// Layout (hidden=2560, VEC=32B/thread): one block per token, 160 threads, each
// owning 16 contiguous bf16 (one AlignedVector<bf16x2,8>). GROUP_SIZE=128 = 8
// threads; 20 groups span 5 warps (4 groups/warp), so a group's amax is an
// 8-lane subgroup reduce_max, exactly matching the v2 quant's THREADS_PER_SUBWARP=8.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cooperative_groups/reduce.h>
#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_fp8.h>
#include <type_traits>

namespace {

constexpr int kGroupSize = 128;
constexpr int kThreadsPerGroup = 8;          // GROUP_SIZE / (VEC_BYTES/sizeof(bf16))
constexpr float kFp8Max = 448.0f;

// ---- ue8m0 scale + fp8 helpers (verbatim from per_token_group_quant_8bit_v2.cuh) ---
__device__ __forceinline__ float fast_pow2(int x) {
  uint32_t bits_x = (x + 127) << 23;
  return __uint_as_float(bits_x);
}
__device__ __forceinline__ int fast_log2_ceil(float x) {
  auto bits_x = __float_as_uint(x);
  auto exp_x = (bits_x >> 23) & 0xff;
  auto man_bits = bits_x & ((1 << 23) - 1);
  return exp_x - 127 + (man_bits != 0);
}
__device__ __forceinline__ void calculate_fp8_scales_ue8m0(float amax, float& scale, float& scale_inv) {
  constexpr float MAX_8BIT_INV = 1.0f / kFp8Max;
  auto exp_scale_inv = fast_log2_ceil(amax * MAX_8BIT_INV);
  scale = fast_pow2(-exp_scale_inv);
  scale_inv = fast_pow2(exp_scale_inv);
}
__device__ __forceinline__ float2 fmul2_rn_(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  return __fmul2_rn(a, b);
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

// 8-lane subgroup max within a warp (mirrors v2 GroupReduceMax<8>).
__device__ __forceinline__ float group_reduce_max8(float val) {
  constexpr device::warp::mask_t kSub = (device::warp::mask_t{1} << kThreadsPerGroup) - 1;
  const device::warp::mask_t mask = kSub << (kThreadsPerGroup * ((threadIdx.x % 32) / kThreadsPerGroup));
  return device::warp::reduce_max<kThreadsPerGroup>(val, mask);
}

// hidden=2560 with 32-byte vectors => 8 packed bf16x2 per thread, 160 threads.
template <typename T, bool kUsePDL>
__global__ void fused_add_rmsnorm_group_quant_kernel(
    T* __restrict__ input,                 // (N, D) bf16 delta (consumed, not written)
    T* __restrict__ residual,              // (N, D) bf16, updated in place to residual+delta
    const T* __restrict__ weight,          // (D,) bf16 rmsnorm weight
    __nv_fp8_e4m3* __restrict__ xq,        // (N, D) fp8 output
    float* __restrict__ scale,             // (N, D/128) fp32 row-major ue8m0 scale_inv
    int vec_hidden_size,                   // D / 16
    int num_groups,                        // D / 128
    float eps) {
  using namespace device;
  constexpr int kInner = 8;                        // 32B / (2B*2) packed pairs per thread
  using packed_t = packed_t<T>;                    // bf16x2
  using vec_t = AlignedVector<packed_t, kInner>;   // 16 bf16 per thread

  __shared__ float shared_memory[32];

  const auto token_id = blockIdx.x;
  vec_t v;        // delta -> (residual+delta) bf16
  vec_t v_weight;
  packed_t normed[kInner];                          // bf16 normed x (kept in registers)
  float2 acc_square = make_float2(0.0f, 0.0f);

  PDLWaitPrimary<kUsePDL>();

  {
    vec_t* p = reinterpret_cast<vec_t*>(input) + token_id * vec_hidden_size;
    vec_t* p_res = reinterpret_cast<vec_t*>(residual) + token_id * vec_hidden_size;
    const vec_t* p_weight = reinterpret_cast<const vec_t*>(weight);
    v = p[threadIdx.x];
    vec_t v_res = p_res[threadIdx.x];
    v_weight = p_weight[threadIdx.x];
#pragma unroll
    for (int i = 0; i < kInner; i++) {
      float2 val = cast<fp32x2_t, packed_t>(v[i]);
      float2 res = cast<fp32x2_t, packed_t>(v_res[i]);
      float2 inp_res = make_float2(val.x + res.x, val.y + res.y);
      acc_square.x += inp_res.x * inp_res.x;
      acc_square.y += inp_res.y * inp_res.y;
      v[i] = cast<packed_t, fp32x2_t>(inp_res);     // bf16-rounded residual
    }
    p_res[threadIdx.x] = v;                          // store residual (bf16)
  }

  // CTA reduce of the square sum (verbatim from fused_add_rmsnorm.cuh).
  auto cg_warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  float warp_sum = cooperative_groups::reduce(cg_warp, acc_square.x + acc_square.y, cooperative_groups::plus<float>());
  float* buffer = shared_memory;
  if (threadIdx.x % 32 == 0) buffer[threadIdx.x / 32] = warp_sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float cta_sum = cooperative_groups::reduce(
        cg_warp, (threadIdx.x < blockDim.x / 32) ? buffer[threadIdx.x] : 0.0f, cooperative_groups::plus<float>());
    buffer[threadIdx.x] = rsqrtf(eps + cta_sum * (1.0f / static_cast<float>(vec_hidden_size * 16)));
  }
  __syncthreads();
  const float rms_rcp = buffer[threadIdx.x / 32];

  // Normed bf16 x = bf16(residual) * weight * rms  (kCastXBeforeOutMul=false path).
  float local_absmax = 1e-10f;
#pragma unroll
  for (int i = 0; i < kInner; i++) {
    float2 valf = cast<fp32x2_t, packed_t>(v[i]);       // v[i] holds bf16-rounded residual
    float2 wf = cast<fp32x2_t, packed_t>(v_weight[i]);
    float2 o = make_float2(valf.x * wf.x * rms_rcp, valf.y * wf.y * rms_rcp);
    normed[i] = cast<packed_t, fp32x2_t>(o);            // bf16 round -> byte-identical to SGL twin
    float2 nf = cast<fp32x2_t, packed_t>(normed[i]);
    local_absmax = fmaxf(local_absmax, fmaxf(fabsf(nf.x), fabsf(nf.y)));
  }

  // Group-128 UE8M0 quant. group = threadIdx.x / 8, lane_in_group = threadIdx.x % 8.
  local_absmax = group_reduce_max8(local_absmax);
  float y_scale, y_scale_inv;
  calculate_fp8_scales_ue8m0(local_absmax, y_scale, y_scale_inv);
  const int group_id = threadIdx.x / kThreadsPerGroup;
  if ((threadIdx.x % kThreadsPerGroup) == 0) {
    scale[token_id * num_groups + group_id] = y_scale_inv;
  }
  const float2 y_scale2 = make_float2(y_scale, y_scale);
  int4 out_buf;
  auto* out_ptr = reinterpret_cast<__nv_fp8x2_storage_t*>(&out_buf);
#pragma unroll
  for (int i = 0; i < kInner; i++) {
    float2 nf = cast<fp32x2_t, packed_t>(normed[i]);
    float2 q = fmul2_rn_(nf, y_scale2);
    q.x = fminf(fmaxf(q.x, -kFp8Max), kFp8Max);
    q.y = fminf(fmaxf(q.y, -kFp8Max), kFp8Max);
    out_ptr[i] = __nv_cvt_float2_to_fp8x2(q, __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<int4*>(xq + token_id * (vec_hidden_size * 16) + threadIdx.x * 16) = out_buf;

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL, typename DType>
struct FusedAddRMSNormGroupQuantKernel {
  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView xq,
      const tvm::ffi::TensorView scale,
      double eps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto D = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"num_groups"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({N, D}).with_strides({D, 1}).with_dtype<DType>().with_device(device).verify(input);
    TensorMatcher({N, D}).with_strides({D, 1}).with_dtype<DType>().with_device(device).verify(residual);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(weight);
    TensorMatcher({N, D}).with_strides({D, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(xq);
    TensorMatcher({N, G}).with_strides({G, 1}).with_dtype<float>().with_device(device).verify(scale);

    const int hidden_size = static_cast<int>(D.unwrap());
    const int num_groups = static_cast<int>(G.unwrap());
    RuntimeCheck(hidden_size % 16 == 0, "hidden_size ", hidden_size, " not multiple of 16");
    RuntimeCheck(hidden_size % kGroupSize == 0, "hidden_size ", hidden_size, " not multiple of 128");
    RuntimeCheck(num_groups == hidden_size / kGroupSize, "num_groups mismatch");
    const int vec_hidden_size = hidden_size / 16;
    const uint threads = (vec_hidden_size + 31) / 32 * 32;
    RuntimeCheck(threads == static_cast<uint>(vec_hidden_size), "hidden must be a multiple of 512 for this layout");

    auto kernel = fused_add_rmsnorm_group_quant_kernel<DType, kUsePDL>;
    LaunchKernel(static_cast<uint>(N.unwrap()), threads, device.unwrap())
        .enable_pdl(kUsePDL)(
            kernel,
            reinterpret_cast<DType*>(input.data_ptr()),
            reinterpret_cast<DType*>(residual.data_ptr()),
            reinterpret_cast<DType*>(weight.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3*>(xq.data_ptr()),
            reinterpret_cast<float*>(scale.data_ptr()),
            vec_hidden_size,
            num_groups,
            static_cast<float>(eps));
  }
};

}  // namespace
