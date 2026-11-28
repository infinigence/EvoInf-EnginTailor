// SPDX-License-Identifier: Apache-2.0
// Derived from SGLang (https://github.com/sgl-project/sglang), Apache-2.0:
//   sgl-kernel csrc/elementwise/rope.cuh -- `fused_rope_store_kernel`.
// Modified from upstream -- changes: the Q/K RMSNorm reduction and weight
// application are folded into the same kernel. See NOTICE.
//
// Fused QK-RMSNorm + RoPE + KV-store for the enginetailor bf16 batched-prefill prelude.
//
// TASK qwen3-4b-sm100-bf16-qknorm-rope-store-fuse. This collapses the two SGL JIT
// kernels the tip runs back-to-back --
//   1. sglang.jit_kernel.norm.fused_inplace_qknorm  (qknorm.cuh, 2.081 ms)
//   2. sglang.jit_kernel.rope.apply_rope_inplace_with_kvcache (rope.cuh
//      FusedRopeKernel::run_fused, 1.382 ms)
// -- into ONE kernel: inplace q/k RMSNorm -> NeoX RoPE (from the SHARED float32
// cos/sin cache, byte-exact with the two-kernel path) -> write rotated K and raw
// V into the flattened KV cache slots.
//
// The mechanism is eliminating the Q/K intermediate write+reread between the two
// kernels (~6 GB across 36 layers at N=8192). The body is a near-verbatim copy of
// SGL's `fused_rope_store_kernel` (rope.cuh) with the RMSNorm reduction + weight
// multiply folded in immediately after the head is loaded and before the rope
// rotation, so the accepted rope math (same cos_sin_cache, same fp32 rotate) is
// preserved. RMSNorm matches sgl_kernel/impl/norm.cuh apply_norm_impl exactly:
// out = fp32(x) * rsqrt(mean(x^2)+eps) * fp32(weight), reduced in fp32. The only
// numeric difference vs the two-kernel path is that the normalized q/k are NOT
// round-tripped through bf16 before the rotate (they stay in fp32 registers),
// which moves strictly TOWARD the fp32 reference -- the same <=1-ULP faithful
// class the teacher-forced gate already accepts for the rope fusion.
//
// The k pointer / k_cache are pre-offset by -num_qo_heads*head_dim in host code,
// matching both source kernels, so head_id indexes q and k uniformly.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>

#include <numeric>

namespace {

struct FusedQKNormRopeStoreParams {
  void* __restrict__ q_ptr;
  void* __restrict__ k_ptr;  // pre-offset by -num_qo_heads*head_dim elements
  const void* __restrict__ cos_sin_cache_ptr;
  const void* __restrict__ positions;
  int64_t q_stride_bytes;
  int64_t k_stride_bytes;
  int64_t head_stride_bytes;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t num_tokens;
  void* v_ptr;
  void* __restrict__ k_cache;
  void* __restrict__ v_cache;
  const void* __restrict__ out_loc;
  int64_t v_stride_bytes;
  int64_t cache_stride_bytes;
  const void* __restrict__ q_weight;  // [rope_dim] bf16 RMSNorm weight (q heads)
  const void* __restrict__ k_weight;  // [rope_dim] bf16 RMSNorm weight (k heads)
  float eps;
};

constexpr uint32_t kBlockSize = 128;

[[maybe_unused]]
constexpr auto next_pow2(uint32_t target, uint32_t factor = 1) {
  uint32_t power = 1;
  while (power * factor < target)
    power *= 2;
  return power;
}

template <bool kIsNeox, int64_t kRopeDim, bool kUsePDL, typename DType, typename IdType, uint32_t kWorkThreads>
__global__ void fused_qknorm_rope_store_kernel(const __grid_constant__ FusedQKNormRopeStoreParams params) {
  using namespace device;

  constexpr int64_t kCosSinStrideBytes = kRopeDim * sizeof(float);
  constexpr int64_t kVecSize = kRopeDim / (2 * kWorkThreads * (1 + kIsNeox));
  using DType2 = packed_t<DType>;
  using InputStorage = AlignedVector<DType2, kVecSize>;
  constexpr int64_t kDimPerThread = kVecSize * 2 * (1 + kIsNeox);
  static_assert(kRopeDim == kDimPerThread * kWorkThreads);

  const auto& [
    q, k, cos_sin_cache_ptr, positions,
    q_stride_bytes, k_stride_bytes, head_stride_bytes,
    num_qo_heads, num_kv_heads, num_tokens,
    v_ptr, k_cache, v_cache, out_loc, v_stride_bytes, cache_stride_bytes,
    q_weight, k_weight, eps] = params;

  const auto num_blks = gridDim.x;
  constexpr auto kWorkersPerBlock = kBlockSize / kWorkThreads;
  const auto num_workers = num_blks * kWorkersPerBlock;
  const auto num_q_and_k_heads = num_qo_heads + num_kv_heads;
  const auto num_works = num_q_and_k_heads * num_tokens;
  const auto num_extra_works = num_kv_heads * num_tokens;  // v store works
  const auto start_worker_id = (blockIdx.x * kBlockSize + threadIdx.x) / kWorkThreads;
  const auto lane_id = threadIdx.x % kWorkThreads;
  const auto cos_cache_ptr = cos_sin_cache_ptr;
  const auto sin_cache_ptr = pointer::offset(cos_sin_cache_ptr, kCosSinStrideBytes / 2);

  auto idx = start_worker_id;

  PDLWaitPrimary<kUsePDL>();
  __builtin_assume(head_stride_bytes == kRopeDim * sizeof(DType));

  for (; idx < num_works; idx += num_workers) {
    const int64_t token_id = idx / num_q_and_k_heads;
    const int64_t head_id = idx % num_q_and_k_heads;
    const auto pos = static_cast<const IdType*>(positions)[token_id];
    const auto loc = static_cast<const IdType*>(out_loc)[token_id];
    const auto load_q = head_id < num_qo_heads;
    const auto input_ = load_q ? pointer::offset(q, token_id * q_stride_bytes)  //
                               : pointer::offset(k, token_id * k_stride_bytes);
    const auto input = pointer::offset(input_, head_id * head_stride_bytes);
    const auto weight = load_q ? q_weight : k_weight;
    const auto cos_ptr = pointer::offset(cos_cache_ptr, pos * kCosSinStrideBytes);
    const auto sin_ptr = pointer::offset(sin_cache_ptr, pos * kCosSinStrideBytes);
    if constexpr (kIsNeox) {
      using CacheStorage = AlignedVector<fp32x2_t, kVecSize>;
      const auto input_x = input;
      const auto input_y = pointer::offset(input, (kRopeDim / 2) * sizeof(DType));
      auto input_vec_x = load_as<InputStorage>(input_x, lane_id);
      auto input_vec_y = load_as<InputStorage>(input_y, lane_id);
      // --- QK RMSNorm (fold in over the same loaded head) ---
      // weight is [rope_dim]; this lane owns x-half positions [lane*..] and
      // y-half positions [rope_dim/2 + lane*..], laid out exactly like input.
      const auto w_x = load_as<InputStorage>(weight, lane_id);
      const auto w_y = load_as<InputStorage>(
          pointer::offset<DType>(weight, kRopeDim / 2), lane_id);
      float ssq = 0.0f;
#pragma unroll
      for (int64_t j = 0; j < kVecSize; ++j) {
        const auto xf = cast<fp32x2_t>(input_vec_x[j]);
        const auto yf = cast<fp32x2_t>(input_vec_y[j]);
        ssq += xf.x * xf.x + xf.y * xf.y + yf.x * yf.x + yf.y * yf.y;
      }
      ssq = warp::reduce_sum<kWorkThreads>(ssq);
      const float rms_rcp = math::rsqrt(ssq / kRopeDim + eps);
      // --- RoPE on the normalized head ---
      const auto cos_pair = load_as<CacheStorage>(cos_ptr, lane_id);
      const auto sin_pair = load_as<CacheStorage>(sin_ptr, lane_id);
#pragma unroll
      for (int64_t j = 0; j < kVecSize; ++j) {
        auto xf = cast<fp32x2_t>(input_vec_x[j]);
        auto yf = cast<fp32x2_t>(input_vec_y[j]);
        const auto wxf = cast<fp32x2_t>(w_x[j]);
        const auto wyf = cast<fp32x2_t>(w_y[j]);
        const auto x0 = xf.x * rms_rcp * wxf.x;
        const auto x1 = xf.y * rms_rcp * wxf.y;
        const auto y0 = yf.x * rms_rcp * wyf.x;
        const auto y1 = yf.y * rms_rcp * wyf.y;
        const auto [cos_0, cos_1] = cos_pair[j];
        const auto [sin_0, sin_1] = sin_pair[j];
        const auto out_x0 = x0 * cos_0 - y0 * sin_0;
        const auto out_y0 = x0 * sin_0 + y0 * cos_0;
        const auto out_x1 = x1 * cos_1 - y1 * sin_1;
        const auto out_y1 = x1 * sin_1 + y1 * cos_1;
        input_vec_x[j] = cast<DType2, fp32x2_t>({out_x0, out_x1});
        input_vec_y[j] = cast<DType2, fp32x2_t>({out_y0, out_y1});
      }
      store_as<InputStorage>(input, input_vec_x, lane_id);
      const auto input_y_out = pointer::offset(input, (kRopeDim / 2) * sizeof(DType));
      store_as<InputStorage>(input_y_out, input_vec_y, lane_id);
      if (!load_q) {
        const auto k_out = pointer::offset(k_cache, loc * cache_stride_bytes, head_id * head_stride_bytes);
        store_as<InputStorage>(k_out, input_vec_x, lane_id);
        const auto k_out_y = pointer::offset(k_out, (kRopeDim / 2) * sizeof(DType));
        store_as<InputStorage>(k_out_y, input_vec_y, lane_id);
      }
    } else {
      using CacheStorage = AlignedVector<float, kVecSize>;
      auto input_vec = load_as<InputStorage>(input, lane_id);
      const auto w_vec = load_as<InputStorage>(weight, lane_id);
      float ssq = 0.0f;
#pragma unroll
      for (int64_t j = 0; j < kVecSize; ++j) {
        const auto vf = cast<fp32x2_t>(input_vec[j]);
        ssq += vf.x * vf.x + vf.y * vf.y;
      }
      ssq = warp::reduce_sum<kWorkThreads>(ssq);
      const float rms_rcp = math::rsqrt(ssq / kRopeDim + eps);
      const auto cos_vec = load_as<CacheStorage>(cos_ptr, lane_id);
      const auto sin_vec = load_as<CacheStorage>(sin_ptr, lane_id);
#pragma unroll
      for (int64_t j = 0; j < kVecSize; ++j) {
        const auto vf = cast<fp32x2_t>(input_vec[j]);
        const auto wf = cast<fp32x2_t>(w_vec[j]);
        const auto x = vf.x * rms_rcp * wf.x;
        const auto y = vf.y * rms_rcp * wf.y;
        const auto cos = cos_vec[j];
        const auto sin = sin_vec[j];
        const auto out_x = x * cos - y * sin;
        const auto out_y = x * sin + y * cos;
        input_vec[j] = cast<DType2, fp32x2_t>({out_x, out_y});
      }
      store_as<InputStorage>(input, input_vec, lane_id);
      if (!load_q) {
        const auto k_out = pointer::offset(k_cache, loc * cache_stride_bytes, head_id * head_stride_bytes);
        store_as<InputStorage>(k_out, input_vec, lane_id);
      }
    }
  }

  __syncwarp();  // to avoid warp divergence
  idx -= num_works;
  for (; idx < num_extra_works; idx += num_workers) {
    using VStorage = AlignedVector<DType, kRopeDim / kWorkThreads>;
    const int64_t token_id = idx / num_kv_heads;
    const int64_t head_id = idx % num_kv_heads;
    const auto loc = static_cast<const IdType*>(out_loc)[token_id];
    const auto input = pointer::offset(v_ptr, token_id * v_stride_bytes, head_id * head_stride_bytes);
    const auto input_vec = load_as<VStorage>(input, lane_id);
    const auto output = pointer::offset(v_cache, loc * cache_stride_bytes, head_id * head_stride_bytes);
    store_as<VStorage>(output, input_vec, lane_id);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kIsNeox, int64_t kRopeDim, bool kUsePDL, typename DType>
struct FusedQKNormRopeStoreKernel {
  static constexpr uint32_t kDimPerThread = std::gcd(16 / sizeof(DType), kRopeDim);
  static constexpr uint32_t kWorkThreads = next_pow2(kRopeDim, kDimPerThread);
  static constexpr bool kSupportFused = kWorkThreads * kDimPerThread == kRopeDim;
  static_assert(kRopeDim % kDimPerThread == 0);
  static_assert(kBlockSize % kWorkThreads == 0);

  template <typename IdType>
  static constexpr auto _kernel =
      fused_qknorm_rope_store_kernel<kIsNeox, kRopeDim, kUsePDL, DType, IdType, kWorkThreads>;

  static auto get_num_sm(DLDevice device) {
    static const auto kNumSM = host::runtime::get_sm_count(device.device_id);
    return kNumSM;
  }

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      double eps) {
    if constexpr (kSupportFused) {
      return _run_impl(q, k, v, k_cache, v_cache, q_weight, k_weight,
                       cos_sin_cache, positions, out_loc, static_cast<float>(eps));
    } else {
      host::Panic("Fused qknorm+rope+store is not supported for rope_dim ", kRopeDim);
    }
  }

  static void _run_impl(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      float eps) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto D = SymbolicSize{"rope_dim"};
    auto R = SymbolicSize{"row_size"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dv = SymbolicSize{"v_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto Dc = SymbolicSize{"cache_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kRopeDim);
    device.set_options<kDLCUDA>();

    TensorMatcher({N, Q, D})  // q input
        .with_strides({Dq, Dd, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(q);
    TensorMatcher({N, K, D})  // k input
        .with_strides({Dk, Dd, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(k);
    TensorMatcher({N, K, D})  // v input
        .with_strides({Dv, Dd, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(v);
    TensorMatcher({D})  // q_weight, k_weight
        .with_dtype<DType>()
        .with_device(device)
        .verify(q_weight)
        .verify(k_weight);
    TensorMatcher({-1, D})  // cos_sin_cache
        .with_dtype<float>()
        .with_device(device)
        .verify(cos_sin_cache);
    TensorMatcher({N})  // positions, out_loc
        .with_dtype<int32_t, int64_t>(id_type)
        .with_device(device)
        .verify(positions)
        .verify(out_loc);
    TensorMatcher({-1, R})  // k_cache, v_cache
        .with_strides({Dc, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(k_cache)
        .verify(v_cache);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_kv_heads = static_cast<uint32_t>(K.unwrap());
    const auto q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    const auto k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    const auto head_stride = Dd.unwrap();
    const auto row_dim = R.unwrap();
    const auto head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));

    RuntimeCheck(kRopeDim == head_stride, "rope_dim ", kRopeDim, " should = head_stride ", head_stride);
    RuntimeCheck(num_kv_heads * kRopeDim == row_dim, "invalid kvcache");

    // NOTE: offset k / k_cache by -num_qo_heads*head_dim so head_id indexes both.
    const int64_t k_offset = static_cast<int64_t>(num_qo_heads) * head_stride_bytes;
    const auto v_stride_bytes = static_cast<int64_t>(Dv.unwrap() * sizeof(DType));
    const auto cache_stride_bytes = static_cast<int64_t>(Dc.unwrap() * sizeof(DType));
    const auto params = FusedQKNormRopeStoreParams{
        .q_ptr = q.data_ptr(),
        .k_ptr = pointer::offset(k.data_ptr(), -k_offset),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .q_stride_bytes = q_stride_bytes,
        .k_stride_bytes = k_stride_bytes,
        .head_stride_bytes = head_stride_bytes,
        .num_qo_heads = num_qo_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
        .v_ptr = v.data_ptr(),
        .k_cache = pointer::offset(k_cache.data_ptr(), -k_offset),
        .v_cache = v_cache.data_ptr(),
        .out_loc = out_loc.data_ptr(),
        .v_stride_bytes = v_stride_bytes,
        .cache_stride_bytes = cache_stride_bytes,
        .q_weight = q_weight.data_ptr(),
        .k_weight = k_weight.data_ptr(),
        .eps = eps,
    };

    const auto is_int32 = id_type.is_type<int32_t>();
    const auto kernel = is_int32 ? _kernel<int32_t> : _kernel<int64_t>;
    const uint32_t kNumSM = get_num_sm(device.unwrap());
    static const uint32_t kOccupancyTable[2] = {
        runtime::get_blocks_per_sm(_kernel<int32_t>, kBlockSize),
        runtime::get_blocks_per_sm(_kernel<int64_t>, kBlockSize),
    };
    const auto max_blocks = kOccupancyTable[is_int32 ? 0 : 1] * kNumSM;
    const auto num_total_works = (num_qo_heads + 2 * num_kv_heads) * num_tokens;
    const auto needed_blocks = div_ceil(num_total_works, (kBlockSize / kWorkThreads));
    const auto num_blocks = std::min(max_blocks, needed_blocks);
    LaunchKernel(num_blocks, kBlockSize, device.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace
