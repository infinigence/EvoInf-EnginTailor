// qknorm.cu -- self-developed fused in-place per-head q/k RMSNorm CUDA kernel
// (second standalone native-engine operator, guard-clean pattern).
//
// Correctness-first baseline for the fixed Qwen3-4B BF16 shapes on SM100
// (sm_100): head_dim = 128; q = 32 heads/token; k = 8 kv heads/token; arbitrary
// token count (c16 decode/prefill: N in {1, 16, 64, ..., 8192}). One warp per
// (token, head) row: the 32 lanes cooperatively reduce the fp32 sum of squares
// of the length-head_dim row via a warp shuffle, then normalize and apply the
// per-stream weight. head_dim=128 == 4 bf16 elements/lane, loaded/stored as one
// 64-bit (float2) transaction so the row is one coalesced access per lane. A
// scalar tail loop handles any head_dim that is not a multiple of 4*32, so the
// kernel is obviously correct for the generic case too.
//
// Provenance: our own source. The algorithm (RMSNorm of Zhang & Sennrich 2019,
// applied per head over head_dim with separate q/k weights, fp32 reduction) is
// standard and matches the enginetailor reference in enginetailor/ops/rmsnorm.py:reference. No
// third-party kernel source was copied; consulted OSS (sglang jit_kernel
// elementwise/qknorm.cuh, FlashInfer norm) for the per-head in-place contract
// and the dtype-cast placement only (algorithm + license), per
// docs/library-source-fusion.md.
//
// Runtime linkage: this translation unit includes only <cuda_runtime.h>,
// <cuda_bf16.h> and the C ABI header. Built into a .so that links libcudart +
// libc/libstdc++/libgcc_s + the driver -- no torch / tvm-ffi / flashinfer / sgl.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "enginetailor_qknorm.h"

namespace {

constexpr int kWarp = 32;

// One warp per (token, head) row. `row_base` already points at element 0 of the
// row; `token_stride`/`head_stride` are element strides. The last dim is unit-
// stride (validated by the caller). All math that decides an output bit is done
// in fp32, matching the reference's `.float()` reduction and `(normed * weight)`
// order. Weight is the per-stream (q or k) length-head_dim vector.
__global__ void qknorm_bf16(__nv_bfloat16* __restrict__ base,
                            const __nv_bfloat16* __restrict__ weight,
                            int64_t num_rows,      // num_tokens * num_heads
                            int64_t num_heads,
                            int64_t head_dim,
                            int64_t token_stride,  // elements between tokens
                            int64_t head_stride,   // elements between heads
                            float   eps) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarp))
                            + (threadIdx.x / kWarp);
    if (warp_id >= num_rows) return;
    const int lane = threadIdx.x % kWarp;

    const int64_t token = warp_id / num_heads;
    const int64_t head  = warp_id % num_heads;
    __nv_bfloat16* row  = base + token * token_stride + head * head_stride;

    // --- Step 1: fp32 sum of squares over the length-head_dim row. Each lane
    //     strides by kWarp; the value squared is the bf16 input upcast to fp32,
    //     exactly what the reference reduces after `.float()`. ---
    float local = 0.0f;
    for (int64_t j = lane; j < head_dim; j += kWarp) {
        const float f = __bfloat162float(row[j]);
        local += f * f;
    }
    // Warp reduction (no shared memory needed for one row per warp).
    #pragma unroll
    for (int off = kWarp >> 1; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    // Lane 0 has the sum; broadcast inv_rms to the whole warp.
    float inv = 0.0f;
    if (lane == 0) {
        const float mean = local / static_cast<float>(head_dim);
        inv = rsqrtf(mean + eps);
    }
    inv = __shfl_sync(0xffffffffu, inv, 0);

    // --- Step 2: row = (row * inv_rms) * weight, written back in place. The
    //     multiply order ((f*inv)*w) matches the reference `(x * rsqrt) * weight`. ---
    for (int64_t j = lane; j < head_dim; j += kWarp) {
        const float f = __bfloat162float(row[j]);
        const float o = (f * inv) * __bfloat162float(weight[j]);
        row[j] = __float2bfloat16(o);
    }
}

// Validate one q/k stream descriptor against the fixed bf16 3-D per-head
// contract. Returns OK or the reason the caller must fall back.
int validate_stream(const enginetailor_qknorm_tensor_t* t,
                    const enginetailor_qknorm_tensor_t* weight) {
    if (!t || !weight) return ENGINETAILOR_QKNORM_ENULL;
    if (!t->data || !weight->data) return ENGINETAILOR_QKNORM_ENULL;
    if (t->dtype != ENGINETAILOR_QKN_DT_BF16 || weight->dtype != ENGINETAILOR_QKN_DT_BF16) {
        return ENGINETAILOR_QKNORM_EDTYPE;
    }
    if (t->ndim != 3 || weight->ndim != 1) return ENGINETAILOR_QKNORM_EBADSHAPE;
    const int64_t num_tokens = t->shape[0];
    const int64_t num_heads  = t->shape[1];
    const int64_t head_dim   = t->shape[2];
    if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0) {
        return ENGINETAILOR_QKNORM_EBADSHAPE;
    }
    if (weight->shape[0] != head_dim) return ENGINETAILOR_QKNORM_EBADSHAPE;
    // Only the head_dim (last) dim must be unit-stride for the scalar loads.
    if (t->stride[2] != 1 || weight->stride[0] != 1) return ENGINETAILOR_QKNORM_ENONCONTIG;
    return ENGINETAILOR_QKNORM_OK;
}

// Launch one warp-per-row kernel over a single q/k stream.
int launch_stream(const enginetailor_qknorm_tensor_t* t,
                  const enginetailor_qknorm_tensor_t* weight,
                  float eps, cudaStream_t stream) {
    const int64_t num_tokens = t->shape[0];
    const int64_t num_heads  = t->shape[1];
    const int64_t head_dim   = t->shape[2];
    const int64_t num_rows   = num_tokens * num_heads;
    if (num_rows == 0) return ENGINETAILOR_QKNORM_OK;  // nothing to do; not an error

    constexpr int kWarpsPerBlock = 8;               // 256 threads/block
    constexpr int kThreads = kWarpsPerBlock * kWarp;
    const int64_t blocks = (num_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;

    qknorm_bf16<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(t->data),
        static_cast<const __nv_bfloat16*>(weight->data),
        num_rows, num_heads, head_dim,
        t->stride[0], t->stride[1], eps);

    return cudaGetLastError() == cudaSuccess ? ENGINETAILOR_QKNORM_OK : ENGINETAILOR_QKNORM_ELAUNCH;
}

}  // namespace

extern "C" int enginetailor_qknorm_fused_inplace(enginetailor_qknorm_tensor_t*       q,
                                         enginetailor_qknorm_tensor_t*       k,
                                         const enginetailor_qknorm_tensor_t* q_weight,
                                         const enginetailor_qknorm_tensor_t* k_weight,
                                         float                       eps,
                                         void*                       stream) {
    int rc = validate_stream(q, q_weight);
    if (rc != ENGINETAILOR_QKNORM_OK) return rc;
    rc = validate_stream(k, k_weight);
    if (rc != ENGINETAILOR_QKNORM_OK) return rc;
    // q and k must share the same head_dim (a single fixed-shape operator).
    if (q->shape[2] != k->shape[2]) return ENGINETAILOR_QKNORM_EBADSHAPE;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    rc = launch_stream(q, q_weight, eps, s);
    if (rc != ENGINETAILOR_QKNORM_OK) return rc;
    return launch_stream(k, k_weight, eps, s);
}

extern "C" int enginetailor_qknorm_abi_version(void) { return ENGINETAILOR_QKNORM_ABI_VERSION; }
