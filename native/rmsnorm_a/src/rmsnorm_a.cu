// rmsnorm_a.cu -- self-developed fused add-RMSNorm CUDA kernel (candidate A).
//
// Correctness-first baseline for the fixed Qwen3-4B BF16 shapes on SM100 (sm_100):
// hidden = 2560, arbitrary token count (c16 decode/prefill: N in {1, 16, 64, B*T}).
// One CUDA block per token row; the block reduces the sum of squares in fp32 via a
// shared-memory tree, then normalizes and applies the weight. Deliberately plain
// so it is obviously correct against the fp32 reference oracle; optimization is the
// job of candidate B, not of A.
//
// Provenance: our own source. The algorithm (residual-add folded into an fp32-
// reduction RMSNorm, in-place) is the standard RMSNorm of Zhang & Sennrich 2019
// and matches the enginetailor reference in enginetailor/ops/rmsnorm.py:add_reference. No third-
// party kernel source was copied; consulted OSS (FlashInfer norm, sglang
// jit_kernel elementwise/fused_add_rmsnorm.cuh) for the in-place contract and the
// dtype-cast placement only (algorithm + license), per docs/library-source-fusion.md.
//
// Runtime linkage: this translation unit includes only <cuda_runtime.h>,
// <cuda_bf16.h> and the C ABI header. Built into a .so that links libcudart +
// libc/libstdc++/libgcc_s + the driver -- no torch / tvm-ffi / flashinfer / sglang.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "enginetailor_rmsnorm_a.h"

namespace {

constexpr int kBlock = 256;  // threads/row; 2560 = 10 * 256, and the strided loop
                             // handles any cols anyway.

// One block per token row. `in_row_stride` / `res_row_stride` are element strides
// between consecutive rows (== cols for a contiguous tensor). Columns are unit-
// stride (validated by the caller). All math that decides an output bit is done in
// fp32, matching the reference's `.float()` reduction and `(normed * weight)` order.
__global__ void fused_add_rmsnorm_bf16(__nv_bfloat16* __restrict__ input,
                                       __nv_bfloat16* __restrict__ residual,
                                       const __nv_bfloat16* __restrict__ weight,
                                       int64_t rows,
                                       int64_t cols,
                                       int64_t in_row_stride,
                                       int64_t res_row_stride,
                                       float   eps) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    __nv_bfloat16*       in_row  = input    + row * in_row_stride;
    __nv_bfloat16*       res_row = residual + row * res_row_stride;

    // --- Step 1: residual += input (bf16 round-to-nearest-even, bit-exact to a
    //     torch bf16 add), accumulating the fp32 sum of squares of the NEW,
    //     bf16-rounded residual (exactly the value the fp32 reference reduces). ---
    float local = 0.0f;
    for (int64_t j = threadIdx.x; j < cols; j += kBlock) {
        const float a  = __bfloat162float(res_row[j]) + __bfloat162float(in_row[j]);
        const __nv_bfloat16 ab = __float2bfloat16(a);  // round-to-nearest-even
        res_row[j] = ab;                               // new residual stream
        const float f = __bfloat162float(ab);
        local += f * f;
    }

    // --- Block reduction of `local` into smem[0] (fp32 shared-memory tree). ---
    __shared__ float smem[kBlock];
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int s = kBlock >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }

    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        const float mean = smem[0] / static_cast<float>(cols);
        inv_rms = rsqrtf(mean + eps);
    }
    __syncthreads();
    const float inv = inv_rms;

    // --- Step 2: input = (residual * inv_rms) * weight, written back to `input`.
    //     Multiply order ((f*inv)*w) matches the reference `(x * rsqrt) * weight`. ---
    for (int64_t j = threadIdx.x; j < cols; j += kBlock) {
        const float f = __bfloat162float(res_row[j]);
        const float o = (f * inv) * __bfloat162float(weight[j]);
        in_row[j] = __float2bfloat16(o);
    }
}

// Shared validation for the bf16 2-D in-place contract. Returns OK or the reason
// the caller must fall back.
int validate(const enginetailor_tensor_t* input,
             const enginetailor_tensor_t* residual,
             const enginetailor_tensor_t* weight) {
    if (!input || !residual || !weight) return ENGINETAILOR_RMSNORM_ENULL;
    if (!input->data || !residual->data || !weight->data) return ENGINETAILOR_RMSNORM_ENULL;
    if (input->dtype != ENGINETAILOR_DT_BF16 || residual->dtype != ENGINETAILOR_DT_BF16 ||
        weight->dtype != ENGINETAILOR_DT_BF16) {
        return ENGINETAILOR_RMSNORM_EDTYPE;
    }
    if (input->ndim != 2 || residual->ndim != 2) return ENGINETAILOR_RMSNORM_EBADSHAPE;
    const int64_t rows = input->shape[0];
    const int64_t cols = input->shape[1];
    if (cols <= 0 || rows < 0) return ENGINETAILOR_RMSNORM_EBADSHAPE;
    if (residual->shape[0] != rows || residual->shape[1] != cols) {
        return ENGINETAILOR_RMSNORM_EBADSHAPE;
    }
    if (weight->shape[0] != cols) return ENGINETAILOR_RMSNORM_EBADSHAPE;
    // Rows may be strided; columns must be unit-stride for the scalar loads.
    if (input->stride[1] != 1 || residual->stride[1] != 1 || weight->stride[0] != 1) {
        return ENGINETAILOR_RMSNORM_ENONCONTIG;
    }
    return ENGINETAILOR_RMSNORM_OK;
}

}  // namespace

extern "C" int enginetailor_rmsnorm_a_fused_add(enginetailor_tensor_t*       input,
                                        enginetailor_tensor_t*       residual,
                                        const enginetailor_tensor_t* weight,
                                        float                eps,
                                        void*                stream) {
    const int rc = validate(input, residual, weight);
    if (rc != ENGINETAILOR_RMSNORM_OK) return rc;

    const int64_t rows = input->shape[0];
    const int64_t cols = input->shape[1];
    if (rows == 0) return ENGINETAILOR_RMSNORM_OK;  // nothing to do; not an error

    const dim3 grid(static_cast<unsigned int>(rows));
    const dim3 block(kBlock);
    fused_add_rmsnorm_bf16<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(input->data),
        static_cast<__nv_bfloat16*>(residual->data),
        static_cast<const __nv_bfloat16*>(weight->data),
        rows, cols, input->stride[0], residual->stride[0], eps);

    return cudaGetLastError() == cudaSuccess ? ENGINETAILOR_RMSNORM_OK : ENGINETAILOR_RMSNORM_ELAUNCH;
}

extern "C" int enginetailor_rmsnorm_a_abi_version(void) { return ENGINETAILOR_RMSNORM_A_ABI_VERSION; }
