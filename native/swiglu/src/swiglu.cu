// swiglu.cu -- self-developed SwiGLU activation CUDA kernel (FINAL / 12-of-12
// native-engine campaign op, guard-clean pattern). Computes the decode-MLP
// activation h = silu(gate) * up over the half-split gate_up tensor.
//
//   gate = gate_up[:, :inter], up = gate_up[:, inter:], out = (n_rows, inter):
//     out[r, j] = bf16( (g * sigmoid(g)) * u ),  g = fp32(gate[r,j]), u = fp32(up[r,j])
//   silu/sigmoid are accumulated in FP32 with a SINGLE final round to bf16 (an
//   honest fp32-accumulated reference; correctness is oracle-judged within a
//   stated bf16 tolerance, NOT bit-exact vs FlashInfer/SGL -- an independent
//   kernel has its own transcendental/rounding path).
//
// Memory-bound bf16 elementwise op (recipe native-elementwise-256bit-
// vectorization lists silu-mul explicitly): the game is L1 request count. Each
// thread moves ONE 128-bit vector (uint4 == 8 bf16) from the gate region, one
// from the up region, and stores one to out -- 8 elements/thread, coalesced
// LDG.128/STG.128. inter % 8 == 0 (host-enforced) so there is no ragged tail.
// A 2-D grid (blockIdx.y == row) avoids a per-thread divide; blockIdx.x*blockDim
// walks the inter/8 vectors of that row.
//
// Fixed Qwen3-4B BF16 shapes on SM100 (sm_100): gate_up (N, 2*9728), out
// (N, 9728); N is the batched token count (decode B in {1,16,64}; static-batched
// N up to a few thousand). The kernel is width-agnostic for any inter that is a
// multiple of 8; other shapes fall back at the host adapter.
//
// Provenance: our own source. silu(gate)*up is standard; the concat [gate|up]
// half-split layout matches enginetailor/backends/mlp.py:torch_swiglu and the model.py
// oracle F.silu(gate)*up. Consulted OSS (flashinfer activation silu_and_mul,
// sgl_kernel silu_and_mul) for the vec-8 activation SEMANTICS and license only
// (algorithm, not source), per docs/library-source-fusion.md.
//
// Runtime linkage: this translation unit includes only <cuda_runtime.h>,
// <cuda_bf16.h>, and the C ABI header. Built into a .so that links libcudart +
// libc/libstdc++/libgcc_s + the driver -- no torch / tvm-ffi / flashinfer / sgl.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "enginetailor_swiglu.h"

namespace {

// silu(x) = x * sigmoid(x) = x / (1 + exp(-x)), evaluated in fp32. expf (not the
// fast __expf) keeps the reference-faithful precision; the op is memory-bound so
// the transcendental cost is hidden behind the loads.
__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

// 128-bit vector view: load/store the .raw as one uint4 object, process the four
// bf16x2 pairs via the union alias .h2[k] inline (recipe: an aligned union kept
// in registers is what makes ptxas emit the wide LDG/STG, not a bf16x2 array).
union V128 {
    uint4 raw;
    __nv_bfloat162 h2[4];
};

// One SwiGLU activation over an 8-wide vector per thread. gate_up row base is
// `in_row_stride` elements apart; gate at column c, up at column inter + c.
__global__ void swiglu_bf16_kernel(
        const __nv_bfloat16* __restrict__ gate_up,
        __nv_bfloat16* __restrict__ out,
        int64_t n_rows, int64_t inter,
        int64_t in_row_stride, int64_t out_row_stride,
        int64_t vecs_per_row) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) return;
    const int64_t vec = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec >= vecs_per_row) return;

    const int64_t col = vec * 8;                       // first of 8 bf16 lanes
    const __nv_bfloat16* grow = gate_up + row * in_row_stride;
    const __nv_bfloat16* gptr = grow + col;            // gate lane base
    const __nv_bfloat16* uptr = grow + inter + col;    // up lane base
    __nv_bfloat16* optr = out + row * out_row_stride + col;

    V128 g, u, o;
    g.raw = *reinterpret_cast<const uint4*>(gptr);
    u.raw = *reinterpret_cast<const uint4*>(uptr);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g.h2[k]);
        const float2 uf = __bfloat1622float2(u.h2[k]);
        const float o0 = siluf(gf.x) * uf.x;
        const float o1 = siluf(gf.y) * uf.y;
        o.h2[k] = __float22bfloat162_rn(make_float2(o0, o1));
    }
    *reinterpret_cast<uint4*>(optr) = o.raw;
}

int validate(const enginetailor_swiglu_desc_t* d) {
    if (!d) return ENGINETAILOR_SWIGLU_ENULL;
    if (!d->gate_up || !d->out) return ENGINETAILOR_SWIGLU_ENULL;
    if (d->dtype != ENGINETAILOR_SWIGLU_DT_BF16) return ENGINETAILOR_SWIGLU_EDTYPE;
    if (d->n_rows < 0 || d->inter <= 0) return ENGINETAILOR_SWIGLU_EBADSHAPE;
    // The 128-bit vector path needs inter and both row strides to be multiples of
    // 8 elements (16-byte aligned rows); anything else falls back at the host.
    if ((d->inter & 0x7) != 0) return ENGINETAILOR_SWIGLU_EBADSHAPE;
    if ((d->in_row_stride & 0x7) != 0) return ENGINETAILOR_SWIGLU_EBADSHAPE;
    if ((d->out_row_stride & 0x7) != 0) return ENGINETAILOR_SWIGLU_EBADSHAPE;
    return ENGINETAILOR_SWIGLU_OK;
}

}  // namespace

extern "C" int enginetailor_swiglu_forward(const enginetailor_swiglu_desc_t* d, void* stream) {
    const int rc = validate(d);
    if (rc != ENGINETAILOR_SWIGLU_OK) return rc;
    if (d->n_rows == 0) return ENGINETAILOR_SWIGLU_OK;  // nothing to do; not an error

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int64_t vecs_per_row = d->inter / 8;

    constexpr int kThreads = 256;
    const unsigned int blocks_x =
        static_cast<unsigned int>((vecs_per_row + kThreads - 1) / kThreads);
    const dim3 grid(blocks_x, static_cast<unsigned int>(d->n_rows), 1);

    swiglu_bf16_kernel<<<grid, kThreads, 0, s>>>(
        static_cast<const __nv_bfloat16*>(d->gate_up),
        static_cast<__nv_bfloat16*>(d->out),
        d->n_rows, d->inter,
        d->in_row_stride, d->out_row_stride, vecs_per_row);
    if (cudaGetLastError() != cudaSuccess) return ENGINETAILOR_SWIGLU_ELAUNCH;

    return ENGINETAILOR_SWIGLU_OK;
}

extern "C" int enginetailor_swiglu_abi_version(void) { return ENGINETAILOR_SWIGLU_ABI_VERSION; }
