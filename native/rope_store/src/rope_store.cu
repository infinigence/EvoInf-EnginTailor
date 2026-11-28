// rope_store.cu -- self-developed fused NeoX RoPE + KV-store CUDA kernel (THIRD
// standalone native-engine operator, guard-clean pattern).
//
// Correctness-first baseline for the fixed Qwen3-4B BF16 shapes on SM100 (sm_100):
// rope_dim = head_dim = 128 (NeoX / rotate_half, interleave=False); q = 32
// heads/token; k = v = 8 kv heads/token; theta baked into the caller's
// cos_sin_cache (theta=1e6). Arbitrary token count (c16 batched-prefill: N = B*T).
//
// Mapping: TWO small kernels, each obviously correct.
//   1. rope_qk_kernel  -- one warp per (token, head) over all q+k heads. The 32
//      lanes cooperatively cover the rope_dim/2 = 64 NeoX pairs (2 pairs/lane).
//      Each pair (j, j+64) reads cos_sin_cache[pos] and writes the rotated value
//      back in place; for a k head it ALSO writes the identical rounded bf16 into
//      k_cache[out_loc], head-offset by kv_head*rope_dim (bitwise copy).
//   2. v_store_kernel  -- one warp per (token, kv_head): a straight bf16 copy of
//      the (unrotated) v row into v_cache[out_loc] (bitwise copy).
// All rotate math that decides an output bit is done in fp32 (bf16 input upcast,
// fp32 cos/sin cache), matching the reference's `.float()` rotate and the
// (x*cos - y*sin) / (x*sin + y*cos) order. The KV-store paths copy the bytes this
// kernel itself rounded, so the cache write is BITWISE-exact vs the in-place q/k.
//
// Provenance: our own source. The algorithm (RoPE of Su et al. 2021, NeoX
// rotate_half form; KV-cache scatter) is standard and matches the enginetailor reference
// enginetailor/ops/rope.py:qk_reference. No third-party kernel source was copied; consulted
// OSS (sglang jit_kernel elementwise/rope.cuh) for the cos_sin_cache row layout,
// the -k_offset host trick's SEMANTICS, and the fp32-rotate placement only
// (algorithm + license), per docs/library-source-fusion.md.
//
// Runtime linkage: this translation unit includes only <cuda_runtime.h>,
// <cuda_bf16.h> and the C ABI header. Built into a .so that links libcudart +
// libc/libstdc++/libgcc_s + the driver -- no torch / tvm-ffi / flashinfer / sgl.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "enginetailor_rope_store.h"

namespace {

constexpr int kWarp = 32;

// Fetch positions[t] / out_loc[t] regardless of the caller's index width.
__device__ __forceinline__ int64_t load_index(const void* base, int64_t t,
                                               int is_i32) {
    return is_i32 ? static_cast<int64_t>(static_cast<const int32_t*>(base)[t])
                  : static_cast<const int64_t*>(base)[t];
}

// One warp per (token, head) over the concatenated q(0..num_qo) then
// k(num_qo..num_qo+num_kv) head axis. head_dim == rope_dim; half = rope_dim/2.
__global__ void rope_qk_kernel(__nv_bfloat16* __restrict__ q,
                               __nv_bfloat16* __restrict__ k,
                               __nv_bfloat16* __restrict__ k_cache,
                               const float* __restrict__ cos_sin_cache,
                               const void* __restrict__ positions,
                               const void* __restrict__ out_loc,
                               int is_i32,
                               int64_t num_tokens,
                               int64_t num_qo_heads,
                               int64_t num_kv_heads,
                               int64_t rope_dim,
                               int64_t q_token_stride, int64_t q_head_stride,
                               int64_t k_token_stride, int64_t k_head_stride,
                               int64_t cache_row_stride,
                               int64_t cos_sin_row_stride) {
    const int64_t num_heads = num_qo_heads + num_kv_heads;
    const int64_t num_rows  = num_tokens * num_heads;
    const int64_t warp_id =
        (static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarp)) + (threadIdx.x / kWarp);
    if (warp_id >= num_rows) return;
    const int lane = threadIdx.x % kWarp;
    const int64_t half = rope_dim >> 1;

    const int64_t token = warp_id / num_heads;
    const int64_t head  = warp_id % num_heads;
    const bool    is_q  = head < num_qo_heads;

    // Row base for the input tensor (q or k).
    __nv_bfloat16* row;
    if (is_q) {
        row = q + token * q_token_stride + head * q_head_stride;
    } else {
        const int64_t kv_head = head - num_qo_heads;
        row = k + token * k_token_stride + kv_head * k_head_stride;
    }

    const int64_t pos = load_index(positions, token, is_i32);
    const float* cos_row = cos_sin_cache + pos * cos_sin_row_stride;
    const float* sin_row = cos_row + half;

    // Destination cache row for a k head (bitwise copy of the rotated k).
    __nv_bfloat16* kc = nullptr;
    if (!is_q) {
        const int64_t kv_head = head - num_qo_heads;
        const int64_t loc = load_index(out_loc, token, is_i32);
        kc = k_cache + loc * cache_row_stride + kv_head * rope_dim;
    }

    // Each lane handles NeoX pairs j = lane, lane+kWarp, ... over [0, half).
    for (int64_t j = lane; j < half; j += kWarp) {
        const float x = __bfloat162float(row[j]);
        const float y = __bfloat162float(row[j + half]);
        const float c = cos_row[j];
        const float s = sin_row[j];
        const __nv_bfloat16 out_x = __float2bfloat16(x * c - y * s);
        const __nv_bfloat16 out_y = __float2bfloat16(x * s + y * c);
        row[j]        = out_x;
        row[j + half] = out_y;
        if (kc) {
            kc[j]        = out_x;   // identical rounded bf16 -> bitwise-exact
            kc[j + half] = out_y;
        }
    }
}

// One warp per (token, kv_head): straight bf16 copy of v -> v_cache[out_loc].
__global__ void v_store_kernel(const __nv_bfloat16* __restrict__ v,
                               __nv_bfloat16* __restrict__ v_cache,
                               const void* __restrict__ out_loc,
                               int is_i32,
                               int64_t num_tokens,
                               int64_t num_kv_heads,
                               int64_t rope_dim,
                               int64_t v_token_stride, int64_t v_head_stride,
                               int64_t cache_row_stride) {
    const int64_t num_rows = num_tokens * num_kv_heads;
    const int64_t warp_id =
        (static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarp)) + (threadIdx.x / kWarp);
    if (warp_id >= num_rows) return;
    const int lane = threadIdx.x % kWarp;

    const int64_t token   = warp_id / num_kv_heads;
    const int64_t kv_head = warp_id % num_kv_heads;
    const __nv_bfloat16* src = v + token * v_token_stride + kv_head * v_head_stride;

    const int64_t loc = load_index(out_loc, token, is_i32);
    __nv_bfloat16* dst = v_cache + loc * cache_row_stride + kv_head * rope_dim;

    for (int64_t d = lane; d < rope_dim; d += kWarp) {
        dst[d] = src[d];   // bitwise copy
    }
}

int validate(const enginetailor_rope_store_desc_t* d) {
    if (!d) return ENGINETAILOR_RS_ENULL;
    if (!d->q || !d->k || !d->v || !d->k_cache || !d->v_cache
        || !d->cos_sin_cache || !d->positions || !d->out_loc) {
        return ENGINETAILOR_RS_ENULL;
    }
    if (d->dtype != ENGINETAILOR_RS_DT_BF16) return ENGINETAILOR_RS_EDTYPE;
    if (d->idtype != ENGINETAILOR_RS_ID_I32 && d->idtype != ENGINETAILOR_RS_ID_I64) return ENGINETAILOR_RS_EDTYPE;
    if (!d->is_neox) return ENGINETAILOR_RS_EUNSUP;                    // NeoX only
    if (d->rope_dim <= 0 || (d->rope_dim & 1)) return ENGINETAILOR_RS_EBADSHAPE;  // need even
    if (d->num_tokens < 0 || d->num_qo_heads <= 0 || d->num_kv_heads <= 0) {
        return ENGINETAILOR_RS_EBADSHAPE;
    }
    return ENGINETAILOR_RS_OK;
}

}  // namespace

extern "C" int enginetailor_rope_store(const enginetailor_rope_store_desc_t* d, void* stream) {
    const int rc = validate(d);
    if (rc != ENGINETAILOR_RS_OK) return rc;
    if (d->num_tokens == 0) return ENGINETAILOR_RS_OK;  // nothing to do; not an error

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int is_i32 = (d->idtype == ENGINETAILOR_RS_ID_I32) ? 1 : 0;

    constexpr int kWarpsPerBlock = 8;                 // 256 threads/block
    constexpr int kThreads = kWarpsPerBlock * kWarp;

    // --- Kernel 1: rope on q+k in place, scatter rotated k to k_cache ---
    {
        const int64_t rows = d->num_tokens * (d->num_qo_heads + d->num_kv_heads);
        const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        rope_qk_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, s>>>(
            static_cast<__nv_bfloat16*>(d->q),
            static_cast<__nv_bfloat16*>(d->k),
            static_cast<__nv_bfloat16*>(d->k_cache),
            static_cast<const float*>(d->cos_sin_cache),
            d->positions, d->out_loc, is_i32,
            d->num_tokens, d->num_qo_heads, d->num_kv_heads, d->rope_dim,
            d->q_token_stride, d->q_head_stride,
            d->k_token_stride, d->k_head_stride,
            d->cache_row_stride, d->cos_sin_row_stride);
        if (cudaGetLastError() != cudaSuccess) return ENGINETAILOR_RS_ELAUNCH;
    }

    // --- Kernel 2: v (unrotated) -> v_cache ---
    {
        const int64_t rows = d->num_tokens * d->num_kv_heads;
        const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        v_store_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(d->v),
            static_cast<__nv_bfloat16*>(d->v_cache),
            d->out_loc, is_i32,
            d->num_tokens, d->num_kv_heads, d->rope_dim,
            d->v_token_stride, d->v_head_stride, d->cache_row_stride);
        if (cudaGetLastError() != cudaSuccess) return ENGINETAILOR_RS_ELAUNCH;
    }

    return ENGINETAILOR_RS_OK;
}

extern "C" int enginetailor_rope_store_abi_version(void) { return ENGINETAILOR_ROPE_STORE_ABI_VERSION; }
