// kvstore.cu -- self-developed KV store_cache (scatter) CUDA kernel (FOURTH /
// LAST standalone native-engine seam operator, guard-clean pattern).
//
// Pure scatter, no math: for each source row t, copy row_bytes bytes from k[t]
// into k_cache[indices[t]] and from v[t] into v_cache[indices[t]]. Every cache
// row whose slot id is not addressed is left untouched, so the write is
// BITWISE-exact (a byte-for-byte copy of the source rows), NOT a tolerance.
//
// Fixed Qwen3-4B BF16 shapes on SM100 (sm_100): the c16 store_cache seam passes
// k/v as (N, kv_size) with kv_size = num_kv_heads*head_dim = 8*128 = 1024 bf16
// (row_bytes = 2048), k_cache/v_cache as (num_slots, kv_size). N is the batched
// count (decode B in {1,16,64}; batched-prefill N = B*T up to a few thousand).
// The kernel is written width-agnostic (byte copy) so it also serves any
// row_bytes that is a multiple of 4.
//
// Mapping: ONE kernel, warp-cooperative. total warps = batch_size * num_split;
// warp w handles (item = w / num_split, split = w % num_split), copying the
// split-th contiguous chunk (chunk_bytes = row_bytes / num_split) of both the k
// and v rows. Inside a chunk the 32 lanes copy in a coalesced, best-aligned
// vector width (16B uint4 -> 8B uint2 -> 4B uint -> 1B), chosen at runtime from
// the source/dest pointer alignment and the residual byte count. `num_split` is
// a pure performance knob; it never changes which bytes are written.
//
// Provenance: our own source. The algorithm (a gather/scatter memcpy of fixed
// rows into an index-addressed cache) is standard and matches the enginetailor seam
// sgl_jit_ops.store_cache / the SGL jit_kernel elementwise/kvcache.cuh
// `StoreKVCacheKernel`. No third-party kernel source was copied; consulted OSS
// (sglang jit_kernel elementwise/kvcache.cuh) for the coalesced warp-copy split
// SEMANTICS and the always-on OOB-slot assert only (algorithm + license), per
// docs/library-source-fusion.md.
//
// Runtime linkage: this translation unit includes only <cuda_runtime.h> and the
// C ABI header. Built into a .so that links libcudart + libc/libstdc++/libgcc_s
// + the driver -- no torch / tvm-ffi / flashinfer / sgl.

#include <cuda_runtime.h>

#include <cassert>
#include <cstdint>

#include "enginetailor_kvstore.h"

namespace {

constexpr int kWarp = 32;

// Fetch indices[t] regardless of the caller's index width.
__device__ __forceinline__ int64_t load_index(const void* base, int64_t t,
                                               int64_t stride, int is_i32) {
    return is_i32
        ? static_cast<int64_t>(static_cast<const int32_t*>(base)[t * stride])
        : static_cast<const int64_t*>(base)[t * stride];
}

// Coalesced copy of `n` bytes from src to dst by the 32 lanes of one warp, using
// the widest aligned vector each region allows. `off` is the byte offset both
// pointers already share (so alignment of src+off and dst+off decides the width).
__device__ __forceinline__ void warp_copy_bytes(char* __restrict__ dst,
                                                 const char* __restrict__ src,
                                                 int64_t n, int lane) {
    int64_t i = 0;
    const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
    const uintptr_t da = reinterpret_cast<uintptr_t>(dst);

    // 16-byte (uint4) path -- the common case for the fixed 2048-byte rows.
    if (((sa | da) & 0xF) == 0) {
        const int64_t n16 = n & ~static_cast<int64_t>(0xF);
        for (int64_t b = lane * 16; b < n16; b += kWarp * 16) {
            *reinterpret_cast<uint4*>(dst + b) =
                *reinterpret_cast<const uint4*>(src + b);
        }
        i = n16;
    } else if (((sa | da) & 0x3) == 0) {
        // 4-byte (uint) path for rows only 4-byte aligned.
        const int64_t n4 = n & ~static_cast<int64_t>(0x3);
        for (int64_t b = lane * 4; b < n4; b += kWarp * 4) {
            *reinterpret_cast<uint32_t*>(dst + b) =
                *reinterpret_cast<const uint32_t*>(src + b);
        }
        i = n4;
    }
    // Byte epilogue (also the whole copy for unaligned rows).
    for (int64_t b = i + lane; b < n; b += kWarp) {
        dst[b] = src[b];
    }
}

__global__ void store_kvcache_kernel(
        const char* __restrict__ k, const char* __restrict__ v,
        char* __restrict__ k_cache, char* __restrict__ v_cache,
        const void* __restrict__ indices,
        int is_i32,
        int64_t batch_size, int64_t num_split,
        int64_t row_bytes,
        int64_t k_row_stride, int64_t v_row_stride, int64_t cache_row_stride,
        int64_t indices_stride, int64_t size_limit) {
    const int64_t warp_id =
        (static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarp)) +
        (threadIdx.x / kWarp);
    const int64_t total_warps = batch_size * num_split;
    if (warp_id >= total_warps) return;

    const int lane = threadIdx.x % kWarp;
    const int64_t item  = warp_id / num_split;
    const int64_t split = warp_id % num_split;

    const int64_t idx = load_index(indices, item, indices_stride, is_i32);
    // A stale / OOB slot id would cause an illegal store below; fail fast at the
    // culprit (mirrors the SGL kvcache kernel's always-on assert).
    assert(idx >= 0 && idx < size_limit);

    // Even chunking: chunk_bytes = row_bytes / num_split (the host guarantees
    // row_bytes % num_split == 0), each warp owns [split*chunk, split*chunk+chunk).
    const int64_t chunk = row_bytes / num_split;
    const int64_t off   = split * chunk;

    warp_copy_bytes(k_cache + idx * cache_row_stride + off,
                    k + item * k_row_stride + off, chunk, lane);
    warp_copy_bytes(v_cache + idx * cache_row_stride + off,
                    v + item * v_row_stride + off, chunk, lane);
}

int validate(const enginetailor_kvstore_desc_t* d) {
    if (!d) return ENGINETAILOR_KV_ENULL;
    if (!d->k || !d->v || !d->k_cache || !d->v_cache || !d->indices) {
        return ENGINETAILOR_KV_ENULL;
    }
    if (d->idtype != ENGINETAILOR_KV_ID_I32 && d->idtype != ENGINETAILOR_KV_ID_I64) {
        return ENGINETAILOR_KV_EDTYPE;
    }
    if (d->batch_size < 0 || d->row_bytes <= 0 || (d->row_bytes & 0x3)) {
        return ENGINETAILOR_KV_EBADSHAPE;  // need a positive, 4-byte-multiple row width
    }
    return ENGINETAILOR_KV_OK;
}

}  // namespace

extern "C" int enginetailor_kvstore_store(const enginetailor_kvstore_desc_t* d, void* stream) {
    const int rc = validate(d);
    if (rc != ENGINETAILOR_KV_OK) return rc;
    if (d->batch_size == 0) return ENGINETAILOR_KV_OK;  // nothing to do; not an error

    // Resolve the warps-per-row split: honor the caller's hint when it evenly
    // divides row_bytes, else fall back to 1 (any positive split is correct;
    // this only affects how the copy is parallelized).
    int64_t num_split = d->num_split;
    if (num_split <= 0 || (d->row_bytes % num_split) != 0) num_split = 1;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int is_i32 = (d->idtype == ENGINETAILOR_KV_ID_I32) ? 1 : 0;

    constexpr int kWarpsPerBlock = 8;                 // 256 threads/block
    constexpr int kThreads = kWarpsPerBlock * kWarp;
    const int64_t total_warps = d->batch_size * num_split;
    const int64_t blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;

    store_kvcache_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, s>>>(
        static_cast<const char*>(d->k),
        static_cast<const char*>(d->v),
        static_cast<char*>(d->k_cache),
        static_cast<char*>(d->v_cache),
        d->indices, is_i32,
        d->batch_size, num_split, d->row_bytes,
        d->k_row_stride_bytes, d->v_row_stride_bytes, d->cache_row_stride_bytes,
        d->indices_stride, d->size_limit);
    if (cudaGetLastError() != cudaSuccess) return ENGINETAILOR_KV_ELAUNCH;

    return ENGINETAILOR_KV_OK;
}

extern "C" int enginetailor_kvstore_abi_version(void) { return ENGINETAILOR_KVSTORE_ABI_VERSION; }
