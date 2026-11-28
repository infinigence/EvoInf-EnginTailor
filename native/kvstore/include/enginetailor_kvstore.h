/* enginetailor_kvstore.h -- stable C ABI for the standalone KV store_cache scatter
 * operator (FOURTH / LAST native-engine standalone seam operator, guard-clean
 * pattern). Completes standalone coverage of the four floor seam ops
 * (rmsnorm A/B, per-head q/k-norm, fused RoPE+KV-store, and now this bare
 * KV store_cache).
 *
 * This header is the ONLY surface the runtime crosses: raw device pointers +
 * shape/stride (in BYTES) + an index-dtype enum + a cudaStream_t (passed as
 * void*). No torch / tvm-ffi / flashinfer / sglang type ever crosses it. The
 * shared object that implements it links only libcudart (+ libc / libstdc++ /
 * libgcc_s) and the NVIDIA driver -- prove with `objdump -p`, `nm -D -u`, and a
 * fresh-process /proc/self/maps probe (tests/test_native_kvstore.py).
 *
 * Semantics (matching the SGL jit_kernel elementwise/kvcache.cuh
 * `StoreKVCacheKernel::run` and the enginetailor seam sgl_jit_ops.store_cache):
 *
 *   Pure SCATTER, no math. For each row t in [0, batch_size):
 *     idx = indices[t]                      (int32 or int64)
 *     assert 0 <= idx < size_limit
 *     memcpy(k_cache + idx*cache_row, k + t*k_row, row_bytes)   // byte copy
 *     memcpy(v_cache + idx*cache_row, v + t*v_row, row_bytes)   // byte copy
 *   No k/v row is rotated, reduced, or otherwise transformed; the destination
 *   rows are a byte-for-byte copy of the source rows. Every cache row whose
 *   slot id is not in `indices` is left untouched. Correctness is therefore
 *   BITWISE-EXACT (torch.equal), NOT a tolerance.
 *
 * `num_split` is a PERFORMANCE hint only (how many warps cooperate on one row);
 * it never changes the bytes written. `size_limit` is the exclusive upper bound
 * used for the fail-fast OOB slot assert (mirrors the SGL kernel's always-on
 * assert; kvcache JIT compiles without NDEBUG). Duplicate slot ids within one
 * call are a data race in BOTH this and the SGL kernel and never occur in real
 * decode/prefill (out_loc rows are distinct), so they are not defined here.
 *
 * ABI stability: the struct layout, the enum values, and the exported symbol
 * signatures below are frozen at ENGINETAILOR_KVSTORE_ABI_VERSION. Additive changes bump
 * the version; layout/signature changes are a new major.
 */
#ifndef ENGINETAILOR_KVSTORE_H
#define ENGINETAILOR_KVSTORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump on any incompatible ABI change. Query at runtime with
 * enginetailor_kvstore_abi_version() to reject a mismatched .so. */
#define ENGINETAILOR_KVSTORE_ABI_VERSION 1

/* Index dtype for `indices` (torch int32 or int64). The scatter is a pure byte
 * copy, so the element dtype of k/v/cache is irrelevant to correctness and is
 * NOT part of the ABI -- only the row width in bytes matters. */
typedef enum {
    ENGINETAILOR_KV_ID_I32 = 0,
    ENGINETAILOR_KV_ID_I64 = 1
} enginetailor_kvstore_idtype_t;

/* Status codes. 0 == success; any nonzero value tells the caller to fall back to
 * the existing SGL/AOT/JIT store_cache path (the operator is a pure accelerator,
 * never a correctness dependency). */
typedef enum {
    ENGINETAILOR_KV_OK         = 0,
    ENGINETAILOR_KV_ENULL      = 1,  /* a required pointer was NULL                     */
    ENGINETAILOR_KV_EBADSHAPE  = 2,  /* batch/row_bytes/stride out of range or unaligned*/
    ENGINETAILOR_KV_EDTYPE     = 3,  /* idtype not implemented by this .so              */
    ENGINETAILOR_KV_ELAUNCH    = 6   /* the CUDA launch returned an error               */
} enginetailor_kvstore_status_t;

/* One KV store_cache (scatter) call descriptor. All pointers are raw device
 * pointers (from tensor.data_ptr()); all strides / widths are in BYTES.
 *
 *   k / v            : (batch_size, D) source rows; k_row_stride_bytes /
 *                      v_row_stride_bytes bytes between consecutive rows, the
 *                      last dim is contiguous (row_bytes bytes copied per row).
 *   k_cache / v_cache: (num_slots, D) destination; cache_row_stride_bytes bytes
 *                      between consecutive slot rows (shared by both caches, as
 *                      in the SGL contract). Rows addressed by indices[t].
 *   indices          : (batch_size,) int32 or int64; indices_stride ELEMENTS
 *                      between consecutive entries.
 */
typedef struct {
    /* --- device pointers --- */
    const void* k;
    const void* v;
    void*       k_cache;
    void*       v_cache;
    const void* indices;

    /* --- dimensions / widths (BYTES unless noted) --- */
    int64_t batch_size;             /* number of rows to scatter                */
    int64_t row_bytes;              /* bytes copied per row (== D * elem_size)  */
    int64_t k_row_stride_bytes;     /* bytes between consecutive k rows         */
    int64_t v_row_stride_bytes;     /* bytes between consecutive v rows         */
    int64_t cache_row_stride_bytes; /* bytes between consecutive cache slots    */
    int64_t indices_stride;         /* ELEMENTS between consecutive indices     */
    int64_t size_limit;             /* exclusive slot bound for the OOB assert  */

    /* --- flags / enums --- */
    int32_t idtype;    /* an enginetailor_kvstore_idtype_t value                        */
    int32_t num_split; /* warps-per-row perf hint (<=0 => auto); no bit effect  */
} enginetailor_kvstore_desc_t;

/* KV store_cache scatter per the file header. `stream` is a cudaStream_t
 * reinterpreted as void* (0 == default stream). Kernels launch asynchronously on
 * `stream`; the caller owns synchronization. Returns an enginetailor_kvstore_status_t. */
int enginetailor_kvstore_store(const enginetailor_kvstore_desc_t* desc, void* stream);

/* Returns ENGINETAILOR_KVSTORE_ABI_VERSION. Also a convenient symbol for a dlopen/nm
 * link probe. */
int enginetailor_kvstore_abi_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* ENGINETAILOR_KVSTORE_H */
