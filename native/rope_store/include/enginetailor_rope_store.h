/* enginetailor_rope_store.h -- stable C ABI for the standalone fused NeoX RoPE + KV-store
 * operator (THIRD native-engine standalone operator, guard-clean pattern).
 *
 * This header is the ONLY surface the runtime crosses: raw device pointers +
 * shape/stride + dtype/idtype enums + a cudaStream_t (passed as void*). No torch
 * / tvm-ffi / flashinfer / sglang type ever crosses it. The shared object that
 * implements it links only libcudart (+ libc / libstdc++ / libgcc_s) and the
 * NVIDIA driver -- prove with `objdump -p`, `nm -D -u`, and a fresh-process
 * /proc/self/maps probe (tests/test_native_rope_store.py).
 *
 * Semantics (matching the SGL jit_kernel elementwise/rope.cuh
 * `fused_rope_store_kernel` and the enginetailor reference oracle
 * enginetailor/ops/rope.py:qk_reference, NeoX / rotate_half form, interleave=False):
 *
 *   For each token t (position p = positions[t], slot l = out_loc[t]):
 *     * rotate every q head h in [0, num_qo_heads) IN PLACE by NeoX RoPE:
 *         for j in [0, rope_dim/2):
 *           x = q[t,h,j] ; y = q[t,h,j + rope_dim/2]
 *           cos = cos_sin_cache[p, j] ; sin = cos_sin_cache[p, rope_dim/2 + j]
 *           q[t,h,j]              = x*cos - y*sin      (fp32 math, rounded to dtype)
 *           q[t,h,j + rope_dim/2] = x*sin + y*cos
 *     * rotate every k head h in [0, num_kv_heads) IN PLACE the same way, AND
 *       WRITE the rotated k row into k_cache at row l, kv-head offset h:
 *         k_cache[l, h*rope_dim + d] = k[t,h,d]      (bitwise copy of the rotated k)
 *     * WRITE the (unrotated) v row into v_cache at row l, kv-head offset h:
 *         v_cache[l, h*rope_dim + d] = v[t,h,d]      (bitwise copy of v)
 *
 * The cos_sin_cache row layout is the SGL contract: `rope_dim` float32 values per
 * position, the first `rope_dim/2` are cos, the next `rope_dim/2` are sin. (Only
 * half the angles are stored because the reference cos/sin are cat(f, f) with
 * identical halves.) The reduction/rotate is done in fp32 over the bf16 input --
 * exactly what the reference computes after `.float()` -- so the rotated q/k stay
 * inside the bf16-ULP faithful class the enginetailor teacher-forced gate accepts. This is
 * NOT bit-equal to the SGL/FlashInfer kernels (a different fp32 rounding order); it
 * is oracle-correct. The KV-cache WRITE, by contrast, is a byte copy of the values
 * this kernel itself rounded, so k_cache[l]/v_cache[l] are BITWISE-exact.
 *
 * TWO correctness parts (both required, see the test):
 *   1. RoPE rotation  : oracle-judged vs qk_reference within a stated bf16 tolerance.
 *   2. KV-cache write : bitwise-exact -- k_cache[l] == rotated k, v_cache[l] == v,
 *                       no other cache row touched.
 *
 * ABI stability: the struct layout, the enum values, and the exported symbol
 * signatures below are frozen at ENGINETAILOR_ROPE_STORE_ABI_VERSION. Additive changes bump
 * the version; layout/signature changes are a new major.
 */
#ifndef ENGINETAILOR_ROPE_STORE_H
#define ENGINETAILOR_ROPE_STORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump on any incompatible ABI change. Query at runtime with
 * enginetailor_rope_store_abi_version() to reject a mismatched .so. */
#define ENGINETAILOR_ROPE_STORE_ABI_VERSION 1

/* Element dtype for q/k/v/cache. This .so implements BF16 only; the others are
 * reserved so the enum stays stable if later work adds them. */
typedef enum {
    ENGINETAILOR_RS_DT_BF16 = 0,
    ENGINETAILOR_RS_DT_F16  = 1,
    ENGINETAILOR_RS_DT_F32  = 2
} enginetailor_rope_store_dtype_t;

/* Index dtype for positions / out_loc (torch int32 or int64). */
typedef enum {
    ENGINETAILOR_RS_ID_I32 = 0,
    ENGINETAILOR_RS_ID_I64 = 1
} enginetailor_rope_store_idtype_t;

/* Status codes. 0 == success; any nonzero value tells the caller to fall back to
 * the existing SGL/AOT/JIT rope_store path (the operator is a pure accelerator,
 * never a correctness dependency). */
typedef enum {
    ENGINETAILOR_RS_OK         = 0,
    ENGINETAILOR_RS_ENULL      = 1,  /* a required pointer was NULL                     */
    ENGINETAILOR_RS_EBADSHAPE  = 2,  /* a dim/head/rope_dim value is out of range       */
    ENGINETAILOR_RS_EDTYPE     = 3,  /* dtype/idtype not implemented by this .so        */
    ENGINETAILOR_RS_ENONCONTIG = 4,  /* a required last-dim / cache unit-stride failed  */
    ENGINETAILOR_RS_EUNSUP     = 5,  /* is_neox==0 or rope_dim not the supported value  */
    ENGINETAILOR_RS_ELAUNCH    = 6   /* the CUDA launch returned an error               */
} enginetailor_rope_store_status_t;

/* One fused-RoPE+KV-store call descriptor. All pointers are raw device pointers
 * (from tensor.data_ptr()); all strides are in ELEMENTS (matching torch
 * .stride()), NOT bytes.
 *
 *   q : (num_tokens, num_qo_heads, rope_dim) bf16, in place. Only rope_dim (last)
 *       dim must be unit-stride; q_token_stride / q_head_stride are honored so a
 *       view sliced out of a packed QKV buffer works without a copy.
 *   k : (num_tokens, num_kv_heads, rope_dim) bf16, in place (same stride rule).
 *   v : (num_tokens, num_kv_heads, rope_dim) bf16, read-only (same stride rule).
 *   k_cache / v_cache : (num_slots, num_kv_heads*rope_dim) bf16, row-major; the
 *       row (slot) stride is `cache_row_stride` elements, the last dim is
 *       unit-stride. Rows are addressed by out_loc[t].
 *   cos_sin_cache : (>=max_pos, rope_dim) float32, unit last-dim stride; row
 *       `cos_sin_row_stride` elements. First rope_dim/2 = cos, next = sin.
 *   positions / out_loc : (num_tokens,) int32 or int64 (idtype).
 */
typedef struct {
    /* --- device pointers --- */
    void*       q;
    void*       k;
    const void* v;
    void*       k_cache;
    void*       v_cache;
    const void* cos_sin_cache;
    const void* positions;
    const void* out_loc;

    /* --- dimensions --- */
    int64_t num_tokens;
    int64_t num_qo_heads;
    int64_t num_kv_heads;
    int64_t rope_dim;            /* == head_dim; must equal the supported value */

    /* --- strides (ELEMENTS) --- */
    int64_t q_token_stride;
    int64_t q_head_stride;
    int64_t k_token_stride;
    int64_t k_head_stride;
    int64_t v_token_stride;
    int64_t v_head_stride;
    int64_t cache_row_stride;    /* elements per (k/v)_cache slot row           */
    int64_t cos_sin_row_stride;  /* elements per cos_sin_cache position row     */

    /* --- flags / enums --- */
    int32_t dtype;   /* an enginetailor_rope_store_dtype_t value  (BF16 only)           */
    int32_t idtype;  /* an enginetailor_rope_store_idtype_t value                       */
    int32_t is_neox; /* must be 1 (NeoX / rotate_half); 0 => ENGINETAILOR_RS_EUNSUP     */
    int32_t _pad;    /* keep 8-byte alignment / struct-size stability           */
} enginetailor_rope_store_desc_t;

/* Fused NeoX RoPE (in-place on q/k) + KV-store (rotated k -> k_cache, v -> v_cache)
 * per the file header. `stream` is a cudaStream_t reinterpreted as void* (0 ==
 * default stream). Kernels launch asynchronously on `stream`; the caller owns
 * synchronization. Returns an enginetailor_rope_store_status_t. */
int enginetailor_rope_store(const enginetailor_rope_store_desc_t* desc, void* stream);

/* Returns ENGINETAILOR_ROPE_STORE_ABI_VERSION. Also a convenient symbol for a dlopen/nm
 * link probe. */
int enginetailor_rope_store_abi_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* ENGINETAILOR_ROPE_STORE_H */
