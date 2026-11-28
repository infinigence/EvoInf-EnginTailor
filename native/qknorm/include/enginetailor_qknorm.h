/* enginetailor_qknorm.h -- stable C ABI for the standalone fused in-place q/k-RMSNorm
 * operator (second native-engine standalone operator, guard-clean pattern).
 *
 * This header is the ONLY surface the runtime crosses: raw device pointers +
 * shape/stride + a dtype enum + a cudaStream_t (passed as void*). No torch /
 * tvm-ffi / flashinfer / sglang type ever crosses it. The shared object that
 * implements it links only libcudart (+ libc / libstdc++ / libgcc_s) and the
 * NVIDIA driver -- prove with `objdump -p`, `nm -D -u`, and a fresh-process
 * /proc/self/maps probe (tests/test_native_qknorm.py).
 *
 * Semantics (in-place, per head, matching the SGL jit_kernel qknorm.cuh and the
 * enginetailor reference oracle enginetailor/ops/rmsnorm.py:reference applied per length-head_dim
 * head vector, with SEPARATE q/k weights):
 *
 *   for each token t, for each q head h in [0, num_qo_heads):
 *       row = q[t, h, :]                                   // length head_dim
 *       inv = rsqrt( mean(row^2) + eps )                   // fp32 reduction
 *       q[t, h, :] = (row * inv) * q_weight                // rounded to dtype
 *   for each token t, for each k head h in [0, num_kv_heads):
 *       row = k[t, h, :]
 *       inv = rsqrt( mean(row^2) + eps )
 *       k[t, h, :] = (row * inv) * k_weight
 *
 * Both `q` and `k` are read AND written in place. `q_weight` / `k_weight` are
 * read-only, length == head_dim. The sum-of-squares reduction is done in fp32
 * over the bf16 input (exactly what `.float()` on a bf16 tensor does in the
 * reference), so the normed output stays inside the bf16-ULP faithful class the
 * enginetailor teacher-forced gate already accepts. This is NOT bit-equal to the SGL
 * warp/CTA kernel (a different fp32 reduction order); it is oracle-correct.
 *
 * ABI stability: the struct layout, the enum values, and the two exported symbol
 * signatures below are frozen at ENGINETAILOR_QKNORM_ABI_VERSION. Additive changes bump
 * the version; layout/signature changes are a new major.
 */
#ifndef ENGINETAILOR_QKNORM_H
#define ENGINETAILOR_QKNORM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump on any incompatible ABI change. Query at runtime with
 * enginetailor_qknorm_abi_version() to reject a mismatched .so. */
#define ENGINETAILOR_QKNORM_ABI_VERSION 1

/* Element dtype. This .so implements BF16 only; the others are reserved so the
 * enum stays stable if later work adds them. */
typedef enum {
    ENGINETAILOR_QKN_DT_BF16 = 0,
    ENGINETAILOR_QKN_DT_F16  = 1,
    ENGINETAILOR_QKN_DT_F32  = 2
} enginetailor_qknorm_dtype_t;

/* Status codes. 0 == success; any nonzero value tells the caller to fall back to
 * the existing SGL/AOT/JIT qknorm path (the operator is a pure accelerator, never
 * a correctness dependency). */
typedef enum {
    ENGINETAILOR_QKNORM_OK         = 0,
    ENGINETAILOR_QKNORM_ENULL      = 1,  /* a required pointer was NULL                 */
    ENGINETAILOR_QKNORM_EBADSHAPE  = 2,  /* ndim!=3 for q/k or !=1 for weight, or a     */
                                 /*   head_dim / weight-length mismatch         */
    ENGINETAILOR_QKNORM_EDTYPE     = 3,  /* dtype not implemented by this .so           */
    ENGINETAILOR_QKNORM_ENONCONTIG = 4,  /* head_dim (last) stride != 1                 */
    ENGINETAILOR_QKNORM_ELAUNCH    = 5   /* the CUDA launch returned an error           */
} enginetailor_qknorm_status_t;

/* A device tensor descriptor. `stride` is in ELEMENTS, not bytes -- matching
 * torch's `.stride()`.
 *
 *   q / k   : ndim==3, shape={num_tokens, num_heads, head_dim},
 *             stride={token_stride, head_stride, 1}
 *   weight  : ndim==1, shape[0]==head_dim, stride[0]==1 (shape[1..2] unused)
 *
 * Only the last (head_dim) dim must be unit-stride; token_stride / head_stride
 * are honored so a (num_tokens, num_heads, head_dim) view sliced out of a packed
 * QKV buffer works without a copy. */
typedef struct {
    void*   data;       /* raw device pointer (from tensor.data_ptr())          */
    int64_t shape[3];   /* [num_tokens, num_heads, head_dim]                    */
    int64_t stride[3];  /* [token_stride, head_stride, head_dim_stride==1]      */
    int32_t ndim;       /* 3 for q/k, 1 for weight                              */
    int32_t dtype;      /* an enginetailor_qknorm_dtype_t value                         */
} enginetailor_qknorm_tensor_t;

/* In-place fused per-head q/k RMSNorm. See the file header for the exact
 * semantics. `q`/`k` are bf16 3-D tensors sharing the same head_dim; `q_weight`
 * and `k_weight` are 1-D length-head_dim bf16 tensors. `stream` is a
 * cudaStream_t reinterpreted as void* (0 == default stream). The kernels are
 * launched asynchronously on `stream`; the caller owns synchronization. Returns
 * an enginetailor_qknorm_status_t. */
int enginetailor_qknorm_fused_inplace(enginetailor_qknorm_tensor_t*       q,
                              enginetailor_qknorm_tensor_t*       k,
                              const enginetailor_qknorm_tensor_t* q_weight,
                              const enginetailor_qknorm_tensor_t* k_weight,
                              float                       eps,
                              void*                       stream);

/* Returns ENGINETAILOR_QKNORM_ABI_VERSION. Also a convenient symbol for a dlopen/nm
 * link probe. */
int enginetailor_qknorm_abi_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* ENGINETAILOR_QKNORM_H */
