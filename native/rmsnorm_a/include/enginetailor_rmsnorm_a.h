/* enginetailor_rmsnorm_a.h -- stable C ABI for the standalone fused add-RMSNorm operator.
 *
 * Candidate A of the qwen3-4b-sm100 native-engine portfolio. This header is the
 * ONLY surface the runtime crosses: raw device pointers + shape/stride + a dtype
 * enum + a cudaStream_t (passed as void*). No torch / tvm-ffi / flashinfer /
 * sglang type ever crosses it. The shared object that implements it links only
 * libcudart (+ libc / libstdc++ / libgcc_s) and the NVIDIA driver -- prove with
 * `objdump -p`, `nm -D -u`, and a fresh-process /proc/self/maps probe.
 *
 * Semantics (in-place, matching the existing SGL/FlashInfer add-then-norm and the
 * enginetailor reference oracle enginetailor/ops/rmsnorm.py:add_reference):
 *
 *     residual[i, :] += input[i, :]                       // rounded to `dtype`
 *     input[i, :]     = (residual[i, :] * inv_rms) * weight   // rounded to `dtype`
 *     inv_rms         = rsqrt( mean(residual[i, :]^2) + eps )  // fp32 reduction
 *
 * Both `input` and `residual` are read AND written (the new residual stream is
 * left in `residual`; the normed projection input is left in `input`). `weight`
 * is read-only, length == cols. The reduction is done in fp32 over the bf16-
 * rounded residual, exactly like the fp32 reference reduction -- so the residual
 * stream is bit-exact to the reference add and the normed output stays inside the
 * bf16-ULP faithful class the enginetailor teacher-forced gate already accepts.
 *
 * ABI stability: the struct layout, the enum values, and the two exported symbol
 * signatures below are frozen at ENGINETAILOR_RMSNORM_A_ABI_VERSION. Additive changes bump
 * the version; layout/signature changes are a new major.
 */
#ifndef ENGINETAILOR_RMSNORM_A_H
#define ENGINETAILOR_RMSNORM_A_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump on any incompatible ABI change. Query at runtime with
 * enginetailor_rmsnorm_a_abi_version() to reject a mismatched .so. */
#define ENGINETAILOR_RMSNORM_A_ABI_VERSION 1

/* Element dtype. Candidate A implements BF16 only; the others are reserved so
 * the enum stays stable as later candidates add them. */
typedef enum {
    ENGINETAILOR_DT_BF16 = 0,
    ENGINETAILOR_DT_F16  = 1,
    ENGINETAILOR_DT_F32  = 2
} enginetailor_dtype_t;

/* Status codes. 0 == success; any nonzero value tells the caller to fall back to
 * the existing SGL/AOT/FlashInfer path (the operator is a pure accelerator, never
 * a correctness dependency). */
typedef enum {
    ENGINETAILOR_RMSNORM_OK          = 0,
    ENGINETAILOR_RMSNORM_ENULL       = 1,  /* a required pointer was NULL                 */
    ENGINETAILOR_RMSNORM_EBADSHAPE   = 2,  /* ndim!=2, cols<=0, rows<0, or dim mismatch   */
    ENGINETAILOR_RMSNORM_EDTYPE      = 3,  /* dtype not implemented by this .so           */
    ENGINETAILOR_RMSNORM_ENONCONTIG  = 4,  /* col stride != 1 (row stride is honored)     */
    ENGINETAILOR_RMSNORM_ELAUNCH     = 5   /* the CUDA launch returned an error           */
} enginetailor_rmsnorm_status_t;

/* A 2-D (or 1-D, for `weight`) device tensor descriptor. `stride` is in ELEMENTS,
 * not bytes -- matching torch's `.stride()`. For a row-major contiguous (rows,cols)
 * tensor: shape={rows,cols}, stride={cols,1}. For `weight` (length cols): ndim==1,
 * shape[0]==cols, stride[0]==1, shape[1]/stride[1] unused. */
typedef struct {
    void*   data;       /* raw device pointer (from tensor.data_ptr())           */
    int64_t shape[2];   /* [rows, cols]                                          */
    int64_t stride[2];  /* [row_stride, col_stride], in elements                 */
    int32_t ndim;       /* 2 for input/residual, 1 for weight                    */
    int32_t dtype;      /* an enginetailor_dtype_t value                                 */
} enginetailor_tensor_t;

/* In-place fused residual-add + RMSNorm. See the file header for the exact
 * semantics. `input` and `residual` must be the same shape/dtype; `weight` length
 * == cols. `stream` is a cudaStream_t reinterpreted as void* (0 == default
 * stream). The kernel is launched asynchronously on `stream`; the caller owns
 * synchronization. Returns an enginetailor_rmsnorm_status_t. */
int enginetailor_rmsnorm_a_fused_add(enginetailor_tensor_t*       input,
                             enginetailor_tensor_t*       residual,
                             const enginetailor_tensor_t* weight,
                             float                eps,
                             void*                stream);

/* Returns ENGINETAILOR_RMSNORM_A_ABI_VERSION. Also a convenient symbol for a dlopen/nm
 * link probe. */
int enginetailor_rmsnorm_a_abi_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* ENGINETAILOR_RMSNORM_A_H */
