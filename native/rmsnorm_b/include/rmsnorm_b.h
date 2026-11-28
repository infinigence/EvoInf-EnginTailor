/* rmsnorm_b.h -- stable C ABI for the standalone fused add-RMSNorm (candidate B).
 *
 * This is a self-developed, torch-free operator surface for the fixed Qwen3-4B
 * SM100 sm_100 BF16 shapes (hidden = 2560; c16 decode B=1 + padded batched token
 * counts). The runtime .so links only libcudart + system libs + the CUDA driver;
 * no torch / tvm-ffi / flashinfer / sglang / triton crosses this boundary.
 *
 * Only raw device pointers, shapes/strides, a dtype enum, and a cudaStream_t
 * (as void*) cross the ABI -- no framework tensor types. The in-place semantics
 * match enginetailor/ops/rmsnorm.py:add_reference exactly (fp32 reduction, bf16 I/O):
 *
 *     new_res = round_bf16(residual + input)                       -> residual
 *     input   = round_bf16( float(new_res)
 *                           * rsqrt(mean(float(new_res)^2) + eps)
 *                           * float(weight) )                      -> input
 *
 * i.e. the residual buffer receives the running residual (residual+input) and
 * the input buffer receives the normed projection input. Reduction accumulates
 * in fp32 over the bf16-rounded residual (same values the reference upcasts),
 * so the residual write-back is bit-exact and the normed output differs from the
 * reference only by fp32 reduction-order (<= 1 bf16 ULP class).
 */
#ifndef RMSNORM_B_H_
#define RMSNORM_B_H_

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  RMSB_DTYPE_BF16 = 0 /* bfloat16 (the only supported runtime dtype) */
} rmsb_dtype_t;

typedef enum {
  RMSB_OK = 0,                    /* success */
  RMSB_ERR_NULLPTR = 1,           /* a required pointer was NULL */
  RMSB_ERR_UNSUPPORTED_DTYPE = 2, /* dtype != bf16 */
  RMSB_ERR_UNSUPPORTED_SHAPE = 3, /* hidden not vec-aligned / too large / bad stride */
  RMSB_ERR_LAUNCH = 4             /* CUDA launch error (see cudaGetLastError) */
} rmsb_status_t;

/* In-place fused residual-add + RMSNorm.
 *
 *   input, residual : device pointers to (n_tokens, hidden) row-major bf16.
 *   weight          : device pointer to (hidden,) bf16.
 *   row_stride      : element stride between rows of input/residual
 *                     (== hidden for contiguous tensors).
 *   dtype           : must be RMSB_DTYPE_BF16.
 *   eps             : RMSNorm epsilon.
 *   stream          : cudaStream_t (as void*); NULL = default stream. The call
 *                     is asynchronous and CUDA-graph capturable (no sync inside).
 *
 * Returns RMSB_OK on a successful launch; any non-OK status means the call was
 * NOT performed and the caller must fall back to its existing path. */
rmsb_status_t rmsb_fused_add_rmsnorm(void* input,
                                     void* residual,
                                     const void* weight,
                                     long n_tokens,
                                     long hidden,
                                     long row_stride,
                                     rmsb_dtype_t dtype,
                                     float eps,
                                     void* stream);

/* Static version/build string (for the dependency-boundary report). */
const char* rmsb_version(void);

#ifdef __cplusplus
}
#endif

#endif /* RMSNORM_B_H_ */
