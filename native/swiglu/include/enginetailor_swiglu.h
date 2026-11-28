/* enginetailor_swiglu.h -- stable C ABI for the standalone SwiGLU activation operator
 * (FINAL / 12-of-12 native-engine campaign op, guard-clean pattern). This is the
 * decode-MLP activation `silu(gate) * up` over the half-split gate_up tensor,
 * the fifth self-developed torch-free op behind the same C ABI seam as the four
 * floor ops (rmsnorm A/B, per-head q/k-norm, fused RoPE+KV-store, KV store_cache).
 *
 * This header is the ONLY surface the runtime crosses: raw device pointers +
 * shapes/strides (in ELEMENTS) + a dtype enum + a cudaStream_t (passed as
 * void*). No torch / tvm-ffi / flashinfer / sglang type ever crosses it. The
 * shared object that implements it links only libcudart (+ libc / libstdc++ /
 * libgcc_s) and the NVIDIA driver -- prove with `objdump -p`, `nm -D -u`, and a
 * fresh-process /proc/self/maps probe (tests/test_native_swiglu.py).
 *
 * Semantics (matching enginetailor/backends/mlp.py:torch_swiglu and the model.py oracle
 * `F.silu(gate) * up`):
 *
 *   Let gate_up be (n_rows, 2*inter) with the concatenated [gate | up] layout:
 *     gate = gate_up[:, :inter]   (columns 0            .. inter)
 *     up   = gate_up[:, inter:]   (columns inter        .. 2*inter)
 *   For every row r and column j in [0, inter):
 *     g = fp32(gate_up[r, j])
 *     u = fp32(gate_up[r, inter + j])
 *     out[r, j] = bf16( (g * sigmoid(g)) * u )        // silu(g)*u
 *   silu/sigmoid are ACCUMULATED IN FP32 and the product is cast to bf16 with a
 *   SINGLE final rounding (an honest fp32-accumulated reference, NOT bit-exact
 *   vs FlashInfer/SGL -- an independent kernel has its own transcendental &
 *   rounding path, so correctness is oracle-judged within a stated bf16
 *   tolerance). `out` is a fresh tensor (out-of-place), matching torch_swiglu.
 *
 * Row strides (in ELEMENTS) let the caller pass a row-strided gate_up / out view
 * (the model.py note that the full-T gate_up chunk() views can be strided); the
 * last dim MUST be unit-stride (the host adapter enforces this and otherwise
 * falls back to the default backend). inter MUST be a multiple of 8 so the
 * kernel's 128-bit (uint4 = 8 bf16) vector path has no ragged tail; other shapes
 * fall back. Qwen3-4B: inter = intermediate_size = 9728 (= 1216 * 8).
 *
 * ABI stability: the struct layout, enum values, and exported symbol signatures
 * below are frozen at ENGINETAILOR_SWIGLU_ABI_VERSION. Additive changes bump the version;
 * layout/signature changes are a new major.
 */
#ifndef ENGINETAILOR_SWIGLU_H
#define ENGINETAILOR_SWIGLU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump on any incompatible ABI change. Query at runtime with
 * enginetailor_swiglu_abi_version() to reject a mismatched .so. */
#define ENGINETAILOR_SWIGLU_ABI_VERSION 1

/* Element dtype of gate_up / out. Only bf16 is implemented (the fixed Qwen3-4B
 * decode/prefill activation dtype). An unimplemented value => ENGINETAILOR_SWIGLU_EDTYPE
 * => caller falls back. */
typedef enum {
    ENGINETAILOR_SWIGLU_DT_BF16 = 0
} enginetailor_swiglu_dtype_t;

/* Status codes. 0 == success; any nonzero value tells the caller to fall back to
 * the existing default SwiGLU backend (the operator is a pure accelerator, never
 * a correctness dependency). */
typedef enum {
    ENGINETAILOR_SWIGLU_OK        = 0,
    ENGINETAILOR_SWIGLU_ENULL     = 1,  /* a required pointer was NULL                   */
    ENGINETAILOR_SWIGLU_EBADSHAPE = 2,  /* n_rows/inter/stride out of range or unaligned */
    ENGINETAILOR_SWIGLU_EDTYPE    = 3,  /* dtype not implemented by this .so             */
    ENGINETAILOR_SWIGLU_ELAUNCH   = 6   /* the CUDA launch returned an error             */
} enginetailor_swiglu_status_t;

/* One SwiGLU activation call descriptor. All pointers are raw device pointers
 * (from tensor.data_ptr()); all strides / widths are in ELEMENTS.
 *
 *   gate_up : (n_rows, 2*inter) bf16 source; in_row_stride elements between
 *             consecutive rows, last dim contiguous. gate = [:inter], up =
 *             [inter:] within each row.
 *   out     : (n_rows, inter) bf16 destination; out_row_stride elements between
 *             consecutive rows, last dim contiguous.
 */
typedef struct {
    /* --- device pointers --- */
    const void* gate_up;
    void*       out;

    /* --- dimensions / strides (ELEMENTS) --- */
    int64_t n_rows;          /* number of token rows to activate               */
    int64_t inter;           /* intermediate_size == output row width          */
    int64_t in_row_stride;   /* elements between consecutive gate_up rows       */
    int64_t out_row_stride;  /* elements between consecutive out rows           */

    /* --- flags / enums --- */
    int32_t dtype;           /* an enginetailor_swiglu_dtype_t value                    */
    int32_t reserved;        /* pad to 8-byte multiple; must be 0               */
} enginetailor_swiglu_desc_t;

/* SwiGLU activation per the file header. `stream` is a cudaStream_t reinterpreted
 * as void* (0 == default stream). The kernel launches asynchronously on `stream`;
 * the caller owns synchronization. Returns an enginetailor_swiglu_status_t. */
int enginetailor_swiglu_forward(const enginetailor_swiglu_desc_t* desc, void* stream);

/* Returns ENGINETAILOR_SWIGLU_ABI_VERSION. Also a convenient symbol for a dlopen/nm link
 * probe. */
int enginetailor_swiglu_abi_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* ENGINETAILOR_SWIGLU_H */
