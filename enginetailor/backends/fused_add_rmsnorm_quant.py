"""enginetailor JIT wrapper for the fused (residual-add) RMSNorm + group-128 UE8M0 fp8
activation quant used by the fp8 batched-prefill path (TASK
qwen3-4b-sm100-fp8-quant-fuse).

Folds the two back-to-back kernels the fp8 DeepGEMM prefill runs per fold --
  1. sglang.jit_kernel.norm.fused_add_rmsnorm  (writes bf16 x + residual)
  2. sglang_per_token_group_quant_fp8(..ue8m0..)  (reads bf16 x -> fp8 + scale)
-- into ONE kernel: residual += delta; x = rmsnorm(residual)*w; group-128 UE8M0
quant of x -> fp8 xq + row-major fp32 UE8M0 scale. The bf16 x is never written.

The kernel emits the scale in the ROW-MAJOR fp32 UE8M0 form; DeepGEMM's A operand
wants the column-major TMA-aligned packed int32 layout, produced here by the cheap
(~1.6us GPU-time under graph) `deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor`.

Vendored via SGLang `load_jit` over an absolute-path .cuh (same pattern as
sgl_fused_qknorm_rope_store): the source-content hash tracks our .cuh so edits
rebuild cleanly, while `<sgl_kernel/...>` includes resolve from the SGLang dir.

BIT-EXACT vs [SGL fused_add_rmsnorm -> v2 quant] by construction (see the .cuh),
which the teacher-forced gate accepts (stage-4 503/512 = 98.2%).

VERDICT (MERGED-PARTIAL / task qwen3-4b-sm100-fp8-quant-fuse): default-ON under
ENGINETAILOR_PREFILL_GEMM=fp8 (kill switch ENGINETAILOR_BP_FUSED_NORM_QUANT=0). Folds the qkv-input
and gate_up-input group-quants into their producer fused_add_rmsnorm (71 folds/
prefill). Op-level BYTE-IDENTICAL to [SGL fused_add_rmsnorm -> dg quant]
(scratch/check_fused_norm_quant.py: residual/xq/scale all bit-exact x3 trials);
fp8 gate PASS stage-4 503/512 (+1 vs tip 502, since it moves FI->SGL norm which
the probe showed is gate-neutral-to-better). Same-session interleaved A/B (idle
GPU, median of 7-11 rounds): B16x512 -0.64..0.85 ms (~1.8-2.5%), B16x128 -1.6%,
B64x128 -2.2% -- all cells improve, no regression. Robust B16x512 delta ~0.68 ms
is just under the task's strict >=0.8 ms WIN bar => MERGED-PARTIAL. Mechanism:
eliminates the bf16 normed-x write+reread (~82 MB/fold) between norm and quant;
the raw fp32 UE8M0 scale is packed by the ~1.6 us (graph GPU-time) DeepGEMM
packer, cheaper than the removed x round-trip.
"""

from __future__ import annotations

import pathlib

import torch

_CUH = (pathlib.Path(__file__).resolve().parents[1] / "kernels"
        / "fused_add_rmsnorm_quant" / "fused_add_rmsnorm_group_quant.cuh")

_MODULE_CACHE: dict = {}
_DG = None  # deep_gemm packer, lazily imported


def _module(dtype: torch.dtype):
    key = dtype
    mod = _MODULE_CACHE.get(key)
    if mod is None:
        from .sgl_jit_runtime import is_arch_support_pdl, load_jit, make_cpp_args

        args = make_cpp_args(is_arch_support_pdl(), dtype)
        mod = load_jit(
            "fused_add_rmsnorm_group_quant",
            *args,
            cuda_files=[str(_CUH)],
            cuda_wrappers=[
                ("run_fused_add_rmsnorm_group_quant",
                 f"FusedAddRMSNormGroupQuantKernel<{args}>::run"),
            ],
        )
        _MODULE_CACHE[key] = mod
    return mod


def can_use(dtype: torch.dtype, hidden_size: int) -> bool:
    """True if the fused kernel compiles for this dtype and the layout supports
    the hidden size (multiple of 512 so #vec-threads is a multiple of 32)."""
    if hidden_size % 512 != 0:
        return False
    try:
        import deep_gemm

        if not callable(
            getattr(
                deep_gemm,
                "get_mn_major_tma_aligned_packed_ue8m0_tensor",
                None,
            )
        ):
            return False
        _module(dtype)
        return True
    except Exception:
        return False


def fused_add_rmsnorm_group_quant(delta: torch.Tensor, residual: torch.Tensor,
                                  weight: torch.Tensor, eps: float):
    """residual += delta; x = rmsnorm(residual)*weight; group-128 UE8M0 fp8 quant.

    Mutates ``residual`` in place (like fused_add_rmsnorm). Returns
    ``((xq, packed_scale), residual)`` where ``(xq, packed_scale)`` is a DeepGEMM
    ``fp8_gemm_nt`` A operand (drop-in for ``dg_quantize_act`` output)."""
    global _DG
    N, D = delta.shape
    num_groups = D // 128
    xq = torch.empty((N, D), dtype=torch.float8_e4m3fn, device=delta.device)
    scale = torch.empty((N, num_groups), dtype=torch.float32, device=delta.device)
    _module(delta.dtype).run_fused_add_rmsnorm_group_quant(
        delta, residual, weight, xq, scale, float(eps))
    if _DG is None:
        import deep_gemm
        _DG = deep_gemm
    packed = _DG.get_mn_major_tma_aligned_packed_ue8m0_tensor(scale)
    return (xq, packed), residual
