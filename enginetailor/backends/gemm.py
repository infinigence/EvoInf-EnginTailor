"""Optional GEMM backends for task-side graph decode.

The oracle path stays on ``model.linear`` / torch matmul. These helpers are only
for graph/batched decode candidates selected by ``ENGINETAILOR_GEMM_BACKEND``.
"""

from __future__ import annotations


def torch_linear(x, w):
    return x @ w.t()


def torch_out_linear(x, w, out=None):
    """cuBLAS matmul with a persistent output buffer.

    VERDICT (KEPT / task qwen3-4b-sm100-gemm-headroom): microbench showed
    ``torch.mm(..., out=...)`` can save ~1-12% for individual M=1 GEMMs by
    avoiding output allocation. Kept as ``ENGINETAILOR_GEMM_BACKEND=torch-out`` for an
    e2e gate check. VERDICT: REJECTED for this task. The narrow o_proj/down
    graph path passed correctness but stayed flat at 2.79 ms/tok; the broader
    all-projection graph path passed correctness but regressed to 2.81 ms/tok.
    Kept for future re-score; default remains regular torch matmul.
    """
    import torch

    if out is None:
        out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=x.dtype)
    return torch.mm(x, w.t(), out=out)


def tinygemm_linear(x, w, out=None):
    """FlashInfer TinyGEMM small-M BF16 candidate.

    VERDICT (KEPT / task qwen3-4b-sm100-gemm-headroom): reuse-first candidate for
    decode M=1 narrow-output projection GEMMs. Microbench on SM100 cu130 showed it
    beat torch.mm for attn.o_proj (0.0129 vs 0.0149 ms, 1.15x) and mlp.down
    (0.0128 vs 0.0149 ms, 1.16x), but it lost on qkv/gate_up and lm_head setup
    hung. VERDICT: REJECTED for this task's e2e graph path: the full
    ``ENGINETAILOR_GEMM_BACKEND=tinygemm-narrow python -m enginetailor.models.qwen3.gate 128`` run stalled
    during graph correctness/timing and was killed after about 5 minutes, while
    the default path remained GATE PASS at 2.79 ms/tok. Kept opt-in for future
    re-scoring if FlashInfer TinyGEMM graph behavior changes.
    """
    import torch
    import flashinfer.gemm as fi_gemm

    if not x.is_cuda:
        return torch_linear(x, w)
    if out is None:
        out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=x.dtype)
    fi_gemm.tinygemm_bf16(x.contiguous(), w.contiguous(), out)
    return out


def flashinfer_mm_bf16_linear(x, w, out=None, backend: str = "tinygemm"):
    """FlashInfer ``mm_bf16`` wrapper for row-major HF linear weights.

    VERDICT (candidate / task qwen35-2b-rtx5070-decode-gemm-flashinfer):
    kept for RTX 5070 sm_120 re-score behind
    ``ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND``. The M=1 scoreboard found isolated wins
    for TinyGEMM on ``mlp.down`` and for cuDNN on a few small exact body roles;
    the e2e gate/bench decides whether any role map is accepted. The oracle
    path never calls this helper.
    """
    import torch
    import flashinfer.gemm as fi_gemm

    if not x.is_cuda:
        return torch_linear(x, w)
    if out is None:
        out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=x.dtype)
    return fi_gemm.mm_bf16(x.contiguous(), w.t(), out=out, backend=backend)


def get(name: str):
    return {
        "torch": torch_linear,
        "torch-out": torch_out_linear,
        "tinygemm-narrow": tinygemm_linear,
    }[name]
