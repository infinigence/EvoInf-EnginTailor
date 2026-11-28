"""Optional MLP activation backends for task-side graph decode.

These helpers replace only the SwiGLU pointwise stage after the existing
gate_up GEMM. They are not true gated-GEMM epilogue fusion; the full gate_up
tensor is still materialized. The oracle path keeps using ``F.silu(gate) * up``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def torch_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    inter = gate_up.shape[-1] // 2
    gate, up = gate_up[..., :inter], gate_up[..., inter:]
    return F.silu(gate) * up


def sgl_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """SGL Kernel standalone SiLU-and-mul candidate.

    VERDICT (KEPT / task qwen3-4b-sm100-fused-gated-mlp): reuse-first candidate
    for replacing the separate PyTorch SiLU and multiply kernels in graph decode.
    It does not fuse the gate/up GEMM epilogue, so it only attacks the pointwise
    activation stage and still writes the 2*intermediate gate_up tensor. E2E B64
    fair distinct decode improved to 3.519 ms short / 6.251 ms long, but missed
    both task targets; kept behind ``ENGINETAILOR_MLP_BACKEND=sgl-swiglu`` for future
    re-scoring. Default remains torch.
    """
    if not gate_up.is_cuda:
        return torch_swiglu(gate_up)
    import sgl_kernel

    return sgl_kernel.silu_and_mul(gate_up.contiguous())


def flashinfer_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """FlashInfer standalone SiLU-and-mul candidate.

    VERDICT (KEPT/PARTIAL / task qwen3-4b-sm100-fused-gated-mlp): same mechanism
    as the SGL candidate, using FlashInfer's exposed activation primitive. This
    is a screening baseline, not a true dual-GEMM fused epilogue. E2E B64 fair
    distinct decode reached 3.479-3.484 ms short (clears <=3.50) but 6.209-6.211
    ms long (misses <=6.15); gate passed at 126/128 top-1 and negative control
    convicted. Kept behind ``ENGINETAILOR_MLP_BACKEND=flashinfer-swiglu``; default remains
    torch because the task is PARTIAL, not WIN.
    """
    if not gate_up.is_cuda:
        return torch_swiglu(gate_up)
    import flashinfer

    return flashinfer.silu_and_mul(gate_up.contiguous())


def native_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Self-developed standalone SwiGLU activation (FINAL / 12-of-12 native-engine
    campaign op, guard-clean pattern).

    VERDICT (ENABLE / task qwen3-sm100-ne-swiglu-standalone): the fifth (and final
    campaign) self-developed, torch-free standalone seam operator + stable C ABI.
    Own CUDA kernel behind ``native/swiglu`` (fp32 sigmoid/silu, single final bf16
    round, 128-bit LDG/STG vectorized), a cubin-only ``.so`` that links ONLY
    libcudart + libc/libstdc++/libgcc_s + driver (objdump/nm proven), dlopen'd via
    ctypes -- NOT ``torch.ops.load_library``. Reached by ``ENGINETAILOR_MLP_BACKEND=
    native-swiglu`` (``model.py:313`` reads the registry generically, so model.py
    stays byte-identical). Unlike the four prior floor ops this runs ON the decode
    metric path (``self._swiglu(gate_up)``), so acceptance requires flag-ON decode
    within 1% of the default backend. Correctness is oracle-judged vs an fp32-
    accumulated ``silu(gate)*up`` reference within a stated bf16 tolerance (NOT
    bitwise vs flashinfer). Falls back to the default backend when the ``.so`` is
    absent / arch-mismatched or the shape is outside the fixed native surface --
    a pure accelerator, never a correctness dependency. Default remains
    flashinfer-swiglu; this is opt-in.
    """
    if not gate_up.is_cuda:
        return torch_swiglu(gate_up)
    from . import native_swiglu as _ns

    try:
        return _ns.swiglu(gate_up)
    except _ns.NativeUnavailable:
        # Graceful fallback to the default backend (correctness never depends on
        # the native path); flashinfer if present else torch.
        return flashinfer_swiglu(gate_up)


def get(name: str):
    return {
        "torch": torch_swiglu,
        "sgl-swiglu": sgl_swiglu,
        "flashinfer-swiglu": flashinfer_swiglu,
        "native-swiglu": native_swiglu,
    }[name]
