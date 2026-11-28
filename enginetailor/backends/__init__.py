"""Optional backend registry — community kernels behind a stable contract.

Oracle (`Qwen3.forward` / op `reference`) stays on the hand-written path.
These backends are only for the *task* side: graph decode, batched decode,
and op-level variants. Toggle via constructor args or env:

    ENGINETAILOR_ATTN_BACKEND=sdpa|flashinfer
    ENGINETAILOR_NORM_BACKEND=reference|torch_fused|flashinfer
    ENGINETAILOR_ROPE_BACKEND=reference|flashinfer
    ENGINETAILOR_QK_BACKEND=separate|sgl-fused
    ENGINETAILOR_GEMM_BACKEND=torch|torch-out|tinygemm-narrow
    ENGINETAILOR_MLP_BACKEND=torch|sgl-swiglu|flashinfer-swiglu|native-swiglu
    ENGINETAILOR_PREFILL_GEMM=bf16|fp8|auto      (B=1 prefill projection GEMMs)
    ENGINETAILOR_PREFILL_FP8_MIN_T=<int>         (auto: min prompt tokens to use fp8)
"""

from __future__ import annotations

import os

ATTN_BACKENDS = ("sdpa", "flashinfer")
NORM_BACKENDS = ("reference", "torch_fused", "flashinfer")
ROPE_BACKENDS = ("reference", "flashinfer")
QK_BACKENDS = ("separate", "sgl-fused")
GEMM_BACKENDS = ("torch", "torch-out", "tinygemm-narrow")
MLP_BACKENDS = ("torch", "sgl-swiglu", "flashinfer-swiglu", "native-swiglu")
PREFILL_GEMM_BACKENDS = ("bf16", "fp8", "auto")


def prefill_gemm_backend_from_env(default: str = "bf16") -> str:
    v = os.environ.get("ENGINETAILOR_PREFILL_GEMM", default).strip().lower()
    return v if v in PREFILL_GEMM_BACKENDS else default


def attn_backend_from_env(default: str = "sdpa") -> str:
    v = os.environ.get("ENGINETAILOR_ATTN_BACKEND", default).strip().lower()
    return v if v in ATTN_BACKENDS else default


def norm_backend_from_env(default: str = "reference") -> str:
    v = os.environ.get("ENGINETAILOR_NORM_BACKEND", default).strip().lower()
    return v if v in NORM_BACKENDS else default


def rope_backend_from_env(default: str = "reference") -> str:
    v = os.environ.get("ENGINETAILOR_ROPE_BACKEND", default).strip().lower()
    return v if v in ROPE_BACKENDS else default


def qk_backend_from_env(default: str = "separate") -> str:
    v = os.environ.get("ENGINETAILOR_QK_BACKEND", default).strip().lower()
    return v if v in QK_BACKENDS else default


def gemm_backend_from_env(default: str = "torch") -> str:
    v = os.environ.get("ENGINETAILOR_GEMM_BACKEND", default).strip().lower()
    return v if v in GEMM_BACKENDS else default


def mlp_backend_from_env(default: str = "torch") -> str:
    v = os.environ.get("ENGINETAILOR_MLP_BACKEND", default).strip().lower()
    return v if v in MLP_BACKENDS else default
