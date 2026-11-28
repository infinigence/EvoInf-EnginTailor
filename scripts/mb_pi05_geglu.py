#!/usr/bin/env python
"""Microbench for the fused GeGLU (gate+up) front-half on Pi05 / Orin sm_87.

    python scripts/mb_pi05_geglu.py

Reproduces the evidence behind recipe `geglu-frontend-fusion-sm87-compute-floor`
(task pi05-enginetailor-orin-bf16-swiglu, VERDICT: STOP). Median-25 warm, CUDA events, on
the real Gemma-2B L-stage MLP front-half shape (M=968, K=2048, N=16384):

  1. Baseline decomposition: cuBLAS gate/up GEMM achieved TFLOP/s + the standalone
     gelu_tanh*mul pointwise (eager and inductor) → the epilogue-fusion CEILING
     = (t_gemm + t_pointwise) / t_gemm. If < the 1.2x fuse filter, STOP.
  2. The wired fused kernel (`enginetailor.backends.pi05_bf16_ops.fused_geglu`,
     interleaved single-accumulator) vs the inductor two-GEMM+pointwise path.

The op-level number is a FAST FILTER only — acceptance is `python -m enginetailor.models.pi05.gate`.
"""
from __future__ import annotations

import statistics

import torch
import torch.nn.functional as F

M, K, N = 968, 2048, 16384
FUSE_FILTER = 1.2  # the down_proj WIN's pre-wire microbench bar


def bench(fn, iters=25, warm=15):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    assert torch.cuda.is_available(), "needs the leased CUDA_VISIBLE_DEVICES=0 GPU"
    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16
    x = torch.randn(M, K, device=dev, dtype=dt)
    gw = torch.randn(N, K, device=dev, dtype=dt) * 0.02
    uw = torch.randn(N, K, device=dev, dtype=dt) * 0.02
    ref = F.gelu(F.linear(x, gw), approximate="tanh") * F.linear(x, uw)
    gflop = 2 * M * K * N / 1e9

    # 1. baseline decomposition + ceiling
    g = F.linear(x, gw); u = F.linear(x, uw)
    t_gate = bench(lambda: F.linear(x, gw))
    t_up = bench(lambda: F.linear(x, uw))
    t_pw_e = bench(lambda: F.gelu(g, approximate="tanh") * u)
    pw_c = torch.compile(lambda a, b: F.gelu(a, approximate="tanh") * b)
    pw_c(g, u)
    t_pw_c = bench(lambda: pw_c(g, u))
    t_gemm = t_gate + t_up
    print("== baseline decomposition (median-25 warm) ==")
    print(f"  gate GEMM {t_gate:.3f} ms  ({gflop/t_gate:.1f} TFLOP/s)")
    print(f"  up   GEMM {t_up:.3f} ms  ({gflop/t_up:.1f} TFLOP/s)")
    print(f"  pointwise gelu*mul: eager {t_pw_e:.3f} ms | inductor {t_pw_c:.3f} ms")
    ceil_e = (t_gemm + t_pw_e) / t_gemm
    ceil_c = (t_gemm + t_pw_c) / t_gemm
    print(f"  epilogue-fusion CEILING: vs eager {ceil_e:.3f}x | vs inductor {ceil_c:.3f}x"
          f"  (fuse filter {FUSE_FILTER}x)")

    # 2. inductor full-expression baseline vs the wired fused kernel
    def _full(a, wg, wu):
        return F.gelu(F.linear(a, wg), approximate="tanh") * F.linear(a, wu)
    full_c = torch.compile(_full); full_c(x, gw, uw)
    t_ind = bench(lambda: full_c(x, gw, uw))

    from enginetailor.backends.pi05_bf16_ops import fused_geglu
    wcat = torch.empty((2 * N, K), device=dev, dtype=dt)
    wcat[0::2] = gw; wcat[1::2] = uw
    out = fused_geglu(x, wcat)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    t_fused = bench(lambda: fused_geglu(x, wcat))
    print("\n== fused kernel vs inductor ==")
    print(f"  inductor two-GEMM+pointwise : {t_ind:.3f} ms")
    print(f"  fused_geglu (interleaved)   : {t_fused:.3f} ms  ({t_ind/t_fused:.3f}x)  relerr={rel:.2e}")
    verdict = "PASS filter" if t_ind / t_fused >= FUSE_FILTER else "BELOW filter -> STOP"
    print(f"  microbench {t_ind/t_fused:.3f}x -> {verdict}")


if __name__ == "__main__":
    main()
