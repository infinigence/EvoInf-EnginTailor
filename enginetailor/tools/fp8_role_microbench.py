"""Per-role fp8-vs-bf16 GEMM microbench for the Qwen3.5-2B prefill board (C7).

Reuses ``enginetailor.backends.fp8_gemm`` (quantize_weight/quantize_act/mm_prequant) as
the fp8 "harness". Times each declared projection role at M in {64, 4096} for:

  * bf16   — ``torch.mm`` (the default path, correctness reference)
  * rowwise — the accepted ``_scaled_mm`` fp8 (C3: 0.72-0.88x bf16 on skinny)
  * triton  — the vendored sm_120 Triton fp8 e4m3 tensor-core GEMM (C7 candidate)

A role is fp8-eligible for widening iff a candidate reaches >=1.3x bf16 at
M=4096 (TASK acceptance). This is a FAST FILTER, never an acceptance authority
(that is ``enginetailor.models.qwen35.gate``). Run:

    python -m enginetailor.tools.fp8_role_microbench            # all roles, M=64,4096
    python -m enginetailor.tools.fp8_role_microbench --m 4096   # single M

Shapes (hidden=2048, intermediate=6144, GDN key/value_dim=2048, conv_dim=6144):
    full.o           K=2048 N=2048   (skinny square)
    mlp.down         K=6144 N=2048   (tall-K skinny-N)
    gdn.in_proj_qkv  K=2048 N=6144   (skinny-K wide-N)
    gdn.out_proj     K=2048 N=2048   (skinny square)
    mlp.gate_up      K=2048 N=12288  (large square control — rowwise already wins)
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from enginetailor.backends import fp8_gemm as fp8

ROLES = {
    "full.o":          (2048, 2048),
    "mlp.down":        (6144, 2048),
    "gdn.in_proj_qkv": (2048, 6144),
    "gdn.out_proj":    (2048, 2048),
    "mlp.gate_up":     (2048, 12288),  # control
}


def _time_cuda(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def bench_role(name, K, N, M, dev, dtype=torch.bfloat16):
    x = torch.randn(M, K, device=dev, dtype=dtype) * 0.1
    w = torch.randn(N, K, device=dev, dtype=dtype) * 0.05  # (N,K) HF layout

    # bf16 reference: x @ w.t()  -> (M,N)
    wt = w.t().contiguous()
    bf16_ms = _time_cuda(lambda: torch.mm(x, wt))

    # rowwise fp8 (pre-quantized weight, per-token act quant at call time)
    wq, ws = fp8.quantize_weight(w)
    def _rowwise():
        xq, xs = fp8.quantize_act(x)
        return fp8.mm_prequant(xq, xs, wq, ws)
    row_ms = _time_cuda(_rowwise)

    # triton fp8 candidate (if wired)
    tri_ms = None
    tri_err = None
    if hasattr(fp8, "triton_available") and fp8.triton_available():
        try:
            def _triton():
                xq, xs = fp8.quantize_act(x)
                return fp8.mm_prequant_triton(xq, xs, wq, ws)
            # correctness vs bf16 (relative)
            ref = torch.mm(x, wt).to(torch.float32)
            xq, xs = fp8.quantize_act(x)
            got = fp8.mm_prequant_triton(xq, xs, wq, ws).to(torch.float32)
            denom = ref.abs().mean().clamp_min(1e-6)
            tri_err = ((got - ref).abs().mean() / denom).item()
            tri_ms = _time_cuda(_triton)
        except Exception as e:  # noqa: BLE001
            tri_err = f"ERR {type(e).__name__}: {e}"

    row_speed = bf16_ms / row_ms
    line = (f"{name:<16} M={M:<5} K={K:<5} N={N:<6} | "
            f"bf16 {bf16_ms:7.4f}ms | rowwise {row_ms:7.4f}ms {row_speed:5.2f}x")
    if tri_ms is not None:
        tri_speed = bf16_ms / tri_ms
        line += f" | triton {tri_ms:7.4f}ms {tri_speed:5.2f}x err={tri_err:.4f}"
    elif tri_err is not None:
        line += f" | triton {tri_err}"
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="*", default=[64, 4096])
    ap.add_argument("--roles", type=str, nargs="*", default=list(ROLES))
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    print(f"# fp8 role microbench  torch={torch.__version__}  "
          f"dev={torch.cuda.get_device_name(0)}  cap={torch.cuda.get_device_capability(0)}")
    print(f"# accept role for widening iff a candidate >=1.30x bf16 @M=4096\n")
    for M in args.m:
        for name in args.roles:
            K, N = ROLES[name]
            print(bench_role(name, K, N, M, dev))
        print()


if __name__ == "__main__":
    main()
