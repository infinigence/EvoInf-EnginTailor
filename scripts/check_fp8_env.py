#!/usr/bin/env python3
"""Preflight checks before enginetailor fp8 fairness benchmarks."""

from __future__ import annotations

import os
import sys


def main() -> int:
    ok = True

    try:
        import torch
    except ImportError:
        print("FAIL: torch not importable in this conda env", file=sys.stderr)
        return 1
    print(f"torch={torch.__version__} cuda={torch.version.cuda}")

    try:
        import sgl_kernel  # noqa: F401
        print("sgl_kernel=OK (fused fp8 act quant)")
    except ImportError:
        print(
            "FAIL: sgl_kernel missing — fp8 act quant falls back to slow torch path; "
            "numbers will NOT match batched-prefill-fp8 RESULT",
            file=sys.stderr,
        )
        ok = False

    try:
        import flashinfer  # noqa: F401
        print("flashinfer=OK")
    except ImportError:
        print("WARN: flashinfer missing — batched prefill may regress", file=sys.stderr)

    gemm = os.environ.get("ENGINETAILOR_PREFILL_GEMM", "bf16")
    print(f"ENGINETAILOR_PREFILL_GEMM={gemm}")

    if not ok:
        print(
            "\nUse the enginetailor substrate env: scripts/install_substrate.sh "
            "(conda env `enginetailor`), not bare `sglang`.",
            file=sys.stderr,
        )
        return 2
    print("preflight: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
