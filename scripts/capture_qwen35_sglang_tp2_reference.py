#!/usr/bin/env python3
"""Owner-only wrapper for the protected Qwen3.5 SGLang TP2 reference capture."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enginetailor.models.qwen35.gate_sglang_tp2 import EXPECTED_ATTR, GateError, validate_lease
from enginetailor.models.qwen35.gate_sglang_tp2 import main as gate_main
from orchestrate.campaign import gpu


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-cache", type=Path)
    parser.add_argument("--diagnostic-output", type=Path)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--native-candidate", action="store_true")
    args = parser.parse_args()
    try:
        lease = (Path.cwd() / ".gpu-lease").read_text(encoding="utf-8").strip()
        devices = validate_lease(lease, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        # Acceptance verification already owns this lock set. Reference
        # capture is an owner-only path outside that runner, so it must acquire
        # the identical locks itself instead of treating an idle nvidia-smi
        # sample as authority.
        if args.native_candidate and not args.native_only:
            raise GateError("--native-candidate requires --native-only")
        lock_devices = (devices[0],) if args.native_only else devices
        with gpu.exclusive_locks(lock_devices):
            if args.native_only:
                return gate_main(
                    [
                        f"--fp8-baseline-attr={EXPECTED_ATTR}",
                        (
                            "--capture-native-candidate"
                            if args.native_candidate
                            else "--capture-native-only"
                        ),
                        str(args.output),
                    ]
                )
            gate_args = [
                f"--fp8-baseline-attr={EXPECTED_ATTR}",
                "--capture-reference",
                str(args.output),
            ]
            if args.native_cache is not None:
                gate_args.extend(("--native-cache", str(args.native_cache)))
            if args.diagnostic_output is not None:
                gate_args.extend(("--capture-diagnostic", str(args.diagnostic_output)))
            return gate_main(gate_args)
    except (OSError, GateError, gpu.GPUExclusiveLockError) as exc:
        print(f"reference capture: WAIT/FAIL — {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
