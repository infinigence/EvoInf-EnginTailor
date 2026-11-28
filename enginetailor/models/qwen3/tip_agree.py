"""enginetailor.models.qwen3.tip_agree — tip-relative fp8 stage-1 DIAGNOSTIC (docs/METRIC-CONTRACT §3).

Purpose
-------
For an fp8 default-ON candidate, the ≥98% teacher-forced bar is a razor: tip
sits at 126-127/128, so a 2-3 token flip fails at 96.9%. This tool prints the
candidate's stage-1 top-1 agreement (same prompt, same eager oracle authority as
``enginetailor.models.qwen3.gate`` stage 1) and, with ``--vs-tip``, the tip's count side-by-side, so a
worker can see *whether a candidate lost tokens relative to tip* — the
tip-relative check the contract recommends **in addition to** ≥98%.

NON-NEGOTIABLE (G2): this is a DIAGNOSTIC, not an acceptance authority. It does
NOT change ``AGREE_THRESHOLD`` and does NOT replace ``python -m enginetailor.models.qwen3.gate``.
Acceptance is always the full gate → GATE PASS. This tool only reports numbers.

Usage
-----
  # candidate = whatever ENGINETAILOR_* env you export; report its stage-1 vs the 98% bar
  ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.tip_agree

  # side-by-side vs tip (tip = a clean-env subprocess with the given env unset)
  ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.tip_agree --vs-tip --unset ENGINETAILOR_PREFILL_GEMM

Exit code is 0 unless the run errors; the verdict lines are informational.

VERDICT: ENABLE — read-only reporter reusing gate stage-1 machinery; no bar drop.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch


def _stage1_agree(n: int) -> tuple[int, int]:
    """Candidate stage-1 top-1 agreement vs the eager oracle — the SAME call the
    gate's stage 1 makes (reference_trajectory + graph_teacher_forced)."""
    from tokenizers import Tokenizer

    from enginetailor.models.qwen3.bench_graph import graph_teacher_forced, reference_trajectory
    from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
    from enginetailor.models.qwen3.model import Qwen3
    from enginetailor.models.qwen3.run import chat_prompt

    device = "cuda"
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    max_len = len(prompt) + n + 8
    ref_toks = reference_trajectory(model, prompt, n, max_len)
    return graph_teacher_forced(model, prompt, ref_toks, max_len)


def _run_tip_subprocess(n: int, unset: list[str]) -> tuple[int, int] | None:
    """Re-invoke this module with the given env vars unset → tip baseline."""
    env = dict(os.environ)
    for k in unset:
        env.pop(k, None)
    env["_TIP_AGREE_RAW"] = "1"  # ask child to print a machine line only
    out = subprocess.run(
        [sys.executable, "-m", "enginetailor.models.qwen3.tip_agree", "--raw", str(n)],
        env=env, capture_output=True, text=True,
    )
    for line in out.stdout.splitlines():
        if line.startswith("RAW_AGREE "):
            _, a, t = line.split()
            return int(a), int(t)
    sys.stderr.write(out.stdout + out.stderr)
    return None


def main(argv: list[str] | None = None) -> int:
    from enginetailor.models.qwen3.bench_graph import AGREE_THRESHOLD

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", nargs="?", type=int, default=128, help="teacher-forced steps")
    ap.add_argument("--vs-tip", action="store_true",
                    help="also measure tip (clean env) and print side-by-side")
    ap.add_argument("--unset", action="append", default=[],
                    help="env var to unset for the tip baseline (repeatable)")
    ap.add_argument("--raw", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    agree, total = _stage1_agree(args.n)
    if args.raw:
        print(f"RAW_AGREE {agree} {total}")
        return 0

    frac = agree / total
    bar_ok = frac >= AGREE_THRESHOLD
    print("=" * 64)
    print("enginetailor :: tip-relative stage-1 DIAGNOSTIC (not an acceptance gate)")
    print("=" * 64)
    print(f"candidate stage-1 top-1 : {agree}/{total} = {frac:.1%}"
          f"  [{'>=' if bar_ok else '<'} bar {AGREE_THRESHOLD:.0%} "
          f"{'OK' if bar_ok else 'BELOW'}]")

    if args.vs_tip:
        tip = _run_tip_subprocess(args.n, args.unset)
        if tip is None:
            print("tip baseline    : ERROR (see stderr) — run gate for the authority")
        else:
            ta, tt = tip
            tfrac = ta / tt
            delta = agree - ta
            rel_ok = agree >= ta
            print(f"tip stage-1 top-1       : {ta}/{tt} = {tfrac:.1%}"
                  f"  (unset {','.join(args.unset) or '(none)'})")
            print(f"tip-relative delta      : {delta:+d} tokens  "
                  f"[{'OK: candidate >= tip' if rel_ok else 'REGRESSION: candidate < tip'}]")
            print("-" * 64)
            print("recommend default-ON only if BOTH: candidate >= tip (delta >= 0) "
                  f"AND candidate >= {AGREE_THRESHOLD:.0%}.")

    print("-" * 64)
    print("This is a diagnostic. Acceptance = `python -m enginetailor.models.qwen3.gate` -> GATE PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
