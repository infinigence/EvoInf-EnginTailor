"""Parameterized vLLM decode / TTFT benchmark.

    python scripts/measure_vllm.py --model /path/to/Qwen3-4B --batch 64 --input-len 64 --output-len 256
    python scripts/measure_vllm.py --model /path/to/Qwen3-4B --prefill-only --input-len 2048

Greedy, bf16 by default. Prints a RESULT_JSON line for progress ingestion.

Decode timing (not --prefill-only)
----------------------------------
Do **not** report ``wall(generate(N)) / N``. That folds prefill into every
decode step and inflates ms/step by ~7% (B=1, in=2048, out=64) to >200%
(B=64) — favouring enginetailor in the paper anchor table.

Instead measure median full generate (N tokens) and median TTFT
(generate 1 token) on the same prompts, then:

    decode_ms/step = 1e3 * (full − ttft) / (N − 1)

which isolates the steady-state decode steps. Aggregation uses **median of
``--repeats``** (default 5), never min-of-3.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time


def _median(samples: list[float]) -> float:
    return float(statistics.median(samples))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--input-len", type=int, default=64)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--prefill-only",
        action="store_true",
        help="measure TTFT/prefill as generate-one-token wall time",
    )
    args = ap.parse_args()

    # vLLM 0.25.0 tool_parsers imports NamespaceTool, removed in openai 2.6.
    # Offline inference never uses it; inject a stub so the import path resolves.
    try:
        import openai.types.responses as _otr
    except ModuleNotFoundError:
        _otr = None
    if _otr is not None and not hasattr(_otr, "NamespaceTool"):
        class NamespaceTool:  # pragma: no cover - import compatibility shim
            pass

        _otr.NamespaceTool = NamespaceTool

    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt

    print(
        f"=== vLLM batch={args.batch} in={args.input_len} out={args.output_len} "
        f"dtype={args.dtype} ===",
        flush=True,
    )
    # Prefix caching would make later repeats' prefill look free and further
    # distort (full − ttft) / (N − 1). Always off for this harness.
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=False,
        max_model_len=args.input_len + args.output_len + 32,
        disable_log_stats=True,
        enable_prefix_caching=False,
    )

    prompts = [
        TokensPrompt(prompt_token_ids=list(range(1000, 1000 + args.input_len)))
        for _ in range(args.batch)
    ]
    timed_tokens = 1 if args.prefill_only else args.output_len
    sp = SamplingParams(temperature=0.0, max_tokens=timed_tokens, ignore_eos=True)
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    def _wall(sampling: SamplingParams) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    # Warmup (not scored)
    llm.generate(prompts, sampling_params=sp, use_tqdm=False)
    if not args.prefill_only and args.output_len > 1:
        llm.generate(prompts, sampling_params=sp_ttft, use_tqdm=False)
    torch.cuda.synchronize()

    if args.prefill_only:
        samples = [_wall(sp) for _ in range(args.repeats)]
        best = _median(samples)
        row = {
            "stack": "vllm",
            "config": "default",
            "gate": "n/a",
            "version": getattr(vllm, "__version__", "?"),
            "dtype": args.dtype,
            "batch": args.batch,
            "input_len": args.input_len,
            "output_len": 1,
            "metric": "prefill_ms",
            "ms": best * 1e3,
            "tok_s": args.batch * args.input_len / best,
            "repeats": args.repeats,
            "agg": "median",
            "samples_ms": [s * 1e3 for s in samples],
        }
        print(
            f"RESULT batch={args.batch} ttft={best*1e3:.1f} ms "
            f"prefill={row['tok_s']:.1f} tok/s (median of {args.repeats})",
            flush=True,
        )
        print("RESULT_JSON " + json.dumps(row, sort_keys=True))
        return 0

    if args.output_len < 2:
        raise SystemExit("decode mode needs --output-len >= 2 (use --prefill-only for N=1)")

    full_samples = []
    ttft_samples = []
    for _ in range(args.repeats):
        # Pair TTFT and full on consecutive iterations so the median subtract
        # is same-day / same-load comparable.
        ttft_samples.append(_wall(sp_ttft))
        full_samples.append(_wall(sp))

    full = _median(full_samples)
    ttft = _median(ttft_samples)
    decode_wall = (full - ttft) / (args.output_len - 1)
    if decode_wall <= 0:
        raise SystemExit(
            f"non-positive decode wall after TTFT subtract: full={full:.6f}s "
            f"ttft={ttft:.6f}s out={args.output_len}"
        )

    total_out = args.batch * args.output_len
    ms_per_step = decode_wall * 1e3
    # Aggregate tok/s from decode-only wall over (N-1) steps ≈ steady-state;
    # report vs full N for ledger continuity, using decode_wall * N as denom.
    agg_tok_s = total_out / (decode_wall * args.output_len)
    row = {
        "stack": "vllm",
        "config": "default",
        "gate": "n/a",
        "version": getattr(vllm, "__version__", "?"),
        "dtype": args.dtype,
        "batch": args.batch,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "metric": "decode_ms_step",
        "ms_step": ms_per_step,
        "ms_tok": ms_per_step,
        "tok_s": agg_tok_s,
        "per_seq_tok_s": agg_tok_s / args.batch,
        "repeats": args.repeats,
        "agg": "median",
        "method": "full_minus_ttft_over_n_minus_1",
        "full_ms": full * 1e3,
        "ttft_ms": ttft * 1e3,
        "full_samples_ms": [s * 1e3 for s in full_samples],
        "ttft_samples_ms": [s * 1e3 for s in ttft_samples],
    }
    print(
        f"RESULT batch={args.batch} full={full*1e3:.1f} ms ttft={ttft*1e3:.1f} ms "
        f"ms/step={ms_per_step:.3f} (median, full−ttft)/(N−1) "
        f"agg={agg_tok_s:.1f} tok/s per-seq={agg_tok_s/args.batch:.1f} tok/s",
        flush=True,
    )
    print("RESULT_JSON " + json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
