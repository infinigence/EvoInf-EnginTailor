"""Cross-framework Qwen3-0.6B acceptance gate for MLX/Metal.

The reference trajectory is always produced first by the unchanged PyTorch
``Qwen3.forward`` path on MPS.  The MLX candidate is then teacher-forced with
those exact tokens.  Loading the two runtimes sequentially keeps the peak below
the 16-GiB unified-memory budget while both still consume the same immutable
Hugging Face snapshot.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from typing import Sequence

from enginetailor.models.mlx.runner import (
    AGREE_THRESHOLD,
    DEFAULT_REPEATS,
    DEFAULT_WARMUP,
    Agreement,
    MlxRunner,
    MlxWorkload,
    Snapshot,
    add_workload_args,
    agreement,
    benchmark_decode,
    build_no_think_chat_ids,
    build_prompt_ids,
    build_split_prefill_cases,
    environment_manifest,
    greedy_tokens,
    load_tokenizer,
    negative_control_convicted,
    resolve_snapshot,
    sequential_batch_agreement,
    split_prefill_regression,
    teacher_forced_predictions,
    workload_from_args,
)

PROBE_PROMPT = "What is the capital of France?"
PROBE_EXPECT = "Paris"
PROBE_STEPS = 20
BATCH_ROWS = 4
BATCH_PROMPT_TOKENS = 64
# At least 50 aggregate comparisons are required for the 98% bar to tolerate
# one isolated faithful-rounding flip.  B=4 x 16 stays a small sequential
# regression while avoiding the accidental 100% bar of B=4 x 8.
BATCH_STEPS = 16


@dataclass(frozen=True)
class ReferenceEvidence:
    main_tokens: tuple[int, ...]
    batch_prompts: tuple[tuple[int, ...], ...]
    batch_tokens: tuple[tuple[int, ...], ...]
    split_prefill_prefix: tuple[int, ...]
    split_prefill_suffixes: tuple[tuple[int, ...], ...]
    split_prefill_top1: tuple[int, ...]
    load_seconds: float
    mps_peak_bytes: int | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Trusted PyTorch/MPS vs MLX/Metal Qwen3-0.6B gate"
    )
    add_workload_args(parser)
    parser.add_argument(
        "--negative-control",
        action="store_true",
        help="roll candidate logits by one id; succeed only when the gate rejects it",
    )
    return parser


def _agreement_line(stage: str, result: Agreement) -> str:
    verdict = "PASS" if result.passed else "FAIL"
    return (
        f"stage={stage} agree={result.agree} total={result.total} "
        f"percent={result.ratio * 100:.3f} threshold={AGREE_THRESHOLD * 100:.1f} "
        f"{verdict}"
    )


def _reference_evidence(
    snapshot: Snapshot,
    tokenizer,
    workload: MlxWorkload,
    prompt_ids: Sequence[int],
) -> ReferenceEvidence:
    """Run every needed oracle trajectory before MLX is resident."""

    import torch

    from enginetailor.models.qwen3.bench_graph import reference_trajectory
    from enginetailor.models.qwen3.loader import load_qwen3
    from enginetailor.models.qwen3.model import Qwen3

    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise RuntimeError("the TASK requires an available PyTorch MPS backend")
    device = "mps"
    torch.mps.empty_cache()
    reset_peak = getattr(torch.mps, "reset_peak_memory_stats", None)
    if reset_peak is not None:
        reset_peak()

    print(f"reference_load snapshot={snapshot.path}")
    t0 = time.perf_counter()
    cfg, weights = load_qwen3(
        str(snapshot.path), device=device, dtype=torch.bfloat16
    )
    model = Qwen3(cfg, weights, device)
    torch.mps.synchronize()
    load_seconds = time.perf_counter() - t0
    print(
        f"reference_ready backend=PyTorch/MPS "
        f"validated_snapshot_dtype={snapshot.precision} "
        f"load_dtype={str(torch.bfloat16)} load_seconds={load_seconds:.3f}"
    )

    main = tuple(
        reference_trajectory(
            model,
            torch.tensor(prompt_ids, dtype=torch.long, device=device),
            workload.steps,
            workload.max_context,
        )
    )
    batch_prompts = tuple(
        tuple(build_prompt_ids(tokenizer, BATCH_PROMPT_TOKENS, row=row + 1))
        for row in range(BATCH_ROWS)
    )
    batch_tokens = tuple(
        tuple(
            reference_trajectory(
                model,
                torch.tensor(prompt, dtype=torch.long, device=device),
                BATCH_STEPS,
                workload.max_context,
            )
        )
        for prompt in batch_prompts
    )
    split_prefix, split_suffixes = build_split_prefill_cases(tokenizer)
    split_top1 = tuple(
        reference_trajectory(
            model,
            torch.tensor(
                [*split_prefix, *suffix],
                dtype=torch.long,
                device=device,
            ),
            1,
            workload.max_context,
        )[0]
        for suffix in split_suffixes
    )
    torch.mps.synchronize()
    peak_fn = getattr(torch.mps, "driver_allocated_memory", None)
    mps_peak = int(peak_fn()) if peak_fn is not None else None

    # On a unified-memory machine keeping both complete model objects resident
    # is unnecessary pressure.  Only integer trajectories survive this point.
    del model, weights, cfg
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    return ReferenceEvidence(
        main_tokens=main,
        batch_prompts=batch_prompts,
        batch_tokens=batch_tokens,
        split_prefill_prefix=tuple(split_prefix),
        split_prefill_suffixes=tuple(tuple(x) for x in split_suffixes),
        split_prefill_top1=split_top1,
        load_seconds=load_seconds,
        mps_peak_bytes=mps_peak,
    )


def _positive_gate(
    runner: MlxRunner,
    tokenizer,
    workload: MlxWorkload,
    prompt_ids: Sequence[int],
    reference: ReferenceEvidence,
) -> bool:
    main_predictions = teacher_forced_predictions(
        runner.new_session, prompt_ids, reference.main_tokens
    )
    main_result = agreement(main_predictions, reference.main_tokens)
    print(_agreement_line("teacher_forced", main_result))

    batch_result = sequential_batch_agreement(
        runner.new_session,
        reference.batch_prompts,
        reference.batch_tokens,
    )
    print(
        _agreement_line("batch_sequential", batch_result)
        + f" rows={BATCH_ROWS} prompt_tokens={BATCH_PROMPT_TOKENS} "
        f"steps_per_row={BATCH_STEPS}"
    )

    split_prefill_result = split_prefill_regression(
        runner.new_session,
        reference.split_prefill_prefix,
        reference.split_prefill_suffixes,
        reference.split_prefill_top1,
    )
    print(
        f"stage=split_prefill_equivalence cases={split_prefill_result.cases} "
        f"full_equals_incremental={split_prefill_result.identical} "
        f"oracle_matches={split_prefill_result.oracle_matches} "
        f"cache_clone_reuse_tested=false "
        f"{'PASS' if split_prefill_result.passed else 'FAIL'}"
    )

    from enginetailor.models.qwen3.run import EOS_IDS

    probe_ids = build_no_think_chat_ids(tokenizer, PROBE_PROMPT)
    probe_tokens = greedy_tokens(
        runner.new_session, probe_ids, PROBE_STEPS, eos_ids=EOS_IDS
    )
    probe_text = tokenizer.decode(
        [token for token in probe_tokens if token not in EOS_IDS]
    ).strip()
    probe_pass = PROBE_EXPECT.lower() in probe_text.lower()
    print(
        f"stage=paris expected={PROBE_EXPECT!r} text={json.dumps(probe_text)} "
        f"{'PASS' if probe_pass else 'FAIL'}"
    )

    timing = benchmark_decode(
        runner,
        prompt_ids,
        workload,
        warmup=DEFAULT_WARMUP,
        repeats=DEFAULT_REPEATS,
    )
    print(
        "timing_samples_ms_per_token="
        + json.dumps([round(x, 6) for x in timing.samples_ms_per_token])
    )
    print(
        f"timing_median_ms_per_token={timing.median_ms_per_token:.6f} "
        f"tokens_per_second={timing.tokens_per_second:.3f} "
        f"timed_decode_tokens={timing.timed_decode_tokens} "
        f"warmup={DEFAULT_WARMUP} repeats={DEFAULT_REPEATS} "
        f"peak_memory_bytes={timing.peak_memory_bytes}"
    )

    passed = (
        main_result.passed
        and batch_result.passed
        and split_prefill_result.passed
        and probe_pass
        and len(timing.samples_ms_per_token) == DEFAULT_REPEATS
    )
    if passed:
        print(
            f"GATE PASS top1={main_result.agree}/{main_result.total} "
            f"median_ms_per_token={timing.median_ms_per_token:.6f}"
        )
    else:
        print("GATE FAIL")
    return passed


def _negative_control(
    runner: MlxRunner,
    prompt_ids: Sequence[int],
    reference: ReferenceEvidence,
) -> bool:
    main_result = agreement(
        teacher_forced_predictions(
            runner.new_session,
            prompt_ids,
            reference.main_tokens,
            corrupt=True,
        ),
        reference.main_tokens,
    )
    batch_result = sequential_batch_agreement(
        runner.new_session,
        reference.batch_prompts,
        reference.batch_tokens,
        corrupt=True,
    )
    print(_agreement_line("negative_teacher_forced", main_result))
    print(_agreement_line("negative_batch", batch_result))
    convicted = negative_control_convicted(main_result, batch_result)
    if convicted:
        print(
            "CONTROL PASS: deliberately rolled candidate logits were convicted "
            "by both teacher-forced stages"
        )
    else:
        print("CONTROL FAIL: the deliberately corrupted candidate escaped")
    return convicted


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workload = workload_from_args(args)
    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, workload.prompt_tokens)
    print("=" * 72)
    print("enginetailor :: Qwen3-0.6B MLX/Metal trusted gate")
    print("=" * 72)
    print(
        json.dumps(
            environment_manifest(snapshot, mlx_variant=args.mlx_variant),
            sort_keys=True,
        )
    )
    print(
        f"workload batch=1 greedy=/no_think prompt_tokens={len(prompt_ids)} "
        f"output_tokens={workload.steps} max_context={workload.max_context}"
    )
    reference = _reference_evidence(snapshot, tokenizer, workload, prompt_ids)
    print(
        f"reference_trajectories_ready main={len(reference.main_tokens)} "
        f"batch={len(reference.batch_tokens)}x{BATCH_STEPS} "
        "split_prefill_cases="
        f"{len(reference.split_prefill_suffixes)} "
        "cache_clone_reuse_tested=false"
    )

    runner = MlxRunner(snapshot, variant=args.mlx_variant)
    try:
        print(
            f"candidate_ready backend=MLX/Metal variant={runner.variant} "
            f"runtime_weight_dtypes={json.dumps(runner.weight_dtypes, sort_keys=True)} "
            f"load_seconds={runner.load_seconds:.3f} "
            f"memory_after_load={json.dumps(runner.memory_after_load, sort_keys=True)}"
        )
        if args.negative_control:
            return 0 if _negative_control(
                runner, prompt_ids, reference
            ) else 1
        return 0 if _positive_gate(
            runner, tokenizer, workload, prompt_ids, reference
        ) else 1
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
