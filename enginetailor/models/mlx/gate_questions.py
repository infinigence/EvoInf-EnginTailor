"""Trusted BF16 Qwen3-0.6B MLX gate on frozen bilingual real questions.

Numerical correctness is measured only on the real-question trajectories from
the unchanged PyTorch/MPS oracle. The existing engineering prompt is used only
for the fixed synchronized decode latency measurement. Semantic comparison to
the campaign's original answers remains a separate required review.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Callable, Sequence

from .contracts import Agreement, DEFAULT_REPEATS, DEFAULT_WARMUP, MlxWorkload
from .runner import (
    MlxRunner, agreement, benchmark_decode, build_no_think_chat_ids,
    build_prompt_ids, environment_manifest, load_tokenizer, resolve_snapshot,
    teacher_forced_predictions,
)


SUITE_PATH = Path(__file__).resolve().parents[3] / "targets/qwen3-06b-m4-bf16/optimization-qa.json"
# Owner-reviewed fixture bytes; an ordinary candidate cannot move this bar.
SUITE_SHA256 = "502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a"
LANGUAGES = ("zh", "en")
CASES_PER_LANGUAGE = 8
MIN_LANGUAGE_COMPARISONS = 50
QUESTION_MAX_NEW_TOKENS = 160
QUESTION_MAX_CONTEXT = 2048
CANDIDATE_VARIANTS = ("public", "fusion", "compile-seams")


@dataclass(frozen=True)
class QuestionCase:
    id: str
    language: str
    question: str


@dataclass(frozen=True)
class ReferenceQuestion:
    case: QuestionCase
    prompt_ids: tuple[int, ...]
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class QuestionResults:
    cases: tuple[tuple[QuestionCase, Agreement], ...]
    aggregate: Agreement
    languages: tuple[tuple[str, Agreement], ...]

    @property
    def passed(self) -> bool:
        return (
            self.aggregate.passed
            and len(self.cases) == len(LANGUAGES) * CASES_PER_LANGUAGE
            and all(
                result.total >= MIN_LANGUAGE_COMPARISONS and result.passed
                for _language, result in self.languages
            )
        )

    @property
    def control_convicted(self) -> bool:
        return (
            len(self.cases) == len(LANGUAGES) * CASES_PER_LANGUAGE
            and not self.aggregate.passed
            and all(
                result.total >= MIN_LANGUAGE_COMPARISONS and not result.passed
                for _language, result in self.languages
            )
        )


def load_suite() -> tuple[QuestionCase, ...]:
    raw = SUITE_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SUITE_SHA256:
        raise ValueError(f"real-question fixture SHA256 mismatch: {digest}")
    suite = json.loads(raw)
    if (suite.get("schema_version") != 1
            or suite.get("max_new_tokens") != QUESTION_MAX_NEW_TOKENS
            or suite.get("max_context") != QUESTION_MAX_CONTEXT):
        raise ValueError("real-question fixture has incompatible frozen generation bounds")
    cases = tuple(
        QuestionCase(row["id"], row["language"], row["question"])
        for row in suite["cases"]
    )
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("real-question ids must be unique")
    if len(cases) != len(LANGUAGES) * CASES_PER_LANGUAGE or any(
        sum(case.language == language for case in cases) != CASES_PER_LANGUAGE
        for language in LANGUAGES
    ):
        raise ValueError("real-question fixture requires eight Chinese and eight English cases")
    if any(not case.id or not case.question.strip() for case in cases):
        raise ValueError("real-question ids and questions must be nonempty")
    return cases


def evaluate_questions(
    session_factory: Callable,
    references: Sequence[ReferenceQuestion],
    *,
    corrupt: bool = False,
) -> QuestionResults:
    if len(references) != len(LANGUAGES) * CASES_PER_LANGUAGE or any(
        sum(row.case.language == language for row in references) != CASES_PER_LANGUAGE
        for language in LANGUAGES
    ):
        raise ValueError("reference trajectories require all sixteen bilingual real questions")
    if len({row.case.id for row in references}) != len(references):
        raise ValueError("reference question ids must be unique")
    results = tuple(
        (row.case, agreement(
            teacher_forced_predictions(session_factory, row.prompt_ids, row.tokens,
                                       corrupt=corrupt),
            row.tokens,
        ))
        for row in references
    )
    aggregate = Agreement(sum(result.agree for _, result in results),
                          sum(result.total for _, result in results))
    languages = tuple(
        (language, Agreement(
            sum(result.agree for case, result in results if case.language == language),
            sum(result.total for case, result in results if case.language == language),
        ))
        for language in LANGUAGES
    )
    return QuestionResults(results, aggregate, languages)


def _reference_questions(snapshot, tokenizer, cases) -> tuple[ReferenceQuestion, ...]:
    import torch

    from enginetailor.models.qwen3.loader import load_qwen3
    from enginetailor.models.qwen3.model import Qwen3
    from enginetailor.models.qwen3.reference_generation import reference_answer

    if not torch.backends.mps.is_available():
        raise RuntimeError("real-question gate requires PyTorch/MPS on the fixed Apple target")
    eos = json.loads((snapshot.path / "generation_config.json").read_text())["eos_token_id"]
    eos_ids = {int(token) for token in (eos if isinstance(eos, list) else [eos])}
    if not eos_ids:
        raise ValueError("the immutable checkpoint must declare EOS token ids")
    torch.mps.empty_cache()
    started = time.perf_counter()
    cfg, weights = load_qwen3(str(snapshot.path), device="mps", dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, "mps")
    try:
        references = []
        for case in cases:
            prompt = tuple(build_no_think_chat_ids(tokenizer, case.question))
            if len(prompt) + QUESTION_MAX_NEW_TOKENS > QUESTION_MAX_CONTEXT:
                raise ValueError(f"real question {case.id} exceeds frozen context")
            tokens = tuple(reference_answer(model, prompt, QUESTION_MAX_NEW_TOKENS,
                                            QUESTION_MAX_CONTEXT, eos_ids))
            if not tokens:
                raise ValueError(f"empty oracle trajectory for {case.id}")
            references.append(ReferenceQuestion(case, prompt, tokens))
            print(f"reference_question id={case.id} language={case.language} "
                  f"prompt_tokens={len(prompt)} output_tokens={len(tokens)}", flush=True)
        torch.mps.synchronize()
        print(f"reference_ready backend=PyTorch/MPS requests={len(references)} "
              f"seconds={time.perf_counter() - started:.3f}", flush=True)
        return tuple(references)
    finally:
        # Integer trajectories alone survive; the two complete models never
        # need to be resident together in the 16-GiB unified-memory target.
        del model, weights, cfg
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _print_results(results: QuestionResults, *, control: bool) -> None:
    prefix = "negative_" if control else ""
    for case, result in results.cases:
        print(f"stage={prefix}real_question id={case.id} language={case.language} "
              f"agree={result.agree} total={result.total} "
              f"percent={100 * result.ratio:.3f}")
    for language, result in results.languages:
        passed = result.passed and result.total >= MIN_LANGUAGE_COMPARISONS
        print(f"stage={prefix}real_questions language={language} agree={result.agree} "
              f"total={result.total} percent={100 * result.ratio:.3f} threshold=98.0 "
              f"minimum_comparisons={MIN_LANGUAGE_COMPARISONS} "
              f"{'PASS' if passed else 'FAIL'}")
    result = results.aggregate
    print(f"stage={prefix}real_questions aggregate=true agree={result.agree} "
          f"total={result.total} percent={100 * result.ratio:.3f} threshold=98.0 "
          f"independent_requests={len(results.cases)} "
          f"{'PASS' if results.passed else 'FAIL'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-variant", choices=CANDIDATE_VARIANTS, default="fusion")
    parser.add_argument("--negative-control", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = load_suite()
    workload = MlxWorkload().validate()
    snapshot = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snapshot)
    print("enginetailor :: bilingual real-question MLX/Metal correctness gate", flush=True)
    print(json.dumps(environment_manifest(snapshot, mlx_variant=args.candidate_variant), sort_keys=True))
    print(f"correctness_suite_sha256={SUITE_SHA256} cases={len(cases)} "
          "teacher_forcing=PyTorch/MPS semantic_review=separate_required_review", flush=True)
    references = _reference_questions(snapshot, tokenizer, cases)
    runner = MlxRunner(snapshot, variant=args.candidate_variant)
    try:
        results = evaluate_questions(runner.new_session, references, corrupt=args.negative_control)
        _print_results(results, control=args.negative_control)
        if args.negative_control:
            if results.control_convicted:
                print("CONTROL PASS: corrupted real-question predictions convicted in Chinese and English")
                return 0
            print("CONTROL FAIL: corruption escaped or real-question coverage was insufficient")
            return 1
        timing_prompt = build_prompt_ids(tokenizer, workload.prompt_tokens)
        timing = benchmark_decode(runner, timing_prompt, workload,
                                  warmup=DEFAULT_WARMUP, repeats=DEFAULT_REPEATS)
        print("timing_samples_ms_per_token=" + json.dumps(timing.samples_ms_per_token))
        print(f"timing_median_ms_per_token={timing.median_ms_per_token:.6f} "
              f"tokens_per_second={timing.tokens_per_second:.3f} "
              f"timed_decode_tokens={timing.timed_decode_tokens} "
              f"warmup={DEFAULT_WARMUP} repeats={DEFAULT_REPEATS} "
              "prompt_scope=engineering_timing_only")
        record = {
            "schema": "enginetailor.mlx_questions_gate.v1",
            "correctness": {
                "suite_sha256": SUITE_SHA256, "independent_requests": len(cases),
                "agree": results.aggregate.agree, "total": results.aggregate.total,
                "languages": {language: {"agree": result.agree, "total": result.total}
                              for language, result in results.languages},
                "passed": results.passed, "semantic_review": "separate_required_review",
            },
            "metric": {"name": "synchronized_decode_ms_per_token", "direction": "lower",
                       **timing.to_dict()},
            "workload": {"batch": 1, "prompt_tokens": workload.prompt_tokens,
                         "steps": workload.steps, "max_context": workload.max_context,
                         "prompt_scope": "engineering_timing_only"},
        }
        print("MEASUREMENT_JSON " + json.dumps(record, sort_keys=True))
        if results.passed:
            print(f"GATE PASS top1={results.aggregate.agree}/{results.aggregate.total} "
                  f"median_ms_per_token={timing.median_ms_per_token:.6f}")
            return 0
        print("GATE FAIL")
        return 1
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
