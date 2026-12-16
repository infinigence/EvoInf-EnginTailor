"""Trusted complete-answer OFF/ON comparison; no default-ON admission claim."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm.contract import (
    SUITE_PATH, canonical_hash, fixed_inputs, load_tokenizer, read_suite, sha256_file, snapshot_identity)
from enginetailor.models.minicpm.dspark_contract import (
    BLOCK_SIZE, DEFAULT_PROPOSALS, ORIGINAL_SHA256, REFERENCE_SHA256, SUPPORTED_PROPOSALS, draft_identity)
from enginetailor.models.minicpm.gate_dspark import clean_commit, runtime_modules


def summarize(rows):
    cases = sorted({r["id"] for r in rows})
    medians = {case: statistics.median(r["latency_ms"] for r in rows if r["id"] == case) for case in cases}
    categories = sorted({r["category"] for r in rows})
    category_values = []
    for category in categories:
        selected = {r["id"] for r in rows if r["category"] == category}
        category_values.append(math.exp(statistics.mean(math.log(medians[c]) for c in selected)))
    return {"equal_category_geomean_request_latency_ms": math.exp(statistics.mean(map(math.log, category_values))),
            "case_medians_ms": medians, "samples": len(rows)}


def compiler_counters(target):
    seams = getattr(target, "local_seams", None)
    if seams is None:
        return {}
    names = ("traces", "block_hits", "block_traces", "block_fallbacks", "step_hits",
             "step_traces", "step_fallbacks", "prefill_head_hits")
    return json.loads(json.dumps({name: getattr(seams, name) for name in names}))


def off_generate(engine, prompt, budget, eos):
    session = engine.new_session()
    started = time.perf_counter()
    token = session.prefill_top1(prompt)
    ttft = (time.perf_counter() - started) * 1000
    tokens = [token]
    while len(tokens) < budget and tokens[-1] not in eos:
        tokens.append(session.decode_top1(tokens[-1]))
    elapsed = (time.perf_counter() - started) * 1000
    return {"token_ids": tokens, "finish_reason": "eos" if tokens[-1] in eos else "length",
            "stats": {"ttft_ms": ttft, "proposal_calls": 0, "proposed_tokens": 0,
                      "accepted_proposals": 0, "verify_calls": 0, "fallback_calls": 0,
                      "timing_ms": {"prefill": ttft, "draft": 0, "verify": elapsed - ttft, "emit": 0}}}


def run(snapshot, draft_snapshot, output, *, runtime_worktree=CONTROL_ROOT, repeats=5,
        fixed64=False, proposals=DEFAULT_PROPOSALS):
    if repeats != 5:
        raise ValueError("comparison requires all five repetitions")
    if proposals not in SUPPORTED_PROPOSALS:
        raise ValueError("unsupported proposal count")
    source = clean_commit(Path(runtime_worktree))
    identity = draft_identity(draft_snapshot)
    snapshot_record = snapshot_identity(snapshot)
    suite = read_suite(SUITE_PATH)
    tokenizer = load_tokenizer(snapshot)
    inputs = fixed_inputs(suite, snapshot, tokenizer=tokenizer)
    budget = 64 if fixed64 else 256
    eos = [] if fixed64 else inputs["eos_token_ids"]
    engine_module, dspark = runtime_modules(runtime_worktree)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, arms = [], []
    receipt = {"schema_version": 1, "status": "failed", "source_commit": source,
               "benchmark_sha256": sha256_file(__file__), "reference_sha256": REFERENCE_SHA256,
               "original_sha256": ORIGINAL_SHA256, "suite_sha256": sha256_file(SUITE_PATH),
               "inputs_sha256": canonical_hash(inputs), "snapshot": snapshot_record, "draft": identity,
               "protocol": "fixed64 diagnostic" if fixed64 else "normal EOS max256",
               "proposals": proposals, "verify_width": proposals + 1,
               "repeats": repeats, "warmup": "whole16 suite before each measured arm",
               "speed_admission": False, "rows": rows, "arms": arms}
    try:
        for repeat in range(repeats):
            modes = ("off", "on") if repeat % 2 == 0 else ("on", "off")
            for mode in modes:
                prepared = time.perf_counter()
                runner = (engine_module.Engine(snapshot, variant="candidate") if mode == "off" else
                          dspark.DSparkEngine(snapshot, draft_snapshot, variant="candidate",
                                              block_size=BLOCK_SIZE, lookup=False, proposals=proposals))
                preparation_ms = (time.perf_counter() - prepared) * 1000
                mx = runner.mx if mode == "off" else runner.target_engine.mx
                preparation_peak = mx.get_peak_memory()
                if preparation_peak > 17179869184:
                    raise ValueError("model preparation exceeded16GiB")
                mx.reset_peak_memory()
                try:
                    arm = {"repeat": repeat, "mode": mode, "model_preparation_ms": preparation_ms,
                           "preparation_peak_upper_bound_bytes": preparation_peak,
                           "preparation_peak_scope": "process peak before reset; may include preceding arm",
                           "warmup": [], "peak_memory_bytes": None}
                    target = runner if mode == "off" else runner.target_engine
                    arm["compiler_cold"] = compiler_counters(target)
                    arms.append(arm)
                    for warmup in (True, False):
                        for case in inputs["cases"]:
                            started = time.perf_counter()
                            generated = (off_generate(runner, case["prompt_token_ids"], budget, eos) if mode == "off"
                                         else runner.generate(case["prompt_token_ids"], max_new_tokens=budget, eos_token_ids=eos))
                            tokens = generated["token_ids"]
                            if (not isinstance(tokens, list) or not 1 <= len(tokens) <= budget
                                    or any(type(t) is not int or not 0 <= t < 130560 for t in tokens)
                                    or any(t in eos for t in tokens[:-1])):
                                raise ValueError("comparison output violated token budget/EOS protocol")
                            reason = "eos" if tokens[-1] in eos else "length"
                            if generated.get("finish_reason") != reason or (reason == "length" and len(tokens) != budget):
                                raise ValueError("comparison answer stopped before the defined boundary")
                            text = tokenizer.decode(tokens, skip_special_tokens=False)
                            # Include native decoding in complete-answer wall latency.
                            latency_ms = (time.perf_counter() - started) * 1000
                            stats = generated["stats"]
                            for value in [stats.get("ttft_ms"), *(stats.get("timing_ms", {}).get(phase)
                                          for phase in ("prefill", "draft", "verify", "emit"))]:
                                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                                    raise ValueError("actual finite TTFT and all phase timings are required")
                            if stats["ttft_ms"] > latency_ms:
                                raise ValueError("TTFT exceeds complete-answer wall latency")
                            row = {"repeat": repeat, "mode": mode, "id": case["id"],
                                   "category": case["category"], "language": case["language"],
                                   "warmup": warmup, "latency_ms": latency_ms, "token_ids": tokens,
                                   "raw_text": text, "finish_reason": reason, "stats": stats,
                                   "ttft_ms": stats["ttft_ms"],
                                   "tpot_ms": (latency_ms - stats["ttft_ms"]) / (len(tokens) - 1) if len(tokens) > 1 else None,
                                   "output_sha256": canonical_hash({"token_ids": tokens, "raw_text": text, "finish_reason": reason})}
                            (arm["warmup"] if warmup else rows).append(row)
                            print(json.dumps(row, ensure_ascii=False), flush=True)
                        arm["compiler_after_warmup" if warmup else "compiler_after_measured"] = compiler_counters(target)
                    mx.synchronize()
                    arm["peak_memory_bytes"] = mx.get_peak_memory()
                    arm["lifecycle_peak_upper_bound_bytes"] = max(preparation_peak, arm["peak_memory_bytes"])
                    if arm["peak_memory_bytes"] > 17179869184:
                        raise ValueError("comparison exceeded16GiB")
                finally:
                    runner.close()
                (output / "comparison.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        if clean_commit(Path(runtime_worktree)) != source or snapshot_identity(snapshot) != snapshot_record:
            raise ValueError("source/target checkpoint changed during measurement")
        for mode in ("off", "on"):
            selected = [r for r in rows if r["mode"] == mode]
            if len(selected) != 80 or any(sum(r["id"] == c["id"] for r in selected) != 5 for c in inputs["cases"]):
                raise ValueError("full sixteen-by-five comparison coverage is required")
        on_rows = [r for r in rows if r["mode"] == "on"]
        if not sum(r["stats"].get("proposal_calls", 0) for r in on_rows):
            raise ValueError("ON comparison did not execute the official drafter")
        # Offered tokens per round are the arm's fingerprint: they prove the
        # selected count reached the loop rather than the built-in default.
        if any(r["stats"]["proposed_tokens"] != proposals * r["stats"]["proposal_calls"] for r in on_rows):
            raise ValueError("ON comparison did not run the selected proposal count")
        receipt.update(status="completed", summary={mode: summarize([r for r in rows if r["mode"] == mode])
                                                      for mode in ("off", "on")})
    finally:
        (output / "comparison.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        (output / "comparison.sha256").write_text(sha256_file(output / "comparison.json") + "\n")
    print("MEASUREMENT_JSON " + json.dumps(receipt["summary"], sort_keys=True), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--runtime-worktree", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fixed64", action="store_true")
    parser.add_argument("--proposals", type=int, default=DEFAULT_PROPOSALS, choices=SUPPORTED_PROPOSALS,
                        help="proposals offered per round; the target verifies this many plus one")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("target and official draft snapshots are required")
    run(args.snapshot, args.draft_snapshot, args.output, runtime_worktree=args.runtime_worktree,
        repeats=args.repeats, fixed64=args.fixed64, proposals=args.proposals)


if __name__ == "__main__":
    main()
