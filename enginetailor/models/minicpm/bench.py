"""Fixed-reference request timing; loading is outside the measured interval."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

from .contract import CATEGORIES, REFERENCE_PATH, ROOT, SUITE_PATH, sha256_file, validate_corpus


def geometric_mean(values):
    if not values or any(v <= 0 or not math.isfinite(v) for v in values):
        raise ValueError("timings must be positive finite values")
    return math.exp(statistics.mean(math.log(v) for v in values))


def summarize(rows):
    ids = list(dict.fromkeys(row["id"] for row in rows))
    cases = []
    for identifier in ids:
        samples = [row for row in rows if row["id"] == identifier]
        cases.append({"id": identifier, "category": samples[0]["category"],
                      "latency_ms": statistics.median(row["latency_ms"] for row in samples),
                      "ttft_ms": statistics.median(row["ttft_ms"] for row in samples),
                      "decode_ms_per_token": statistics.median(row["decode_ms_per_token"] for row in samples)})
    categories = {category: geometric_mean([c["latency_ms"] for c in cases if c["category"] == category])
                  for category in CATEGORIES}
    return {"category_geomean_latency_ms": geometric_mean(list(categories.values())),
            "category_latency_ms": categories, "cases": cases}


def measure_case(engine, case):
    engine.synchronize()
    started = time.perf_counter()
    session = engine.new_session()
    session.prefill_top1(case["prompt_token_ids"])
    engine.synchronize()
    prefetched = time.perf_counter()
    for token in case["token_ids"][:-1]:
        session.decode_top1(token)
    engine.synchronize()
    finished = time.perf_counter()
    del session
    decode_tokens = len(case["token_ids"]) - 1
    return {"id": case["id"], "language": case["language"], "category": case["category"],
            "prompt_tokens": len(case["prompt_token_ids"]), "output_tokens": len(case["token_ids"]),
            "latency_ms": (finished - started) * 1000,
            "ttft_ms": (prefetched - started) * 1000,
            "decode_ms_per_token": (finished - prefetched) * 1000 / max(decode_tokens, 1)}


def run(snapshot, *, variant="candidate", repeats=5, output=None):
    if repeats < 1:
        raise ValueError("at least one measurement repeat is required")
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snapshot)
    from .engine import Engine
    engine = Engine(snapshot, variant=variant)
    rows = []
    try:
        for case in corpus["cases"]:
            measure_case(engine, case)  # one unreported warmup per actual shape
        engine.mx.reset_peak_memory()
        for repetition in range(repeats):
            # Reverse every other pass to reduce temperature/order coupling.
            for case in corpus["cases"][::1 if repetition % 2 == 0 else -1]:
                row = {"repeat": repetition, **measure_case(engine, case)}
                rows.append(row)
                print(json.dumps(row), flush=True)
        peak = engine.mx.get_peak_memory()
    finally:
        engine.close()
    result = {"schema_version": 1, "variant": variant, "mode": "cold-prefill",
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "reference_sha256": sha256_file(REFERENCE_PATH), "suite_sha256": corpus["suite_sha256"],
              "snapshot_manifest_sha256": corpus["snapshot"]["manifest_sha256"],
              "repeats": repeats, "peak_mlx_memory_bytes": peak,
              "trajectory": "frozen-original", **summarize(rows), "samples": rows}
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--candidate-variant", choices=("public", "candidate"), default="candidate")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.snapshot:
        parser.error("--snapshot or ENGINETAILOR_MODEL_DIR is required")
    run(args.snapshot, variant=args.candidate_variant, repeats=args.repeats, output=args.output)


if __name__ == "__main__":
    main()
