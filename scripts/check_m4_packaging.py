"""One fixed M4 packaging A/B set; run twice independently for acceptance.

Run directly, never inside another Metal-lock command. This checks the paired
latency guard only; source closure, numerical and semantic gates remain required.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate.semantic_compare import clean_commit

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
COMMAND = ("-m", "enginetailor.models.mlx.bench_m4", "--candidate-variant=fusion")
LOCK = Path("~/.cache/enginetailor/metal-measure.lock").expanduser()
WORKLOAD = {"batch": 1, "mode": "greedy_no_think", "prompt_tokens": 512,
            "steps": 128, "max_context": 2048}
ORDERS = ("AB", "BA", "AB", "BA", "AB")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def parse_benchmark(log):
    lines = [line[len("BENCHMARK_JSON "):] for line in log.splitlines()
             if line.startswith("BENCHMARK_JSON ")]
    if len(lines) != 1:
        raise ValueError("expected exactly one BENCHMARK_JSON record")
    row = json.loads(lines[0])
    if row.get("schema") != "enginetailor.mlx_decode_benchmark.v1" or row.get("workload") != WORKLOAD:
        raise ValueError("benchmark schema/workload mismatch")
    metric = row["metric"]
    samples = metric.get("samples_ms_per_token", [])
    if (metric.get("name") != "synchronized_decode_ms_per_token"
            or metric.get("direction") != "lower" or len(samples) != 5
            or not all(positive(x) for x in samples)
            or metric.get("warmup") != 2 or metric.get("timed_decode_tokens") != 127):
        raise ValueError("invalid metric/sample protocol")
    median = statistics.median(samples)
    if (not positive(metric.get("median_ms_per_token"))
            or not positive(metric.get("tokens_per_second"))
            or not math.isclose(metric["median_ms_per_token"], median, rel_tol=1e-12)
            or not math.isclose(metric["tokens_per_second"], 1000 / median, rel_tol=1e-12)):
        raise ValueError("reported aggregate does not match raw samples")
    env = row["environment"]
    model = env["model"]
    weights = model.get("safetensors_weight_dtypes", {})
    runtime = env.get("runtime_weight_dtypes", {})
    if (set(weights) != {"BF16"} or set(runtime) != {"bfloat16"}
            or not positive(runtime["bfloat16"])
            or not positive(weights["BF16"].get("tensor_count"))
            or not positive(weights["BF16"].get("element_count"))):
        raise ValueError("benchmark requires actual BF16 snapshot and loaded parameters")
    if (env.get("mlx_variant") != "fusion"
            or model.get("repo") != "Qwen/Qwen3-0.6B"
            or model.get("revision") != REVISION
            or model.get("requested_revision") != REVISION
            or not re.fullmatch(r"[0-9a-f]{64}", str(model.get("manifest_sha256", "")))
            or not model.get("manifest_algorithm") or not model.get("identity_policy")
            or not positive(model.get("snapshot_size_bytes"))
            or not positive(model.get("manifest_file_count"))):
        raise ValueError("snapshot/selection identity mismatch")
    if ("Apple M4" not in json.dumps(env.get("mlx_device", {}))
            or not env.get("python") or not env.get("platform")
            or any(not env.get("packages", {}).get(p) for p in ("mlx", "mlx-lm", "tokenizers"))):
        raise ValueError("missing M4 hardware/package identity")
    return row


def identity(row):
    env = dict(row["environment"])
    model = dict(env["model"])
    model.pop("path", None)  # identical contents may reside at different paths
    env["model"] = model
    return env


def decide(ratios):
    if len(ratios) != 5 or not all(positive(x) for x in ratios):
        raise ValueError("five finite positive paired ratios are required")
    median, maximum = statistics.median(ratios), max(ratios)
    return {"status": "pass" if median <= 1.01 and maximum <= 1.03 else "fail",
            "ratios": ratios, "median_ratio": median, "maximum_ratio": maximum}


def run_set(baseline, candidate, output):
    roots = {"A": Path(baseline).resolve(), "B": Path(candidate).resolve()}
    if roots["A"] == roots["B"]:
        raise ValueError("baseline and candidate must be separate worktrees")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "enginetailor.m4_packaging_pairs.v1", "status": "fail",
              "started_unix": time.time(), "arms": [], "orders": ORDERS,
              "worktrees": {k: str(v) for k, v in roots.items()},
              "protocol": {"workload": WORKLOAD, "warmup": 2, "repeats": 5,
                           "timed_decode_tokens": 127, "median_ratio_limit": 1.01,
                           "individual_ratio_limit": 1.03, "retries": 0},
              "command": [sys.executable, *COMMAND], "lock": str(LOCK),
              "helper_sha256": digest(__file__)}
    descriptor = None
    try:
        pins = {arm: clean_commit(root) for arm, root in roots.items()}
        if pins["A"] == pins["B"]:
            raise ValueError("baseline and candidate source commits must differ")
        report["source_commits"] = pins
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        env.update(PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        report["environment"] = {key: env[key] for key in
            ("PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
             "ENGINETAILOR_MODEL_DIR", "SDKROOT") if key in env}
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        report["lock_acquired_unix"] = time.time()
        common = None
        ratios = []
        for block, order in enumerate(ORDERS, 1):
            measurements = {}
            for arm in order:
                if any(clean_commit(root) != pins[key] for key, root in roots.items()):
                    raise ValueError("source moved before measurement")
                log = output / f"block-{block}-{arm}.log"
                item = {"block": block, "arm": arm, "source_commit": pins[arm],
                        "started_unix": time.time(), "log": log.name}
                report["arms"].append(item)
                try:
                    with log.open("x") as stream:
                        result = subprocess.run([sys.executable, *COMMAND], cwd=roots[arm],
                            env=env, stdout=stream, stderr=subprocess.STDOUT,
                            pass_fds=(descriptor,), timeout=1800, check=False)
                    item["returncode"] = result.returncode
                finally:
                    item["ended_unix"] = time.time()
                    if log.exists():
                        item["log_sha256"] = digest(log)
                if any(clean_commit(root) != pins[key] for key, root in roots.items()):
                    raise ValueError("source moved during measurement")
                if result.returncode:
                    raise ValueError(f"benchmark failed: {log.name} exit={result.returncode}")
                row = parse_benchmark(log.read_text())
                item["benchmark"] = row
                current = identity(row)
                if common is None:
                    common = current
                elif current != common:
                    raise ValueError("hardware/packages/snapshot/dtypes changed across arms")
                measurements[arm] = row["metric"]["median_ms_per_token"]
            ratios.append(measurements["B"] / measurements["A"])
        report.update(decide(ratios))
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # Do not LOCK_UN: an orphan benchmark retains the inherited descriptor.
        if descriptor is not None:
            os.close(descriptor)
        report["ended_unix"] = time.time()
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-worktree", required=True)
    parser.add_argument("--candidate-worktree", required=True)
    parser.add_argument("--output", required=True, help="must not already exist")
    args = parser.parse_args(argv)
    report = run_set(args.baseline_worktree, args.candidate_worktree, args.output)
    print(json.dumps({"status": report["status"], "output": args.output,
                      "error": report.get("error")}))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
