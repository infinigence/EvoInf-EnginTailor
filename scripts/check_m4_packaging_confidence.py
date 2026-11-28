"""One preregistered 20-pair packaging confirmation set, never an old-task retry.

Run directly without an outer Metal lock. Two independently collected complete
sets are required by the campaign; this helper judges only one. The Student-t
bound concerns the mean log ratio under its sampling assumptions, not the worst
individual pair, and does not prove that historical timing noise caused a STOP.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_m4_packaging as original

clean_commit = original.clean_commit
LOCK = original.LOCK
ORDERS = ("AB", "BA") * 10
PAIR_COUNT = 20
# NIST df=19, probability .95 table rounds to 1.729:
# https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
# Independently checked with installed SciPy 1.17.1: t.ppf(.95,19)
# = 1.7291328115213687; t.cdf(value below,19) = .9499999999999997.
T_CRITICAL = 1.729132811521367


def decide(ratios):
    if len(ratios) != PAIR_COUNT or not all(original.positive(x) for x in ratios):
        raise ValueError("exactly 20 finite positive paired ratios are required")
    logs = [math.log(x) for x in ratios]
    mean = statistics.fmean(logs)
    stdev = statistics.stdev(logs)
    upper_log = mean + T_CRITICAL * stdev / math.sqrt(PAIR_COUNT)
    upper = math.exp(upper_log) if upper_log <= math.log(sys.float_info.max) else None
    median = statistics.median(ratios)
    median_pass = median <= 1.01
    bound_pass = upper is not None and upper <= 1.02
    return {"status": "pass" if median_pass and bound_pass else "fail",
            "ratios": list(ratios), "median_ratio": median,
            "maximum_ratio_observed": max(ratios), "log_ratios": logs,
            "mean_log_ratio": mean, "sample_stdev_log_ratio": stdev,
            "geometric_mean_ratio": math.exp(mean),
            "upper_mean_log_ratio_95": upper_log,
            "upper_geometric_mean_ratio_95": upper,
            "median_pass": median_pass, "confidence_bound_pass": bound_pass}


def run_set(baseline, candidate, output):
    roots = {"A": Path(baseline).resolve(), "B": Path(candidate).resolve()}
    if roots["A"] == roots["B"]:
        raise ValueError("baseline and candidate must be separate worktrees")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    helpers = {str(Path(p).resolve()): original.digest(p)
               for p in (__file__, original.__file__)}
    report = {"schema": "enginetailor.m4_packaging_confirmation.v1", "status": "fail",
              "started_unix": time.time(), "arms": [], "pairs": [], "orders": ORDERS,
              "worktrees": {k: str(v) for k, v in roots.items()},
              "protocol": {"workload": original.WORKLOAD, "warmup": 2, "repeats": 5,
                  "timed_decode_tokens": 127, "paired_blocks": PAIR_COUNT,
                  "median_ratio_limit": 1.01, "upper_geometric_mean_ratio_95_limit": 1.02,
                  "confidence": 0.95, "tail": "one-sided upper", "df": 19,
                  "t_critical": T_CRITICAL, "individual_ratio_limit": None,
                  "retries": 0, "excluded_pairs": 0, "required_independent_sets": 2},
              "command": [sys.executable, *original.COMMAND], "lock": str(LOCK),
              "helper_sha256": helpers[str(Path(__file__).resolve())],
              "original_helper_sha256": helpers[str(Path(original.__file__).resolve())]}

    def save():
        temporary = output / "report.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(output / "report.json")

    descriptor = None
    try:
        pins = {arm: clean_commit(root) for arm, root in roots.items()}
        if pins["A"] == pins["B"]:
            raise ValueError("baseline and candidate source commits must differ")
        report["source_commits"] = pins

        def verify_sources():
            if any(clean_commit(root) != pins[key] for key, root in roots.items()):
                raise ValueError("source moved during confirmation")
            if any(original.digest(path) != expected for path, expected in helpers.items()):
                raise ValueError("measurement helper changed during confirmation")

        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        env.update(PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        report["environment"] = {key: env[key] for key in
            ("PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
             "ENGINETAILOR_MODEL_DIR", "SDKROOT") if key in env}
        save()
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        report["lock_acquired_unix"] = time.time()
        common = None
        for block, order in enumerate(ORDERS, 1):
            measurements = {}
            for arm in order:
                verify_sources()
                log = output / f"block-{block:02}-{arm}.log"
                item = {"block": block, "arm": arm, "source_commit": pins[arm],
                        "started_unix": time.time(), "log": log.name}
                report["arms"].append(item)
                save()
                try:
                    with log.open("x") as stream:
                        result = subprocess.run([sys.executable, *original.COMMAND], cwd=roots[arm],
                            env=env, stdout=stream, stderr=subprocess.STDOUT,
                            pass_fds=(descriptor,), timeout=1800, check=False)
                    item["returncode"] = result.returncode
                finally:
                    item["ended_unix"] = time.time()
                    if log.exists():
                        item["log_sha256"] = original.digest(log)
                    save()
                verify_sources()
                if result.returncode:
                    raise ValueError(f"benchmark failed: {log.name} exit={result.returncode}")
                row = original.parse_benchmark(log.read_text())
                json.dumps(row, allow_nan=False)  # reject nonfinite diagnostic fields too
                item["benchmark"] = row
                current = original.identity(row)
                if common is None:
                    common = current
                elif current != common:
                    raise ValueError("hardware/packages/snapshot/dtypes changed across arms")
                measurements[arm] = row["metric"]["median_ms_per_token"]
                save()
            ratio = measurements["B"] / measurements["A"]
            if not original.positive(ratio):
                raise ValueError("paired ratio is not finite and positive")
            report["pairs"].append({"block": block, "order": order,
                "baseline_ms": measurements["A"], "candidate_ms": measurements["B"],
                "ratio": ratio})
            save()
        verify_sources()
        report.update(decide([pair["ratio"] for pair in report["pairs"]]))
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "fail"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # Closing, not LOCK_UN, retains an orphan child's inherited device lock.
        if descriptor is not None:
            os.close(descriptor)
        report["ended_unix"] = time.time()
        save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-worktree", required=True)
    parser.add_argument("--candidate-worktree", required=True)
    parser.add_argument("--output", required=True, help="fresh directory, never reused")
    args = parser.parse_args(argv)
    report = run_set(args.baseline_worktree, args.candidate_worktree, args.output)
    print(json.dumps({"status": report["status"], "output": args.output,
                      "error": report.get("error")}))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
