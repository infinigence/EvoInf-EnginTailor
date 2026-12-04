"""Five alternating paired blocks of complete synchronized Clef requests."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import hashlib
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time


def run_child(argv, *, cwd, log, timeout_seconds):
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    with Path(log).open("x") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        previous = {}
        def forward(signum, _frame):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass
            except PermissionError:
                process.wait(timeout=2)
            raise SystemExit(128 + signum)
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[signum] = signal.signal(signum, forward)
        try:
            code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                process.wait(timeout=2)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError("model subprocess timeout: " + str(log))
        finally:
            try:
                if process.poll() is None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            process.wait(timeout=2)
                        process.wait(timeout=2)
            finally:
                for signum, handler in previous.items():
                    signal.signal(signum, handler)
        if code:
            raise RuntimeError(f"model subprocess exited {code}: {log}")


def measure_arm(checkout, inputs_path, output, repeats=1):
    # Direct-file child execution chooses exactly one source tree before any
    # enginetailor import. No other arm's model or Python globals are resident.
    sys.path.insert(0, str(checkout))
    from enginetailor.models.clef_flash import engine
    from enginetailor.models.clef_flash.contract import DEFAULT_SNAPSHOT, validate_record, validate_probabilities
    from enginetailor.models.clef_flash.run import predict
    import mlx.core as mx

    if Path(engine.__file__).resolve().parent != checkout / "enginetailor/models/clef_flash":
        raise ValueError("benchmark imported another checkout's engine")
    inputs = json.loads(inputs_path.read_text())
    model, identity = engine.load(DEFAULT_SNAPSHOT)
    results = []
    for case in inputs:
        record = validate_record(case["record"])
        for _ in range(2):
            probabilities = predict(model, record)["probabilities"]
            mx.synchronize()
            validate_probabilities(record, probabilities)
        for repeat in range(repeats):
            mx.reset_peak_memory()
            mx.synchronize()
            started = time.perf_counter_ns()
            result = predict(model, record)
            mx.synchronize()
            milliseconds = (time.perf_counter_ns() - started) / 1e6
            probabilities = result["probabilities"]
            validate_probabilities(record, probabilities)
            encoded = json.dumps(result["encoded"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            if hashlib.sha256(encoded).hexdigest() != case["encoded_sha256"]:
                raise ValueError("timed request input encoding differs from the frozen original")
            results.append({"id": case["id"], "stratum": case["stratum"], "milliseconds": milliseconds,
                            "repeat": repeat, "encoded_sha256": hashlib.sha256(encoded).hexdigest(),
                            "probabilities": probabilities, "peak": mx.get_peak_memory(),
                            "active": mx.get_active_memory(), "cache": mx.get_cache_memory()})
            print("MEASURED", case["id"], milliseconds, flush=True)
    with output.open("x") as stream:
        json.dump({"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
                   "samples": results, "geomean_ms": math.exp(statistics.mean(math.log(r["milliseconds"]) for r in results)),
                   "runtime_identity": identity}, stream, ensure_ascii=False, indent=2)


@contextmanager
def baseline_tree(repo, commit):
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("benchmark baseline requires one exact commit")
    temporary = Path(tempfile.mkdtemp(prefix="clef-paired-base-"))
    checkout = temporary / "source"
    subprocess.run(["git", "worktree", "add", "--detach", str(checkout), commit], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    try:
        yield checkout
    finally:
        subprocess.run(["git", "worktree", "remove", str(checkout)], cwd=repo, check=True)
        temporary.rmdir()


def paired(repo, baseline_commit, output_dir, *, require_gain=True):
    from .contract import sha256
    from .protocol_contract import CAMPAIGN_PATH, data_path, load_experiment, remaining_seconds, source_commit, validate_environment
    from .review import top_label

    candidate_commit = source_commit(repo)
    validate_environment()
    cases, _, original = load_experiment()
    by_id = {c["id"]: c for c in cases}
    originals = {r["id"]: r for r in original}
    selection = json.loads(data_path(CAMPAIGN_PATH + "/bootstrap/timing-suite.json").read_text())
    calibration_path = data_path(CAMPAIGN_PATH + "/bootstrap/aa-calibration.json")
    calibration = json.loads(calibration_path.read_text())
    output_dir.mkdir(exist_ok=False)
    inputs_path = output_dir / "inputs.json"
    inputs = [{"id": s["id"], "record": by_id[s["id"]]["record"], "stratum": s["stratum"],
               "encoded_sha256": hashlib.sha256(json.dumps(originals[s["id"]]["encoded"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()} for s in selection["cases"]]
    inputs_path.write_text(json.dumps(inputs, ensure_ascii=False))
    blocks = []
    with baseline_tree(repo, baseline_commit) as base:
        for index, order in enumerate(("AB", "BA", "AB", "BA", "AB")):
            arms = {}
            for side in order:
                checkout = base if side == "A" else repo
                path = output_dir / f"block-{index}-{side}.json"
                run_child([sys.executable, str(Path(__file__).resolve()), "--arm", "--checkout", str(checkout), "--inputs", str(inputs_path), "--output", str(path)],
                          cwd=checkout, log=path.with_suffix(".log"), timeout_seconds=remaining_seconds(600))
                arm = json.loads(path.read_text())
                expected_commit = baseline_commit if side == "A" else candidate_commit
                if arm["source_commit"] != expected_commit or [r["id"] for r in arm["samples"]] != [r["id"] for r in inputs]:
                    raise ValueError("timed arm source or request inventory differs")
                times = [row["milliseconds"] for row in arm["samples"]]
                if any(type(value) not in (float, int) or not math.isfinite(value) or value <= 0 for value in times):
                    raise ValueError("timed arm requires finite positive completed-request times")
                arm["geomean_ms"] = math.exp(statistics.mean(math.log(value) for value in times))
                for row in arm["samples"]:
                    if row["encoded_sha256"] != next(c["encoded_sha256"] for c in inputs if c["id"] == row["id"]):
                        raise ValueError("timed arm input identity differs")
                    stock = originals[row["id"]]["probabilities"]
                    probabilities = row["probabilities"]
                    errors = [abs(probabilities[q][o] - stock[q][o]) for q in stock for o in stock[q]]
                    if max(errors) > 1e-3 or statistics.mean(errors) > 1e-4:
                        raise ValueError("timed arm probability fidelity failed")
                    for qid, question in by_id[row["id"]]["record"]["questions"].items():
                        if top_label(question, probabilities[qid]) != top_label(question, stock[qid]):
                            raise ValueError("timed arm decision changed")
                arms[side] = arm
                print("PAIR ARM", index, side, arm["geomean_ms"], flush=True)
            blocks.append({"index": index, "order": order, "A": arms["A"], "B": arms["B"],
                           "gain": 1 - arms["B"]["geomean_ms"] / arms["A"]["geomean_ms"]})
    gains = [b["gain"] for b in blocks]
    case_regressions = {}
    for case in inputs:
        medians = {side: statistics.median(next(r["milliseconds"] for r in b[side]["samples"] if r["id"] == case["id"]) for b in blocks) for side in ("A", "B")}
        case_regressions[case["id"]] = medians["B"] / medians["A"] - 1
    passed = all(g > 0 for g in gains) and statistics.median(gains) > calibration["noise_floor"] and max(case_regressions.values()) <= .03
    report = {"schema": "enginetailor.clef_pairs.v1", "baseline_commit": baseline_commit,
              "candidate_commit": candidate_commit, "calibration_sha256": sha256(calibration_path),
              "noise_floor": calibration["noise_floor"], "blocks": blocks, "gains": gains,
              "median_gain": statistics.median(gains), "case_median_regressions": case_regressions,
              "metric_before": statistics.median(b["A"]["geomean_ms"] for b in blocks),
              "metric_after": statistics.median(b["B"]["geomean_ms"] for b in blocks),
              "stable_gain_passed": passed, "require_gain": require_gain,
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    with (output_dir / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    if source_commit(repo) != candidate_commit:
        raise ValueError("candidate source changed during measurement")
    if require_gain and not passed:
        raise ValueError("paired stability or per-case regression rule failed")
    return report


def measure_current(repo, output_dir):
    from .protocol_contract import CAMPAIGN_PATH, data_path, load_experiment, remaining_seconds, source_commit, validate_environment
    from .review import top_label
    validate_environment()
    commit = source_commit(repo)
    cases, _, originals = load_experiment()
    by_id = {row["id"]: row for row in cases}
    stock = {row["id"]: row for row in originals}
    selection = json.loads(data_path(CAMPAIGN_PATH + "/bootstrap/timing-suite.json").read_text())
    inputs = [{"id": s["id"], "record": by_id[s["id"]]["record"], "stratum": s["stratum"],
               "encoded_sha256": hashlib.sha256(json.dumps(stock[s["id"]]["encoded"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()} for s in selection["cases"]]
    output_dir.mkdir(exist_ok=False)
    inputs_path = output_dir / "inputs.json"
    inputs_path.write_text(json.dumps(inputs, ensure_ascii=False))
    path = output_dir / "samples.json"
    run_child([sys.executable, str(Path(__file__).resolve()), "--arm", "--checkout", str(repo), "--inputs", str(inputs_path), "--output", str(path), "--repeats", "5"],
              cwd=repo, log=path.with_suffix(".log"), timeout_seconds=remaining_seconds(1200))
    arm = json.loads(path.read_text())
    expected_rows = [(case["id"], repeat) for case in inputs for repeat in range(5)]
    if arm["source_commit"] != commit or [(r["id"], r["repeat"]) for r in arm["samples"]] != expected_rows:
        raise ValueError("measured source or five-repeat request inventory differs")
    times = [r["milliseconds"] for r in arm["samples"]]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in times):
        raise ValueError("request times must be finite and positive")
    for row in arm["samples"]:
        if row["encoded_sha256"] != next(c["encoded_sha256"] for c in inputs if c["id"] == row["id"]):
            raise ValueError("measured input identity differs")
        original = stock[row["id"]]["probabilities"]
        current = row["probabilities"]
        differences = [abs(current[q][o] - original[q][o]) for q in original for o in original[q]]
        if max(differences) > 1e-3 or statistics.mean(differences) > 1e-4:
            raise ValueError("measured output fidelity failed")
        for qid, question in by_id[row["id"]]["record"]["questions"].items():
            if top_label(question, original[qid]) != top_label(question, current[qid]):
                raise ValueError("measured decision differs from stock")
    per_case = {}
    for case in inputs:
        times = [r["milliseconds"] for r in arm["samples"] if r["id"] == case["id"]]
        per_case[case["id"]] = {"samples_ms": times, "median_ms": statistics.median(times),
                                "descriptive_p95_ms": statistics.quantiles(times, n=20, method="inclusive")[18]}
    decision_count = sum(len(c["record"]["questions"]) for c in inputs)
    report = {"source_commit": commit, "samples": arm["samples"], "per_case": per_case,
              "primary_geomean_ms": math.exp(statistics.mean(math.log(c["median_ms"]) for c in per_case.values())),
              "timed_decisions_per_second": 1000 * 5 * decision_count / sum(r["milliseconds"] for r in arm["samples"]),
              "peak_memory_bytes": max(r["peak"] for r in arm["samples"]),
              "claim": "one fresh process; two warmups then five complete requests per case; p95 is descriptive; no baseline gain claim"}
    save_path = output_dir / "report.json"
    with save_path.open("x") as stream:
        json.dump(report, stream, indent=2)
    if source_commit(repo) != commit:
        raise ValueError("source changed during measurement")
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-commit")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1, 5), default=1)
    args = parser.parse_args()
    if args.arm:
        if not args.checkout or not args.inputs:
            parser.error("an arm requires checkout and sanitized inputs")
        measure_arm(args.checkout.resolve(), args.inputs.resolve(), args.output.resolve(), args.repeats)
    else:
        repo = Path(__file__).resolve().parents[3]
        if args.measure:
            measure_current(repo, args.output.resolve())
            return
        if not args.baseline_commit:
            parser.error("paired measurement requires the immutable baseline commit")
        paired(repo, args.baseline_commit, args.output.resolve())


if __name__ == "__main__":
    main()
