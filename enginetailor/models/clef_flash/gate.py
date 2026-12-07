"""Full live decision-vector acceptance with a hash-bound agent review."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from .contract import read_json, sha256
from .protocol_contract import (BINDINGS, CAMPAIGN_PATH, TARGET_PATH, data_path,
                                load_experiment, remaining_seconds, source_commit,
                                validate_bindings, validate_environment)
from .review import (canonical, compare, expected_answer, read_rows, semantic,
                     semantic_hash, validate_review)
from .bench import measure_current, paired, run_child

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "runs" / "clef-gate"


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def collect(inputs_path, output_dir, probes_path=None):
    # This branch is the isolated model subprocess. Parent checks never import
    # the candidate engine or share its model/Python state.
    from .engine import load
    from .contract import DEFAULT_SNAPSHOT
    from .run import predict
    from .reference import ContextTooLong
    import mlx.core as mx

    cases = read_rows(inputs_path)
    model, identity = load(DEFAULT_SNAPSHOT)
    with (output_dir / "outputs.jsonl").open("x") as stream:
        for index, case in enumerate(cases):
            try:
                row = predict(model, case["record"])
                mx.synchronize()
            except Exception as error:
                row = {"status": "error", "error_type": type(error).__name__, "message": str(error)}
            row["id"] = case["id"]
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if (index + 1) % 10 == 0:
                print("COLLECTED", index + 1, case["id"], row["status"], flush=True)
                if shutil.disk_usage(output_dir).free < 4 * 1024**3:
                    raise RuntimeError("campaign requires at least 4 GiB disk free")
    probes = []
    # The probe requests are the full corpus's cases 0 and 8; a subset run passes them in probes_path.
    selected = read_rows(probes_path) if probes_path else [cases[0], cases[8]]
    for case in [*selected, *reversed(selected), *([selected[1]] * 8)]:
        row = predict(model, case["record"])
        mx.synchronize()
        probes.append(dict(row, id=case["id"], active=mx.get_active_memory(), cache=mx.get_cache_memory()))
    boundary = deepcopy(selected[0]["record"])
    inventory = boundary["state"]["inventory"]
    boundary["state"]["inventory"] = [dict(item, sku=f"boundary-{i}-{item['sku']}") for i in range(150) for item in inventory]
    try:
        predict(model, boundary)
    except ContextTooLong:
        overlimit_refused = True
    else:
        overlimit_refused = False
    save(output_dir / "probes.json", {"rows": probes, "overlimit_refused": overlimit_refused})
    save(output_dir / "runtime.json", {"identity": identity, "source_commit": source_commit(ROOT),
                                       "actual_callables": {name: type(value).__module__ + "." + type(value).__qualname__
                                                            for name, value in (("model", model), ("backbone", model.backbone), ("text_model", model._text_model), ("joint_head", model.head))},
                                       "selected_logits_callable": model.logits.__module__ + "." + model.logits.__qualname__,
                                       "peak_memory_bytes": mx.get_peak_memory(),
                                       "active_memory_bytes": mx.get_active_memory(), "cache_memory_bytes": mx.get_cache_memory()})


def quality_reports(cases, original, candidate, output_dir):
    scorer_path = data_path(TARGET_PATH + "/score.py")
    if sha256(scorer_path) != BINDINGS.get(TARGET_PATH + "/score.py"):
        raise ValueError("quality scorer is not bound")
    spec = importlib.util.spec_from_file_location("clef_protected_quality_scorer", scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    reports = {}
    for suite in sorted({c["suite"] for c in cases}):
        ids = {c["id"] for c in cases if c["suite"] == suite}
        reports[suite] = {}
        for name, rows in (("stock", original), ("candidate", candidate)):
            file = output_dir / f"quality-{suite}-{name}.jsonl"
            file.write_text("".join(json.dumps({"id": r["id"], "probabilities": r["probabilities"]}) + "\n" for r in rows if r["id"] in ids))
            evaluation = data_path(TARGET_PATH + "/evaluation")
            reports[suite][name] = scorer.evaluate(evaluation / (suite + ".requests.jsonl"), evaluation / (suite + ".labels.json"), file)
    save(output_dir / "quality.json", reports)
    return reports


def controls():
    cases, labels, original = load_experiment()
    commit = source_commit(ROOT)
    receipt = read_json((EVIDENCE / "latest-faithful.json").read_text())
    if receipt["candidate_commit"] != commit or receipt["original_manifest_sha256"] != BINDINGS[CAMPAIGN_PATH + "/original/manifest.json"]:
        raise ValueError("control requires a faithful receipt for this source and original corpus")
    run_dir = EVIDENCE / receipt["run"]
    for name, digest in receipt["files"].items():
        if sha256(run_dir / name) != digest:
            raise ValueError("faithful evidence changed before control")
    actual = read_rows(run_dir / "outputs.jsonl")
    if not compare(cases, labels, original, actual)["passed"]:
        raise ValueError("unmodified faithful observations do not pass")
    outcomes = []
    for mode in ("swap", "nan", "missing_id"):
        mutated = deepcopy(actual)
        mutation = {"mode": mode}
        if mode == "missing_id":
            mutation["case"] = mutated.pop()["id"]
        else:
            selected = None
            for index, row in enumerate(mutated):
                for qid, p in row["probabilities"].items():
                    if max(p.values()) - min(p.values()) > .002:
                        qi = next(i for i, question in enumerate(row["encoded"]["questions"]) if question["question_id"] == qid)
                        selected = index, qi, qid
                        break
                if selected is not None:
                    break
            if selected is None:
                raise ValueError("no sensitive actual vector for corruption control")
            index, qi, qid = selected
            row = mutated[index]
            p = row["probabilities"][qid]
            high, low = max(p, key=p.get), min(p, key=p.get)
            mutation.update(case=row["id"], question=qid, high=high, low=low, original=[p[high], p[low]])
            if mode == "nan":
                p[high] = float("nan")
            else:
                p[high], p[low] = p[low], p[high]
                options = row["encoded"]["questions"][qi]["option_ids"]
                hi, lo = options.index(high), options.index(low)
                logits = row["logits"][qi]
                logits[hi], logits[lo] = logits[lo], logits[hi]
                row["systemone"]["answers"][qid] = expected_answer(cases[index]["record"]["questions"][qid], p)
        try:
            report = compare(cases, labels, original, mutated)
            failures = report["failures"]
        except ValueError as error:
            failures = [str(error)]
        expected = "coverage:" if mode == "missing_id" else "invalid probability" if mode == "nan" else "probability:"
        if not any(expected in failure for failure in failures):
            raise ValueError(f"{mode} control did not fail its intended core check: {failures}")
        outcomes.append(dict(mutation, failures=failures))
    save(run_dir / ("controls-" + uuid.uuid4().hex + ".json"), outcomes)
    print("CONTROL PASS", flush=True)


def faithful():
    from orchestrate.task_contract import verify_compiled_contract
    contract = verify_compiled_contract(ROOT / "TASK.md", ROOT / ".task-contract.json", repo_root=ROOT)
    policy = contract["policy"]
    if policy["change_class"] not in {"candidate", "measurement"}:
        raise ValueError("registered gate requires an ordinary compiled task")
    commit = source_commit(ROOT)
    baseline = (ROOT / ".task-base").read_text().strip()
    if policy["change_class"] == "measurement" and (commit != baseline or policy["integration_policy"] != "archive_only"):
        raise ValueError("measurement gate requires the unchanged dispatch base")
    validate_environment()
    cases, labels, original = load_experiment()
    original_hash = BINDINGS[CAMPAIGN_PATH + "/original/manifest.json"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    run_dir = EVIDENCE / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    inputs = run_dir / "inputs.jsonl"
    inputs.write_text("".join(json.dumps({"id": c["id"], "record": c["record"]}, ensure_ascii=False) + "\n" for c in cases))
    run_child([sys.executable, "-m", "enginetailor.models.clef_flash.gate", "--collector", str(inputs), "--output", str(run_dir)],
              cwd=ROOT, log=run_dir / "collector.log", timeout_seconds=remaining_seconds(4800))
    validate_bindings()
    validate_environment()
    if source_commit(ROOT) != commit:
        raise ValueError("source changed during collection")
    candidate = read_rows(run_dir / "outputs.jsonl")
    runtime = read_json((run_dir / "runtime.json").read_text())
    stock_identity = read_json(data_path(CAMPAIGN_PATH + "/original/identity.json").read_text())
    if runtime.get("source_commit") != commit:
        raise ValueError("collector runtime source commit differs")
    for key in ("model", "revision", "files", "backbone_weight_keys", "head_weight_keys", "versions", "backend", "head_dtype", "reference_sha256", "callables"):
        if runtime.get("identity", {}).get(key) != stock_identity.get(key):
            raise ValueError("collector stock-loader identity differs: " + key)
    actual_callables = runtime.get("actual_callables", {})
    if set(actual_callables) != {"model", "backbone", "text_model", "joint_head"} or any(not isinstance(value, str) or not value.startswith(("enginetailor.models.clef_flash.", "mlx_vlm.", "mlx_lm.", "mlx.")) for value in actual_callables.values()):
        raise ValueError("collector selected callable provenance is missing or outside the pinned source closure")
    if not isinstance(runtime.get("selected_logits_callable"), str) or not runtime["selected_logits_callable"].startswith(("enginetailor.models.clef_flash.", "mlx.")):
        raise ValueError("collector selected logits callable is outside the pinned source closure")
    report = compare(cases, labels, original, candidate)
    save(run_dir / "comparison.json", report)
    if not report["passed"]:
        raise ValueError("full probability comparison failed: " + repr(report["failures"]))
    probes = read_json((run_dir / "probes.json").read_text())
    expected_probe_ids = [cases[0]["id"], cases[8]["id"], cases[8]["id"], cases[0]["id"]] + [cases[8]["id"]] * 8
    if [row["id"] for row in probes["rows"]] != expected_probe_ids:
        raise ValueError("fresh/reverse/repeated request probe coverage differs")
    indexed = {c["id"]: (c, r) for c, r in zip(cases, original)}
    for probe in probes["rows"]:
        case, stock = indexed[probe["id"]]
        result = compare([case], {case["id"]: labels[case["id"]]}, [stock], [probe])
        if not result["passed"]:
            raise ValueError("fresh/reverse/repeated request fidelity failed")
    memory = [r["active"] for r in probes["rows"][-4:]]
    if not probes["overlimit_refused"] or max(memory) - min(memory) > 2 * 1024**2:
        raise ValueError("overlimit or repeated-request memory plateau check failed")
    quality_reports(cases, original, candidate, run_dir)
    candidate_hash = semantic_hash(candidate)
    prior_reviews = list((EVIDENCE / "reviews" / commit).glob("*/review.json"))
    if prior_reviews and not any(path.parent.name == candidate_hash for path in prior_reviews):
        raise ValueError("fresh semantic outputs differ from the existing same-commit agent review")
    review_dir = EVIDENCE / "reviews" / commit / candidate_hash
    review_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = review_dir / "pairs.jsonl"
    pairs = "".join(json.dumps({"case": case, "original": semantic(a), "candidate": semantic(b)}, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for case, a, b in zip(cases, original, candidate))
    if pairs_path.exists():
        if pairs_path.read_text() != pairs:
            raise ValueError("existing complete pairs differ despite claimed semantic identity")
    else:
        pairs_path.write_text(pairs)
    review_path = review_dir / "review.json"
    evidence_bindings = {"environment_sha256": BINDINGS[CAMPAIGN_PATH + "/bootstrap/environment.json"],
                         "inputs_manifest_sha256": BINDINGS[TARGET_PATH + "/evaluation/MANIFEST.json"],
                         "timing_suite_sha256": BINDINGS[CAMPAIGN_PATH + "/bootstrap/timing-suite.json"],
                         "protocol_sha256": hashlib.sha256(canonical(BINDINGS)).hexdigest()}
    binding = {"candidate_commit": commit, "pairs_path": pairs_path, "candidate_hash": candidate_hash,
               "original_hash": original_hash, "cases": cases, "evidence_bindings": evidence_bindings}
    if not review_path.exists():
        save(review_dir / "binding.json", {"schema": "enginetailor.clef_review.v1", "candidate_commit": commit,
                                           "pairs_sha256": sha256(pairs_path), "semantic_output_sha256": candidate_hash,
                                           "original_manifest_sha256": original_hash,
                                           "evidence_bindings": evidence_bindings,
                                           "quality_report": str(run_dir / "quality.json"), "required_ids": [c["id"] for c in cases]})
        print("REVIEW REQUIRED", review_dir, flush=True)
        end = time.monotonic() + remaining_seconds(600)
        while not review_path.exists() and time.monotonic() < end:
            time.sleep(min(2, max(0, end - time.monotonic())))
    validate_review(review_path, **binding)
    if policy["change_class"] == "candidate":
        performance = paired(ROOT, baseline, run_dir / "paired", require_gain=True)
    else:
        performance = measure_current(ROOT, run_dir / "measurement")
    validate_bindings()
    validate_environment()
    if source_commit(ROOT) != commit:
        raise ValueError("source changed before faithful receipt")
    receipt = {"candidate_commit": commit, "semantic_output_sha256": candidate_hash,
               "original_manifest_sha256": original_hash, "run": run_id, "review_path": str(review_path),
               "review_sha256": sha256(review_path), "performance": performance,
               "files": {name: sha256(run_dir / name) for name in ("outputs.jsonl", "runtime.json", "probes.json", "comparison.json", "quality.json")}}
    save(run_dir / "faithful.json", receipt)
    temporary = EVIDENCE / ("latest-" + uuid.uuid4().hex + ".json")
    temporary.write_text(json.dumps(receipt, indent=2))
    temporary.replace(EVIDENCE / "latest-faithful.json")
    print("GATE PASS", flush=True)


def require_final_authority():
    from orchestrate.task_contract import verify_compiled_contract

    contract = verify_compiled_contract(ROOT / "TASK.md", ROOT / ".task-contract.json", repo_root=ROOT)
    protocol = contract.get("request_protocol", {})
    if protocol.get("validation_scope") != "final_best" or protocol.get("validation_protocol_version") != 2:
        raise ValueError("the full 542-case gate is reserved for a compiled final-best qualification")
    if os.environ.get("ENGINETAILOR_REQUEST_ROLE") != "verifier":
        raise ValueError("the full final-best gate is independent-verifier-only")
    if os.environ.get("ENGINETAILOR_REQUEST_BUDGET"):
        raise ValueError("the final-best gate cannot consume an exploration request ledger")
    if protocol.get("best_candidate_commit") != source_commit(ROOT):
        raise ValueError("final-best source differs from the prospectively selected candidate")
    if sha256(ROOT / "enginetailor/models/clef_flash/engine.py") == "950c158b854686d6011d99d0e6955c53181ca604c3aca2c0be344a9e5b146a89":
        raise ValueError("the user prohibited another full original-stock qualification")


def main():
    require_final_authority()
    if not __debug__:
        raise RuntimeError("gate checks require assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--collector", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.collector:
        if not args.output or args.negative_control:
            parser.error("collector requires only inputs and output")
        collect(args.collector, args.output)
        return
    try:
        controls() if args.negative_control else faithful()
    except Exception as error:
        print(("CONTROL" if args.negative_control else "GATE") + " FAIL:", type(error).__name__, str(error), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
