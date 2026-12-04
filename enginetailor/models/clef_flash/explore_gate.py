"""A twenty-request exploration screen; full quality is reserved for final delivery."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
PERFORMANCE_AMENDMENT_SHA256 = "57c805356ef10e51977995174419662231a65bc9aa56b20bc4c9252093143094"
TIMING_SHA256 = "16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91"


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def context():
    from orchestrate.task_contract import verify_compiled_contract
    from enginetailor.models.clef_flash import request_budget as budget
    from enginetailor.models.clef_flash.contract import read_json, sha256
    from enginetailor.models.clef_flash.protocol_contract import (BINDINGS, CAMPAIGN_PATH, EXECUTION_CAMPAIGN_PATH,
        data_path, load_experiment, source_commit, validate_environment)
    from enginetailor.models.clef_flash.review import canonical

    contract = verify_compiled_contract(ROOT / "TASK.md", ROOT / ".task-contract.json", repo_root=ROOT)
    protocol = contract.get("request_protocol", {})
    required = {"validation_protocol_version": 2, "validation_scope": "exploration",
                "model_request_limit": 20, "worker_request_limit": 16, "verifier_request_limit": 4}
    if any(protocol.get(k) != v for k, v in required.items()):
        raise ValueError("exploration requires the compiled v2 twenty-request protocol")
    amendment = data_path(protocol["protocol_amendment_path"])
    if sha256(amendment) != protocol["protocol_amendment_sha256"]:
        raise ValueError("request-cap amendment changed")
    performance_path = CAMPAIGN_PATH + "/amendments/PERFORMANCE-SHARE-v3.md"
    if protocol.get("performance_amendment_path") != performance_path or protocol.get("performance_amendment_sha256") != PERFORMANCE_AMENDMENT_SHA256 or sha256(data_path(performance_path)) != PERFORMANCE_AMENDMENT_SHA256:
        raise ValueError("exploration requires the owner-approved strict >80% performance amendment")
    role = os.environ.get("ENGINETAILOR_REQUEST_ROLE", "worker")
    if role not in {"worker", "verifier"}:
        raise ValueError("unknown trusted request role")
    raw_path = os.environ.get("ENGINETAILOR_REQUEST_BUDGET", "")
    if not raw_path:
        raise ValueError("the trusted controller must supply the shared request ledger")
    ledger = Path(raw_path)
    expected_directory = data_path(EXECUTION_CAMPAIGN_PATH + "/request-budgets")
    if not ledger.is_absolute() or ledger.parent != expected_directory or ledger.suffix != ".jsonl" or ledger != ledger.resolve():
        raise ValueError("request ledger must be in the canonical campaign request-budgets directory")
    round_id = protocol.get("round_id")
    if not round_id or ledger.name != round_id + ".jsonl" or os.environ.get("ENGINETAILOR_REQUEST_ROUND") != round_id:
        raise ValueError("shared ledger differs from the compiled round identity")
    validate_environment()
    cases, labels, original = load_experiment()
    selected = read_json(data_path(CAMPAIGN_PATH + "/bootstrap/timing-suite.json").read_text())
    if sha256(data_path(CAMPAIGN_PATH + "/bootstrap/timing-suite.json")) != TIMING_SHA256 or [c["id"] for c in selected["cases"]] != list(budget.CASE_IDS):
        raise ValueError("the prospective eight-case selection changed")
    by_id, stock = {c["id"]: c for c in cases}, {r["id"]: r for r in original}
    selected_cases = [by_id[cid] for cid in budget.CASE_IDS]
    baseline = (ROOT / ".task-base").read_text().strip()
    candidate = source_commit(ROOT)
    scope = {"round_id": ledger.stem, "contract_sha256": sha256(ROOT / ".task-contract.json"),
             "baseline_commit": baseline, "candidate_commit": candidate,
             "amendment_path": protocol["protocol_amendment_path"],
             "amendment_sha256": protocol["protocol_amendment_sha256"],
             "original_manifest_sha256": BINDINGS[CAMPAIGN_PATH + "/original/manifest.json"],
             "environment_sha256": BINDINGS[CAMPAIGN_PATH + "/bootstrap/environment.json"],
             "protocol_sha256": budget.digest({"bindings": BINDINGS,
                  "gate": sha256(Path(__file__)), "budget": sha256(Path(__file__).with_name("request_budget.py"))}),
             "cases": [{"id": row["id"], "request_sha256": row["request_sha256"],
                        "record_sha256": budget.digest(by_id[row["id"]]["record"]),
                        "encoded_sha256": budget.digest(stock[row["id"]]["encoded"])} for row in selected["cases"]],
             "limits": dict(budget.LIMITS)}
    scope["schedule"] = budget.schedule(scope)
    budget.validate_scope(scope)
    calibration = read_json(data_path(CAMPAIGN_PATH + "/bootstrap/aa-calibration.json").read_text())
    return ledger, role, scope, selected_cases, {cid: labels[cid] for cid in budget.CASE_IDS}, [stock[cid] for cid in budget.CASE_IDS], calibration["noise_floor"], contract["policy"]["change_class"] == "candidate"


def execute_requests(model, predict, synchronize, memory, *, checkout_commit, ledger, scope, role, arm, cases):
    """Only this loop may issue live requests; injected callables support CPU tests."""
    from enginetailor.models.clef_flash import request_budget as budget
    by_id = {case["id"]: case for case in cases}
    identities = {case["id"]: case for case in scope["cases"]}
    results = []
    for item in scope["schedule"]:
        if item["role"] != role or item["arm"] != arm:
            continue
        case = by_id[item["case_id"]]
        if budget.digest(case["record"]) != identities[case["id"]]["record_sha256"]:
            raise ValueError("live input differs from the fixed request record")
        event = budget.claim(ledger, scope, role=role, arm=arm, case_id=case["id"],
                             purpose=item["purpose"], source_commit=checkout_commit)
        synchronize()
        started = time.perf_counter_ns()
        try:
            with budget.authorized_call(event):
                result = predict(model, case["record"])
            synchronize()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            result = json.loads(json.dumps(result, allow_nan=False))
        except Exception as error:
            result = {"status": "error", "error_type": type(error).__name__, "message": str(error)}
            elapsed = (time.perf_counter_ns() - started) / 1e6
        result.update(id=case["id"], purpose=item["purpose"], request_ms=elapsed,
                      claim_sequence=event["sequence"], claim_sha256=event["sha256"], **memory())
        results.append(result)
        print("EXPLORE REQUEST", event["sequence"], role, arm, case["id"], result["status"], flush=True)
        if result["status"] != "ok":
            break
    return results


def arm(checkout, input_path, output, role, side):
    sys.path.insert(0, str(checkout))
    from enginetailor.models.clef_flash import engine, request_budget as budget
    from enginetailor.models.clef_flash.contract import DEFAULT_SNAPSHOT, read_json
    from enginetailor.models.clef_flash.protocol_contract import source_commit, validate_environment
    from enginetailor.models.clef_flash.run import predict
    import mlx.core as mx

    inputs = read_json(input_path.read_text())
    scope, ledger = inputs["scope"], Path(inputs["ledger"])
    if os.environ.get("ENGINETAILOR_REQUEST_ROLE", "worker") != role or os.environ.get("ENGINETAILOR_REQUEST_BUDGET") != str(ledger):
        raise ValueError("arm role or shared ledger differs from the trusted controller")
    budget.verify(ledger, scope)
    commit = source_commit(checkout)
    if commit != scope["baseline_commit" if side == "A" else "candidate_commit"]:
        raise ValueError("arm checkout differs from the bound source")
    if Path(engine.__file__).resolve().parent != checkout / "enginetailor/models/clef_flash":
        raise ValueError("arm imported another checkout")
    validate_environment()
    model, identity = engine.load(DEFAULT_SNAPSHOT)
    actual_callables = {name: type(value).__module__ + "." + type(value).__qualname__
                       for name, value in (("model", model), ("backbone", model.backbone),
                                           ("text_model", model._text_model), ("joint_head", model.head))}
    selected_logits_callable = model.logits.__module__ + "." + model.logits.__qualname__
    rows = execute_requests(model, predict, mx.synchronize,
        lambda: {"active": mx.get_active_memory(), "cache": mx.get_cache_memory(), "peak": mx.get_peak_memory()},
        checkout_commit=commit, ledger=ledger, scope=scope, role=role, arm=side, cases=inputs["cases"])
    if source_commit(checkout) != commit:
        raise ValueError("arm source changed during inference")
    save(output, {"source_commit": commit, "scope_sha256": budget.digest(scope), "role": role,
                  "arm": side, "identity": identity, "actual_callables": actual_callables,
                  "selected_logits_callable": selected_logits_callable, "rows": rows})


def compare_observations(cases, labels, stock, arms, role):
    from enginetailor.models.clef_flash.request_budget import ANCHOR_ID
    from enginetailor.models.clef_flash.review import compare
    by_id, originals = {c["id"]: c for c in cases}, {r["id"]: r for r in stock}
    for side, result in arms.items():
        for row in result["rows"]:
            if any(type(row.get(key)) is not int or row[key] < 0 for key in ("active", "cache", "peak")):
                raise ValueError("memory fields must be finite nonnegative integers")
            cid = row["id"]
            checked = compare([by_id[cid]], {cid: labels[cid]}, [originals[cid]], [row])
            if not checked["passed"]:
                raise ValueError("observed request fails the unchanged comparator: " + repr(checked["failures"]))
            if type(row["request_ms"]) not in (int, float) or not math.isfinite(row["request_ms"]) or row["request_ms"] <= 0:
                raise ValueError("request timing is not finite and positive")
        if role == "verifier":
            warm = [r for r in result["rows"] if r["purpose"] == "warmup"]
            timed = [r for r in result["rows"] if r["purpose"] == "timed"]
            if len(warm) != 1 or len(timed) != 1 or warm[0]["id"] != ANCHOR_ID or timed[0]["id"] != ANCHOR_ID:
                raise ValueError("memory check requires the same warmed verification anchor")
            growth = timed[0]["active"] - warm[0]["active"]
            if growth > 2 * 1024**2:
                raise ValueError(f"verification arm {side} active-memory growth {growth} exceeds 2 MiB")
    selected = [r for r in arms["B"]["rows"] if r["purpose"] != "warmup"]
    if role == "worker":
        checked = compare(cases, labels, stock, selected)
        if not checked["passed"]:
            raise ValueError("eight-case exploration fidelity failed: " + repr(checked["failures"]))
    return selected


def performance(arms, role, noise, require_gain):
    times = {side: {r["id"]: r["request_ms"] for r in result["rows"] if r["purpose"] == "timed"} for side, result in arms.items()}
    ids = list(times["A"])
    if ids != list(times["B"]):
        raise ValueError("paired case inventories differ")
    gains = {cid: 1 - times["B"][cid] / times["A"][cid] for cid in ids}
    means = {side: math.exp(statistics.mean(math.log(t) for t in values.values())) for side, values in times.items()}
    gain = 1 - means["B"] / means["A"]
    from enginetailor.models.clef_flash.request_budget import CASE_IDS, ANCHOR_ID
    if role not in {"worker", "verifier"} or ids != (list(CASE_IDS[:6]) if role == "worker" else [ANCHOR_ID]):
        raise ValueError("performance requires the fixed six cases or independent anchor")
    positive = sum(value > 0 for value in gains.values())
    fraction_passed = 5 * positive > 4 * len(gains) if role == "worker" else positive == 1
    passed = fraction_passed and (role == "verifier" or gain > noise) and max(-v for v in gains.values()) <= .03
    if require_gain and not passed:
        raise ValueError("exploratory paired gain or independent anchor confirmation failed")
    return {"metric": "screen6_geomean_request_ms" if role == "worker" else "verification_anchor_request_ms",
            "baseline_ms": means["A"], "candidate_ms": means["B"], "case_gains": gains,
            "geomean_gain": gain, "frozen_aa_noise": noise, "passed": passed,
            "positive_cases": positive, "timed_cases": len(gains),
            "positive_share_rule": "5 * positive > 4 * count" if role == "worker" else "one positive warmed anchor",
            "performance_amendment_sha256": PERFORMANCE_AMENDMENT_SHA256,
            "scope": "six distinct paired cases, not five repeated AB/BA blocks" if role == "worker" else "one independently warmed anchor pair"}


def corruption_controls(cases, labels, stock, candidate):
    from enginetailor.models.clef_flash.review import compare, expected_answer
    if not compare(cases, labels, stock, candidate)["passed"]:
        raise ValueError("CPU controls require faithful saved observations")
    outcomes = []
    for mode in ("swap", "nan", "missing_id"):
        mutated = deepcopy(candidate)
        if mode == "missing_id":
            mutated.pop()
        else:
            choice = next(((i, qid) for i, row in enumerate(mutated) for qid, values in row["probabilities"].items()
                           if max(values.values()) - min(values.values()) > .002), None)
            if choice is None:
                raise ValueError("no sensitive saved vector for corruption control")
            index, qid = choice
            row = mutated[index]
            p = row["probabilities"][qid]
            high, low = max(p, key=p.get), min(p, key=p.get)
            if mode == "nan":
                p[high] = float("nan")
            else:
                p[high], p[low] = p[low], p[high]
                qi = next(i for i, q in enumerate(row["encoded"]["questions"]) if q["question_id"] == qid)
                options = row["encoded"]["questions"][qi]["option_ids"]
                a, b = options.index(high), options.index(low)
                row["logits"][qi][a], row["logits"][qi][b] = row["logits"][qi][b], row["logits"][qi][a]
                row["systemone"]["answers"][qid] = expected_answer(cases[index]["record"]["questions"][qid], p)
        try:
            failures = compare(cases, labels, stock, mutated)["failures"]
        except ValueError as error:
            failures = [str(error)]
        expected = "coverage:" if mode == "missing_id" else "invalid probability" if mode == "nan" else "probability:"
        if not any(expected in failure for failure in failures):
            raise ValueError("corruption was not rejected by its intended numerical/coverage check")
        outcomes.append({"mutation": mode, "failures": failures})
    return outcomes


def faithful(negative_control=False):
    from enginetailor.models.clef_flash import request_budget as budget
    from enginetailor.models.clef_flash.contract import read_json, sha256
    from enginetailor.models.clef_flash.protocol_contract import (CAMPAIGN_PATH, data_path, remaining_seconds,
        source_commit, validate_bindings, validate_environment)
    from enginetailor.models.clef_flash.bench import baseline_tree, run_child
    from enginetailor.models.clef_flash.review import canonical, semantic, semantic_hash, validate_review

    ledger, role, scope, cases, labels, stock, noise, require_gain = context()
    evidence = ledger.parent / (ledger.stem + ".evidence")
    worker_path = evidence / "worker.json"
    if role == "worker" and not negative_control:
        if budget.initialize(ledger, scope) or worker_path.exists():
            raise ValueError("this round already spent requests; reset or redraw is forbidden")
    events = budget.verify(ledger, scope)
    if negative_control or role == "verifier":
        if (evidence / "worker.sha256").read_text().strip() != sha256(worker_path):
            raise ValueError("worker receipt changed after sealing")
        worker = read_json(worker_path.read_text())
        if worker["scope_sha256"] != budget.digest(scope) or len(events) < 16 or worker["ledger_prefix_sha256"] != events[15]["sha256"]:
            raise ValueError("worker receipt does not bind the sixteen spent requests")
        for name, value in worker["files"].items():
            if sha256(evidence / name) != value:
                raise ValueError("worker evidence changed")
        if negative_control:
            corruption_controls(cases, labels, stock, worker["candidate_outputs"])
            return
        if len(events) != 16:
            raise ValueError("verification has already consumed its allowance")
    evidence.mkdir(exist_ok=True)
    inputs = evidence / (role + "-inputs.json")
    save(inputs, {"ledger": str(ledger), "scope": scope,
                  "cases": [{"id": c["id"], "record": c["record"]} for c in cases]})
    arms = {}
    with baseline_tree(ROOT, scope["baseline_commit"]) as baseline:
        for side in (("A", "B") if role == "worker" else ("B", "A")):
            checkout = baseline if side == "A" else ROOT
            path = evidence / (role + "-" + side + ".json")
            run_child([sys.executable, str(Path(__file__).resolve()), "--arm", "--checkout", str(checkout),
                       "--inputs", str(inputs), "--output", str(path), "--role", role, "--side", side],
                      cwd=checkout, log=path.with_suffix(".log"), timeout_seconds=remaining_seconds(1200))
            result = read_json(path.read_text())
            expected = [r for r in scope["schedule"] if r["role"] == role and r["arm"] == side]
            if result["source_commit"] != scope["baseline_commit" if side == "A" else "candidate_commit"] or result["scope_sha256"] != budget.digest(scope) or [(r["id"], r["purpose"]) for r in result["rows"]] != [(r["case_id"], r["purpose"]) for r in expected]:
                raise ValueError("arm output source or request inventory differs")
            frozen = read_json(data_path(CAMPAIGN_PATH + "/original/identity.json").read_text())
            for key in ("model", "revision", "files", "backbone_weight_keys", "head_weight_keys", "versions", "backend", "head_dtype", "reference_sha256", "callables"):
                if result.get("identity", {}).get(key) != frozen.get(key) or key not in result.get("identity", {}):
                    raise ValueError("arm stock-loader identity differs")
            callables = result.get("actual_callables", {})
            if set(callables) != {"model", "backbone", "text_model", "joint_head"} or any(
                not isinstance(value, str) or not value.startswith(("enginetailor.models.clef_flash.", "mlx_vlm.", "mlx_lm.", "mlx."))
                for value in callables.values()):
                raise ValueError("arm callable provenance is outside the pinned source closure")
            logits_callable = result.get("selected_logits_callable")
            if not isinstance(logits_callable, str) or not logits_callable.startswith(("enginetailor.models.clef_flash.", "mlx.")):
                raise ValueError("arm selected logits callable is outside the pinned source closure")
            claims = budget.verify(ledger, scope)
            for row in result["rows"]:
                sequence = row.get("claim_sequence", 0)
                if not 1 <= sequence <= len(claims) or row.get("claim_sha256") != claims[sequence - 1]["sha256"]:
                    raise ValueError("arm output is not bound to its durable request claim")
            arms[side] = result
    events = budget.verify(ledger, scope)
    if len(events) != (16 if role == "worker" else 20):
        raise ValueError("role did not consume exactly its prospective allocation")
    observed = compare_observations(cases, labels, stock, arms, role)
    stats = performance(arms, role, noise, require_gain)
    if role == "verifier":
        stats["anchor_active_memory_growth_bytes"] = {
            side: next(r["active"] for r in result["rows"] if r["purpose"] == "timed")
                  - next(r["active"] for r in result["rows"] if r["purpose"] == "warmup")
            for side, result in arms.items()}
        stats["anchor_active_memory_growth_limit_bytes"] = 2 * 1024**2
    if role == "worker":
        controls = corruption_controls(cases, labels, stock, observed)
        pairs = evidence / "pairs.jsonl"
        pairs.write_text("".join(json.dumps({"case": c, "original": semantic(a), "candidate": semantic(b)}, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for c, a, b in zip(cases, stock, observed)))
        review_path = evidence / "review.json"
        review_binding = {"candidate_commit": scope["candidate_commit"], "pairs_path": pairs,
                          "candidate_hash": semantic_hash(observed), "original_hash": scope["original_manifest_sha256"], "cases": cases,
                          "evidence_bindings": {"scope_sha256": budget.digest(scope), "amendment_sha256": scope["amendment_sha256"]}}
        save(evidence / "review-binding.json", {"schema": "enginetailor.clef_review.v1", "candidate_commit": scope["candidate_commit"],
             "pairs_sha256": sha256(pairs), "semantic_output_sha256": semantic_hash(observed),
             "original_manifest_sha256": scope["original_manifest_sha256"], "evidence_bindings": review_binding["evidence_bindings"],
             "required_ids": list(budget.CASE_IDS)})
        print("REVIEW REQUIRED", evidence, flush=True)
        end = time.monotonic() + remaining_seconds(600)
        while not review_path.exists() and time.monotonic() < end:
            time.sleep(min(2, max(0, end - time.monotonic())))
        validate_review(review_path, **review_binding)
    else:
        controls = worker["controls"]
    validate_bindings()
    validate_environment()
    if source_commit(ROOT) != scope["candidate_commit"]:
        raise ValueError("candidate source changed during the round")
    names = [role + "-inputs.json", role + "-A.json", role + "-B.json"]
    if role == "worker":
        names += ["pairs.jsonl", "review.json", "review-binding.json"]
    receipt = {"schema": "enginetailor.clef-exploration.v2", "role": role, "scope_sha256": budget.digest(scope),
               "candidate_commit": scope["candidate_commit"], "baseline_commit": scope["baseline_commit"],
               "ledger_prefix_sha256": events[-1]["sha256"], "claimed_requests": len(events),
               "screening_only": True, "final_quality_qualified": False, "performance": stats,
               "candidate_outputs": observed, "controls": controls,
               "files": {name: sha256(evidence / name) for name in names},
               "completed_utc": datetime.now(timezone.utc).isoformat()}
    save(evidence / (role + ".json"), receipt)
    if role == "worker":
        with (evidence / "worker.sha256").open("x") as stream:
            stream.write(sha256(worker_path) + "\n")
    print("screen6_geomean_request_ms", stats["candidate_ms"] if role == "worker" else worker["performance"]["candidate_ms"], flush=True)


def mirror_evidence():
    """Archive a copy in the task tree; never use copies for request claims."""
    from enginetailor.models.clef_flash.protocol_contract import EXECUTION_CAMPAIGN_PATH, data_path
    value = os.environ.get("ENGINETAILOR_REQUEST_BUDGET")
    if not value:
        return
    ledger = Path(value)
    if not ledger.is_absolute() or ledger.parent != data_path(EXECUTION_CAMPAIGN_PATH + "/request-budgets") or ledger != ledger.resolve() or ledger.suffix != ".jsonl":
        raise ValueError("cannot mirror a noncanonical request ledger")
    destination = ROOT / "runs" / ledger.stem / "request-protocol"
    destination.mkdir(parents=True, exist_ok=True)
    for source in (ledger, ledger.with_name(ledger.name + ".head.json")):
        if source.is_file() and not source.is_symlink():
            shutil.copyfile(source, destination / source.name)
    evidence = ledger.parent / (ledger.stem + ".evidence")
    if evidence.is_dir() and not evidence.is_symlink():
        for source in evidence.iterdir():
            if source.is_file() and not source.is_symlink():
                shutil.copyfile(source, destination / source.name)
    if ledger.is_file():
        try:
            header = json.loads(ledger.read_bytes().splitlines()[0])
        except (ValueError, IndexError):
            return
        (destination / "scope.json").write_text(json.dumps(header.get("scope"), indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--role", choices=("worker", "verifier"))
    parser.add_argument("--side", choices=("A", "B"))
    args = parser.parse_args()
    if args.arm:
        if not all((args.checkout, args.inputs, args.output, args.role, args.side)) or args.negative_control:
            parser.error("an isolated arm requires checkout, inputs, output, role and side")
        arm(args.checkout.resolve(), args.inputs.resolve(), args.output.resolve(), args.role, args.side)
        return
    try:
        try:
            faithful(args.negative_control)
        finally:
            mirror_evidence()
    except Exception as error:
        print(("CONTROL" if args.negative_control else "GATE") + " FAIL:", type(error).__name__, str(error), flush=True)
        raise SystemExit(1)
    print("CONTROL PASS" if args.negative_control else "GATE PASS", flush=True)


if __name__ == "__main__":
    main()
