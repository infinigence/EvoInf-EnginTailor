"""Reassess immutable worker observations; spend only their four unspent claims."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import explore_gate as screen
from . import request_budget as budget
from .contract import read_json, sha256
from .protocol_contract import (BINDINGS, CAMPAIGN_PATH, data_path, load_experiment,
                                remaining_seconds, source_commit, validate_bindings, validate_environment)
from .review import canonical, semantic, semantic_hash, validate_review

ROOT = Path(__file__).resolve().parents[3]
FAMILY = "enginetailor/models/clef_flash"
PERFORMANCE_PATH = CAMPAIGN_PATH + "/amendments/PERFORMANCE-SHARE-v3.md"
PROTECTED_DIFFERENCES = {FAMILY + "/explore_gate.py", FAMILY + "/reassess_gate.py", FAMILY + "/run.py"}


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def source_inventory(root, commit):
    result = {}
    for raw in git(root, "ls-tree", "-r", "-z", commit, "--", FAMILY, "enginetailor/__init__.py", "enginetailor/models/__init__.py").split(b"\0"):
        if raw:
            metadata, path = raw.decode().split("\t", 1)
            mode, kind, blob = metadata.split()
            if kind != "blob" or mode not in {"100644", "100755"}:
                raise ValueError("runtime closure contains a nonregular Git object")
            result[path] = {"mode": mode, "git_blob": blob}
    return result


def runtime_equivalence(root, candidate, manifest):
    old = source_inventory(root, manifest["old_candidate_commit"])
    new = source_inventory(root, candidate)
    if old != manifest["runtime_inventory"]:
        raise ValueError("old complete runtime inventory differs from the reviewed manifest")
    exceptions = manifest["protected_source_differences"]
    if set(exceptions) - PROTECTED_DIFFERENCES:
        raise ValueError("runtime equivalence cannot exempt a prediction/helper module")
    changed = {path for path in old.keys() | new.keys() if old.get(path) != new.get(path)}
    if changed != set(exceptions):
        raise ValueError("runtime closure differs outside exact protected judge changes: " + repr(sorted(changed ^ set(exceptions))))
    for path, expected in exceptions.items():
        prior = old.get(path)
        actual = new.get(path)
        if actual is None or expected != {"old_git_blob": prior["git_blob"] if prior else None,
                "new_sha256": hashlib.sha256(git(root, "show", candidate + ":" + path)).hexdigest(), "new_mode": actual["mode"]}:
            raise ValueError("protected judge bytes differ from the reviewed exception: " + path)
    def prediction_tree(commit):
        tree = ast.parse(git(root, "show", commit + ":" + FAMILY + "/run.py").decode())
        tree.body = [node for node in tree.body if not (isinstance(node, ast.FunctionDef) and node.name == "_request_authority")]
        return ast.dump(tree)
    if prediction_tree(manifest["old_candidate_commit"]) != prediction_tree(candidate):
        raise ValueError("prediction module changed beyond the reviewed request-authority function")
    for name in ("arm", "execute_requests", "compare_observations", "corruption_controls"):
        def function(commit):
            tree = ast.parse(git(root, "show", commit + ":" + FAMILY + "/explore_gate.py").decode())
            return ast.dump(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name))
        if function(manifest["old_candidate_commit"]) != function(candidate):
            raise ValueError("reused arm/correctness helper semantics changed: " + name)
    return {"old_candidate_commit": manifest["old_candidate_commit"], "new_candidate_commit": candidate,
            "runtime_inventory_sha256": budget.digest(old), "protected_source_differences": exceptions,
            "prediction_runtime_equal": True, "arm_helpers_ast_equal": True}


def load_manifest(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError("reassessment manifest changed")
    manifest = read_json(path.read_text())
    if manifest.get("schema") != "enginetailor.clef_reassessment.v3" or manifest.get("ledger_prefix_lines") != 17:
        raise ValueError("reassessment requires the exact sixteen-claim prior round")
    for name, digest in manifest["files"].items():
        if sha256(data_path(name)) != digest:
            raise ValueError("immutable reassessment evidence changed: " + name)
    if manifest["old_contract_path"] not in manifest["files"] or manifest["old_contract_sha256"] != manifest["files"][manifest["old_contract_path"]]:
        raise ValueError("old compiled contract binding is missing")
    if set(manifest["artifacts"]) != {"worker_inputs", "worker_A", "worker_B", "pairs", "review", "controls", "result", "audit"}:
        raise ValueError("complete archived worker evidence roles are required")
    if any(path not in manifest["files"] for path in manifest["artifacts"].values()):
        raise ValueError("an archived evidence role is not hash-bound")
    return manifest


def ledger_prefix(ledger, manifest):
    raw = ledger.read_bytes()
    lines = raw.splitlines(keepends=True)
    if len(lines) < 17 or any(not line.endswith(b"\n") for line in lines):
        raise ValueError("old request ledger prefix is incomplete")
    prefix = b"".join(lines[:17])
    if hashlib.sha256(prefix).hexdigest() != manifest["ledger_prefix_sha256"]:
        raise ValueError("old sixteen-claim prefix changed")
    header = json.loads(lines[0])
    scope = header["scope"]
    budget.validate_scope(scope)
    if (scope["round_id"], scope["candidate_commit"], scope["baseline_commit"], scope["contract_sha256"], budget.digest(scope)) != (
            manifest["old_round_id"], manifest["old_candidate_commit"], manifest["old_baseline_commit"], manifest["old_contract_sha256"], manifest["scope_sha256"]):
        raise ValueError("old source, contract or request scope differs")
    events = budget.verify(ledger, scope)
    if len(events) not in {16, 20} or events[15]["sha256"] != manifest["ledger_claim16_sha256"]:
        raise ValueError("reassessment requires an intact unspent or completed old allowance")
    if any(row["request"]["role"] != "worker" for row in events[:16]):
        raise ValueError("old prefix is not precisely the worker allocation")
    return scope, events


def arm_evidence(result, side, role, scope, events, frozen_identity):
    expected = [(i + 1, item) for i, item in enumerate(scope["schedule"]) if item["role"] == role and item["arm"] == side]
    if result.get("source_commit") != scope["baseline_commit" if side == "A" else "candidate_commit"] or result.get("scope_sha256") != budget.digest(scope) or result.get("role") != role or result.get("arm") != side:
        raise ValueError("arm source, scope or role differs")
    rows = result.get("rows", [])
    if len(rows) != len(expected):
        raise ValueError("arm request count differs")
    for row, (sequence, request) in zip(rows, expected):
        if row.get("id") != request["case_id"] or row.get("purpose") != request["purpose"] or row.get("claim_sequence") != sequence or sequence > len(events) or row.get("claim_sha256") != events[sequence - 1]["sha256"]:
            raise ValueError("arm request has no exact corresponding claim")
    for key in ("model", "revision", "files", "backbone_weight_keys", "head_weight_keys", "versions", "backend", "head_dtype", "reference_sha256", "callables"):
        if key not in result.get("identity", {}) or result["identity"][key] != frozen_identity.get(key):
            raise ValueError("arm loader identity differs: " + key)
    actual = result.get("actual_callables", {})
    if set(actual) != {"model", "backbone", "text_model", "joint_head"} or any(not isinstance(v, str) or not v.startswith(("enginetailor.models.clef_flash.", "mlx_vlm.", "mlx_lm.", "mlx.")) for v in actual.values()):
        raise ValueError("actual callable provenance differs")
    selected = result.get("selected_logits_callable")
    if not isinstance(selected, str) or not selected.startswith(("enginetailor.models.clef_flash.", "mlx.")):
        raise ValueError("selected logits callable provenance differs")


def audit_saved(manifest, scope, events, cases, labels, stock, noise, frozen_identity):
    paths = {name: data_path(path) for name, path in manifest["artifacts"].items()}
    if any((paths["worker_inputs"].parent / name).exists() for name in ("worker.json", "worker.sha256")):
        raise ValueError("the historical failed round must remain without a worker PASS seal")
    inputs = read_json(paths["worker_inputs"].read_text())
    if inputs["scope"] != scope or inputs["ledger"] != str(data_path(manifest["ledger_path"])) or inputs["cases"] != [{"id": c["id"], "record": c["record"]} for c in cases]:
        raise ValueError("stored worker inputs differ from the exact frozen scope")
    arms = {side: read_json(paths["worker_" + side].read_text()) for side in ("A", "B")}
    for side, result in arms.items():
        arm_evidence(result, side, "worker", scope, events, frozen_identity)
    outputs = screen.compare_observations(cases, labels, stock, arms, "worker")
    metrics = screen.performance(arms, "worker", noise, True)
    controls = screen.corruption_controls(cases, labels, stock, outputs)
    if controls != read_json(paths["controls"].read_text()):
        raise ValueError("stored corruption controls differ from recomputation")
    pairs = "".join(json.dumps({"case": c, "original": semantic(a), "candidate": semantic(b)}, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for c, a, b in zip(cases, stock, outputs))
    if paths["pairs"].read_text() != pairs:
        raise ValueError("archived full original/candidate pairs differ")
    review = validate_review(paths["review"], candidate_commit=scope["candidate_commit"], pairs_path=paths["pairs"],
                            candidate_hash=semantic_hash(outputs), original_hash=scope["original_manifest_sha256"], cases=cases,
                            evidence_bindings={"scope_sha256": budget.digest(scope), "amendment_sha256": scope["amendment_sha256"]})
    prior = read_json(paths["audit"].read_text())
    if prior.get("gate") != "FAIL" or prior.get("candidate_commit") != scope["candidate_commit"] or prior.get("total_claims") != 16:
        raise ValueError("historical failed audit/source is not preserved")
    for key in ("baseline_ms", "candidate_ms", "case_gains", "geomean_gain", "frozen_aa_noise"):
        if prior["performance"][key] != metrics[key]:
            raise ValueError("saved performance differs from exact recomputation: " + key)
    return {"performance": metrics, "controls": controls, "candidate_outputs": outputs,
            "archived_review_sha256": sha256(paths["review"]), "archived_pairs_sha256": sha256(paths["pairs"]),
            "historical_gate": "FAIL", "historical_worker_seal": "absent; no retroactive worker PASS", "reviewer": review["reviewer"]}


def context():
    from orchestrate.task_contract import verify_compiled_contract
    contract = verify_compiled_contract(ROOT / "TASK.md", ROOT / ".task-contract.json", repo_root=ROOT)
    protocol = contract.get("request_protocol", {})
    required = {"validation_protocol_version": 2, "validation_scope": "reassessment", "model_request_limit": 20,
                "worker_request_limit": 0, "verifier_request_limit": 4,
                "performance_amendment_path": PERFORMANCE_PATH,
                "performance_amendment_sha256": screen.PERFORMANCE_AMENDMENT_SHA256}
    if any(protocol.get(k) != v for k, v in required.items()) or sha256(data_path(PERFORMANCE_PATH)) != screen.PERFORMANCE_AMENDMENT_SHA256:
        raise ValueError("reassessment requires the compiled owner-approved 20/0/4 amendment")
    role = os.environ.get("ENGINETAILOR_REQUEST_ROLE", "worker")
    if role not in {"worker", "verifier"}:
        raise ValueError("invalid reassessment role")
    manifest = load_manifest(data_path(protocol["reassessment_manifest_path"]), protocol["reassessment_manifest_sha256"])
    ledger = data_path(manifest["ledger_path"])
    if ledger != data_path(CAMPAIGN_PATH + "/request-budgets/" + manifest["old_round_id"] + ".jsonl") or protocol.get("ledger_round_id") != manifest["old_round_id"] or os.environ.get("ENGINETAILOR_REQUEST_BUDGET") != str(ledger) or os.environ.get("ENGINETAILOR_REQUEST_ROUND") != manifest["old_round_id"]:
        raise ValueError("reassessment cannot change or reset the old round ledger")
    scope, events = ledger_prefix(ledger, manifest)
    if protocol.get("protocol_amendment_path") != scope["amendment_path"] or protocol.get("protocol_amendment_sha256") != scope["amendment_sha256"] or sha256(data_path(scope["amendment_path"])) != scope["amendment_sha256"]:
        raise ValueError("original request-cap amendment binding differs")
    if scope["original_manifest_sha256"] != BINDINGS[CAMPAIGN_PATH + "/original/manifest.json"] or scope["environment_sha256"] != BINDINGS[CAMPAIGN_PATH + "/bootstrap/environment.json"]:
        raise ValueError("old observations use another original corpus or environment")
    # Bind the original compiled judge and request schedule without executing it.
    old_bindings = ast.literal_eval(next(node.value for node in ast.parse(git(ROOT, "show", scope["candidate_commit"] + ":" + FAMILY + "/protocol_contract.py").decode()).body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BINDINGS" for t in node.targets)))
    expected_protocol = budget.digest({"bindings": old_bindings,
        "gate": hashlib.sha256(git(ROOT, "show", scope["candidate_commit"] + ":" + FAMILY + "/explore_gate.py")).hexdigest(),
        "budget": hashlib.sha256(git(ROOT, "show", scope["candidate_commit"] + ":" + FAMILY + "/request_budget.py")).hexdigest()})
    if expected_protocol != scope["protocol_sha256"] or old_bindings != BINDINGS:
        raise ValueError("old source-bound protocol differs")
    candidate = source_commit(ROOT)
    equivalence = runtime_equivalence(ROOT, candidate, manifest)
    validate_environment()
    all_cases, all_labels, originals = load_experiment()
    by_id, frozen = {c["id"]: c for c in all_cases}, {r["id"]: r for r in originals}
    cases = [by_id[cid] for cid in budget.CASE_IDS]
    labels = {cid: all_labels[cid] for cid in budget.CASE_IDS}
    stock = [frozen[cid] for cid in budget.CASE_IDS]
    for case, original, bound in zip(cases, stock, scope["cases"]):
        if budget.digest(case["record"]) != bound["record_sha256"] or budget.digest(original["encoded"]) != bound["encoded_sha256"]:
            raise ValueError("old selected request or encoding differs")
    noise = read_json(data_path(CAMPAIGN_PATH + "/bootstrap/aa-calibration.json").read_text())["noise_floor"]
    identity = read_json(data_path(CAMPAIGN_PATH + "/original/identity.json").read_text())
    destination = ROOT / "runs" / protocol["round_id"] / "request-reassessment"
    binding = {"new_candidate_commit": candidate, "old_candidate_commit": scope["candidate_commit"],
               "new_contract_sha256": sha256(ROOT / ".task-contract.json"), "manifest_sha256": protocol["reassessment_manifest_sha256"],
               "performance_amendment_sha256": screen.PERFORMANCE_AMENDMENT_SHA256,
               "old_ledger_prefix_sha256": manifest["ledger_prefix_sha256"], "scope_sha256": budget.digest(scope),
               "runtime_equivalence": equivalence}
    return ledger, role, manifest, scope, events, cases, labels, stock, noise, identity, destination, binding


def faithful(negative_control=False):
    from .bench import baseline_tree, run_child
    ledger, role, manifest, scope, events, cases, labels, stock, noise, identity, destination, binding = context()
    audit = audit_saved(manifest, scope, events, cases, labels, stock, noise, identity)
    destination.mkdir(parents=True, exist_ok=True)
    if negative_control:
        receipt_role = "verifier" if len(events) == 20 else "worker"
        receipt_path = destination / (receipt_role + ".json")
        receipt = read_json(receipt_path.read_text())
        if receipt.get("binding") != binding or receipt.get("actual_model_requests") != (4 if receipt_role == "verifier" else 0):
            raise ValueError("control requires the new bound reassessment receipt")
        if receipt_role == "verifier":
            if receipt.get("ledger_final_sha256") != events[-1]["sha256"] or receipt.get("round_total_model_requests") != 20:
                raise ValueError("control receipt does not bind the completed old allowance")
            for name, expected in receipt["files"].items():
                if Path(name).name != name or sha256(destination / name) != expected:
                    raise ValueError("new verifier evidence changed before control")
        else:
            if read_json((destination / "worker-seal.json").read_text()) != {"sha256": sha256(receipt_path), "binding": binding}:
                raise ValueError("new CPU worker audit seal changed")
        screen.corruption_controls(cases, labels, stock, audit["candidate_outputs"])
        return
    path = destination / (role + ".json")
    if path.exists():
        raise ValueError("reassessment role already has a receipt; no rerun")
    if role == "worker":
        if len(events) != 16:
            raise ValueError("worker audit must precede the independent remaining four calls")
        receipt = {"schema": "enginetailor.clef_reassessment_worker.v3", "binding": binding, "actual_model_requests": 0,
                   "independent_verified": False, "screening_only": True, "final_quality_qualified": False, **audit}
        screen.save(path, receipt)
        screen.save(destination / "worker-seal.json", {"sha256": sha256(path), "binding": binding})
    else:
        worker_path = destination / "worker.json"
        seal = read_json((destination / "worker-seal.json").read_text())
        worker = read_json(worker_path.read_text())
        if seal != {"sha256": sha256(worker_path), "binding": binding} or worker.get("binding") != binding or worker.get("actual_model_requests") != 0:
            raise ValueError("new worker CPU audit is missing, changed or bound to another source")
        if len(events) != 16:
            raise ValueError("old allowance already consumed; no repeated independent draw")
        inputs = destination / "verifier-inputs.json"
        screen.save(inputs, {"ledger": str(ledger), "scope": scope, "cases": [{"id": c["id"], "record": c["record"]} for c in cases]})
        arms = {}
        with baseline_tree(ROOT, scope["candidate_commit"]) as old_candidate, baseline_tree(ROOT, scope["baseline_commit"]) as old_baseline:
            for side, checkout in (("B", old_candidate), ("A", old_baseline)):
                output = destination / ("verifier-" + side + ".json")
                run_child([sys.executable, str(Path(screen.__file__).resolve()), "--arm", "--checkout", str(checkout),
                           "--inputs", str(inputs), "--output", str(output), "--role", "verifier", "--side", side],
                          cwd=checkout, log=output.with_suffix(".log"), timeout_seconds=remaining_seconds(600))
                result = read_json(output.read_text())
                # Intermediate18 claims are valid here; prefix bytes remain exact.
                now = budget.verify(ledger, scope)
                arm_evidence(result, side, "verifier", scope, now, identity)
                arms[side] = result
        scope_again, events = ledger_prefix(ledger, manifest)
        if scope_again != scope or len(events) != 20:
            raise ValueError("independent verification did not finish exactly the old twenty-request allowance")
        screen.compare_observations(cases, labels, stock, arms, "verifier")
        metrics = screen.performance(arms, "verifier", noise, True)
        metrics["anchor_active_memory_growth_bytes"] = {side: result["rows"][1]["active"] - result["rows"][0]["active"] for side, result in arms.items()}
        metrics["anchor_active_memory_growth_limit_bytes"] = 2 * 1024**2
        validate_bindings()
        validate_environment()
        if source_commit(ROOT) != binding["new_candidate_commit"] or runtime_equivalence(ROOT, binding["new_candidate_commit"], manifest) != binding["runtime_equivalence"]:
            raise ValueError("new candidate/runtime binding changed")
        old_end = datetime.fromisoformat(events[15]["claimed_utc"])
        new_start = datetime.fromisoformat(events[16]["claimed_utc"])
        mirror_ledger()
        receipt = {"schema": "enginetailor.clef_reassessment_verifier.v3", "binding": binding, "actual_model_requests": 4,
                   "round_total_model_requests": 20, "ledger_final_sha256": events[-1]["sha256"], "historical_gate": "FAIL",
                   "screening_only": True, "final_quality_qualified": False, "worker_performance": audit["performance"],
                   "performance": metrics, "worker_to_verifier_elapsed_seconds": (new_start - old_end).total_seconds(),
                   "limitations": "Stored worker A7 then B9 samples precede verifier B2 then A2. One warmed independent anchor pair; no full-suite quality claim. Pinned environment payloads/hardware match; thermal state, other applications and paging are not controlled.",
                   "files": {p.name: sha256(p) for p in destination.iterdir() if p.is_file()}}
        screen.save(path, receipt)
    print("screen6_geomean_request_ms", audit["performance"]["candidate_ms"], flush=True)


def mirror_ledger():
    try:
        contract = read_json((ROOT / ".task-contract.json").read_text())
        protocol = contract["request_protocol"]
        round_id = protocol["round_id"]
        ledger = Path(os.environ["ENGINETAILOR_REQUEST_BUDGET"])
    except (OSError, KeyError):
        return
    if protocol.get("validation_scope") != "reassessment" or not isinstance(round_id, str) or not round_id or round_id in {".", ".."} or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in round_id):
        raise ValueError("cannot archive an invalid new reassessment task identity")
    if ledger.parent != data_path(CAMPAIGN_PATH + "/request-budgets") or ledger != ledger.resolve() or ledger.suffix != ".jsonl" or ledger.stem != protocol.get("ledger_round_id"):
        raise ValueError("cannot archive a noncanonical old ledger")
    destination = ROOT / "runs" / round_id / "request-reassessment"
    destination.mkdir(parents=True, exist_ok=True)
    for source in (ledger, ledger.with_name(ledger.name + ".head.json")):
        if source.is_file() and not source.is_symlink():
            shutil.copyfile(source, destination / source.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    try:
        try:
            faithful(args.negative_control)
        finally:
            mirror_ledger()
    except Exception as error:
        print(("CONTROL" if args.negative_control else "GATE") + " FAIL:", type(error).__name__, str(error), flush=True)
        raise SystemExit(1)
    print("CONTROL PASS" if args.negative_control else "GATE PASS", flush=True)


if __name__ == "__main__":
    main()
