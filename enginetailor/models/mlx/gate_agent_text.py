"""Independent round32 quality and fixed perf8 source-gain authority.

The canonical verifier holds the common Metal lock. Direct model invocations
also need lock_run.py and a finite deadline. No mode omits a quality case.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import time

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.mlx.agent_text_protocol import (
    GATE_MODULE, LIMIT, METRIC, PAIRS, PERFORMANCE_IDS, PROTOCOL, canonical_hash,
    decide_pairs, numerical_decision, round_case_ids)
from enginetailor.models.mlx import gate_semantic_agent_text as semantic
from orchestrate.semantic_compare import baseline_worktree, clean_commit, commit_pin, git, sha256
from orchestrate.acceptance_runner import _run_captured


def evidence_root(root):
    branch = git(root, "branch", "--show-current")
    if not branch.startswith("task/"):
        raise ValueError("text-agent gate requires a bounded task worktree")
    return Path(root) / "runs" / branch[5:]


def validate_mode_contract(root, mode):
    contract, _pins, _paths = semantic.load_pins(root)
    modes = [arg.split("=", 1)[1] for arg in contract["acceptance"]["argv"] if arg.startswith("--mode=")]
    if modes != [mode]:
        raise ValueError("gate mode differs from the compiled task")
    policy = contract["policy"]
    if mode == "gain":
        if policy["change_class"] != "candidate":
            raise ValueError("source gain requires a candidate task")
    elif (policy["change_class"] != "measurement" or policy["integration_policy"] != "archive_only"
            or policy["source_change_paths"]):
        raise ValueError("calibrate/qualify require a read-only archive-only task")
    if (contract["benchmark"]["primary_metric"] != METRIC
            or contract["benchmark"]["repeats"] != 6 or contract["benchmark"]["direction"] != "lower"):
        raise ValueError("task metric differs from the fixed text-agent protocol")
    return contract


def source_pair(root, mode):
    candidate = clean_commit(Path(root))
    base = commit_pin(Path(root), (Path(root) / ".task-base").read_text().strip())
    if mode != "gain":
        if candidate != base:
            raise ValueError("read-only measurement source moved from dispatch base")
    elif candidate == base or git(root, "merge-base", base, candidate) != base:
        raise ValueError("gain requires a committed descendant of the immutable dispatch base")
    return base, candidate


def collect_child(root, source, output, snapshot, materialized, *, role="candidate", ids=None,
                  reference=None, warmup=False):
    from enginetailor.models.mlx import agent_text_eval as runner
    fd = runner.inherited_metal_lock_fd()
    argv = [sys.executable, "-P", str(Path(runner.__file__).resolve()), "collect",
        "--materialized", str(materialized), "--output", str(output),
        "--runtime-worktree", str(root), "--expected-commit", source,
        "--snapshot", str(snapshot), "--role", role, "--no-resume", "--lock-fd", str(fd)]
    if ids is not None:
        for case in ids:
            argv += ["--case-id", case]
    if reference is not None:
        argv += ["--reference", str(reference)]
    if warmup:
        argv.append("--warmup")
    from enginetailor.models.mlx.bench_realqa import child_environment
    code, _output = _run_captured(argv, cwd=Path(root), environment=child_environment(snapshot),
                                   timeout_seconds=runner.check_deadline())
    if code:
        raise ValueError(f"text-agent {role} child failed with status {code}; partial evidence retained")
    return runner.load_collection(output)


def validate_collector_binding(binding, role, *, proof=False):
    """Only numerical originals and explicit oracle proofs admit the new collector."""
    from enginetailor.models.mlx import agent_text_eval as runner
    if "oracle_lifetime" in binding:
        from enginetailor.models.mlx import agent_text_oracle_lifetime as lifetime
        if role != "numerical_reference" and not (proof and role == "oracle_teacher_forced"):
            raise ValueError("oracle lifetime collector is forbidden for behavioral, candidate or performance evidence")
        lifetime.check_sources(binding)
        if (binding["role"] != role or binding["warmup"] is not False
                or binding["selection"] != "pytorch_mps" or binding["numerical_threshold"] != 0.98
                or binding["oracle_prefill"] != {"strategy": "fixed_chunks", "chunk_size": 512}):
            raise ValueError("oracle lifetime collector role or numerical protocol differs")
    elif binding["collector_sha256"] != sha256(Path(runner.__file__)):
        raise ValueError("collection helper source changed")


def load_numerical_collection(path):
    from enginetailor.models.mlx import agent_text_eval as runner
    data = runner.load_collection(path)
    validate_collector_binding(data["manifest"]["binding"], "numerical_reference")
    if "oracle_lifetime" in data["manifest"]["binding"]:
        from enginetailor.models.mlx import agent_text_oracle_lifetime as lifetime
        data = lifetime.load_collection(path)
    return data


def validate_collection(data, *, source, role, materialized, ids, reference_receipt=None, warmup=False):
    binding = data["manifest"]["binding"]
    validate_collector_binding(binding, role)
    oracle_paths = ("enginetailor/models/mlx/m4/reference.py", "enginetailor/checkpoint.py", "enginetailor/kv_cache.py")
    if (data["receipt"].get("status") != "completed" or binding["source"]["commit"] != source
            or binding["role"] != role or binding["materialized"] != materialized["binding"]
            or binding["case_ids"] != list(ids) or binding["warmup"] != warmup
            or binding["oracle_sha256"] != {name: sha256(CONTROL_ROOT / name) for name in oracle_paths}
            or binding["reference_receipt_sha256"] != reference_receipt
            or [row["id"] for row in data["rows"]] != list(ids)
            or binding["selection"] != ("public" if role == "behavioral_reference" else
                                         "pytorch_mps" if role == "numerical_reference" else "fusion")):
        raise ValueError("collection provenance, source, role, selection or full scope differs")
    if any(row.get("error") or not row["token_ids"] for row in data["rows"]):
        raise ValueError("failed, unsupported or incomplete cases block acceptance")
    if role != "numerical_reference":
        environment = binding["environment"]
        device = environment["mlx_device"]
        if (device.get("device_name") != "Apple M4" or device.get("memory_size") != LIMIT
                or environment["packages"].get("mlx") != "0.31.2"
                or environment["packages"].get("mlx-lm") != "0.31.3"):
            raise ValueError("text-agent hardware or pinned MLX environment differs")
        for row in data["rows"]:
            memory_observations(row)
    return binding


def memory_observations(row):
    """Check active peaks and contemporaneous active+cache snapshots separately."""
    memory = row.get("memory", {})
    if not isinstance(memory, dict):
        raise ValueError("request memory snapshots must be mappings")
    snapshots = [row.get("runtime_preparation_memory", {}),
                 memory.get("before", {}), memory.get("after", {})]
    peaks, observed_totals = [], []
    for stats in snapshots:
        if not isinstance(stats, dict):
            raise ValueError("preparation/before/after memory snapshots must be mappings")
        active, cached, peak = (stats.get(key) for key in ("active_bytes", "cache_bytes", "peak_bytes"))
        if any(type(value) is not int or value < 0 for value in (active, cached, peak)):
            raise ValueError("memory snapshots require nonnegative integer active, cache and peak bytes")
        if peak > LIMIT or active + cached > LIMIT:
            raise ValueError("active allocator peak or observed active+cache exceeds16GiB")
        peaks.append(peak)
        observed_totals.append(active + cached)
    return {"peak_memory_bytes": max(peaks),
            "max_observed_active_plus_cache_bytes": max(observed_totals),
            "full_lifetime_reserved_peak_bytes": None}


def normalized_rows(data):
    return [{**row, "finish_reason": "eos" if row["finish_reason"] == "stop" else row["finish_reason"],
             "visible_tokens": row["timing"]["non_eos_output_tokens"],
             **memory_observations(row)}
            for row in data["rows"]]


ORACLE_LIFETIME_PROOF_IDS = ("extract-en--short--natural", "memory-en--8k--middle")


def oracle_evidence_path(descriptor, *, control_root=None, review=False):
    root = Path(control_root or CONTROL_ROOT).resolve(strict=True)
    raw = descriptor["path"]
    relative = PurePosixPath(raw)
    path = root / relative
    if (not relative.parts or relative.parts[0] not in {"campaigns", "targets"}
            or relative.is_absolute() or ".." in relative.parts or str(relative) != raw
            or path.resolve(strict=True) != path or not path.is_relative_to(root)):
        raise ValueError("oracle adaptation evidence path is not canonical and contained")
    bound = path if review else path / "receipt.json"
    if (not bound.is_file() or bound.is_symlink()
            or sha256(bound) != descriptor["sha256" if review else "receipt_sha256"]):
        raise ValueError("oracle adaptation evidence binding changed")
    return path


def validate_oracle_approval(numerical, paths, *, control_root=None):
    """Compose the existing prefill review with proof from the exact new collector."""
    from enginetailor.models.mlx import agent_text_eval as runner
    binding = numerical["manifest"]["binding"]
    validate_collector_binding(binding, "numerical_reference")
    if "oracle_lifetime" not in binding:
        return _validate_chunked_oracle_approval(numerical, paths, control_root=control_root)
    from enginetailor.models.mlx import agent_text_oracle_lifetime as lifetime
    if "oracle_review" not in paths:
        raise ValueError("oracle lifetime originals require a versioned approval")
    review = json.loads(paths["oracle_review"].read_text())
    if (review.get("schema") != "enginetailor.text_agent_oracle_review.v2"
            or review.get("verdict") != "approved" or review.get("strategy") != binding["oracle_prefill"]
            or review.get("collector_sha256") != binding["collector_sha256"]
            or review.get("oracle_lifetime") != binding["oracle_lifetime"]
            or review.get("oracle_sha256") != binding["oracle_sha256"]
            or len(review.get("reason", "").strip()) < 24):
        raise ValueError("oracle lifetime approval differs from the exact collector and policy")
    reviewer = review.get("reviewer", {})
    if (reviewer.get("kind") not in {"agent", "human"} or not reviewer.get("name", "").strip()
            or len(reviewer.get("method", "").strip()) < 16):
        raise ValueError("oracle lifetime approval requires an identified reviewer")
    prior = oracle_evidence_path(review["chunked_review"], control_root=control_root, review=True)
    old_binding = {key: value for key, value in binding.items() if key != "oracle_lifetime"}
    old_binding["collector_sha256"] = binding["oracle_lifetime"]["helper_sha256"]
    chunked = _validate_chunked_oracle_approval({"manifest": {"binding": old_binding}},
        {"oracle_review": prior}, control_root=control_root)
    proof = review["lifetime_proof"]
    if set(proof) != {"reference", "free", "teacher"}:
        raise ValueError("oracle lifetime proof requires reference, free and teacher collections")
    evidence, collections = {}, {}
    for name, role in (("reference", "numerical_reference"), ("free", "numerical_reference"),
                       ("teacher", "oracle_teacher_forced")):
        path = oracle_evidence_path(proof[name], control_root=control_root)
        evidence[name] = path
        data = runner.load_collection(path) if name == "reference" else lifetime.load_collection(path)
        observed = data["manifest"]["binding"]
        validate_collector_binding(observed, role, proof=True)
        if (("oracle_lifetime" in observed) != (name != "reference")
                or observed["role"] != role or observed["selection"] != "pytorch_mps"
                or observed["warmup"] is not False or observed["case_ids"] != list(ORACLE_LIFETIME_PROOF_IDS)
                or observed["oracle_prefill"] != {"strategy": "fixed_chunks", "chunk_size": 512}
                or observed["reference_receipt_sha256"] != (proof["reference"]["receipt_sha256"] if name == "teacher" else None)
                or any(observed[key] != binding[key] for key in
                       ("source", "snapshot", "materialized", "oracle_sha256", "generation", "versions",
                        "eos_token_ids", "vocab_size", "suite_scoring_sha256"))
                or [row["id"] for row in data["rows"]] != list(ORACLE_LIFETIME_PROOF_IDS)
                or any(row.get("error") or not row["token_ids"] for row in data["rows"])):
            raise ValueError("oracle lifetime proof source, inputs, role or complete scope differs")
        collections[name] = data
    comparisons = []
    for original, free, teacher in zip(*(collections[name]["rows"] for name in ("reference", "free", "teacher"))):
        if (any(original[key] != free[key] for key in
                ("id", "request", "prompt_ids", "token_ids", "text", "raw_text", "finish_reason"))
                or teacher["prompt_ids"] != original["prompt_ids"]
                or teacher["reference_token_ids"] != original["token_ids"]
                or teacher["request"] != original["request"] or teacher["finish_reason"] != "teacher_forced"):
            raise ValueError("oracle lifetime proof changed the frozen output or teacher trajectory")
        agreement = runner.numerical_agreement(teacher["token_ids"], original["token_ids"], vocab_size=binding["vocab_size"])
        control = runner.numerical_agreement(teacher["token_ids"], original["token_ids"], vocab_size=binding["vocab_size"], corrupt=True)
        if (teacher["agreement"] != agreement or teacher["negative_control"] != control
                or not agreement["passed"] or control["passed"]):
            raise ValueError("oracle lifetime proof numerical parity or shifted-token control failed")
        prefixes = []
        for name, row in (("free", free), ("teacher", teacher)):
            transport = evidence[name] / row["oracle_lifetime"]["transport_manifest"]
            prefixes.append(json.loads(transport.read_text())["final_prefix_bindings"])
        if prefixes[0] != prefixes[1]:
            raise ValueError("oracle lifetime free and teacher final cache prefixes differ")
        comparisons.append({"id": original["id"], "agreement": agreement, "negative_control": control,
                            "final_prefix_sha256": canonical_hash(prefixes[0])})
    return {"review_sha256": sha256(paths["oracle_review"]), "chunked_review": chunked,
            "lifetime_proof_sha256": canonical_hash({"receipts": proof, "cases": comparisons})}


def _validate_chunked_oracle_approval(numerical, paths, *, control_root=None):
    """A chunked numerical baseline needs separately reviewed adaptation evidence."""
    from enginetailor.models.mlx import agent_text_eval as runner
    binding = numerical["manifest"]["binding"]
    strategy = binding["oracle_prefill"]
    if strategy == {"strategy": "full_prompt", "chunk_size": None}:
        return None
    if strategy != {"strategy": "fixed_chunks", "chunk_size": 512} or "oracle_review" not in paths:
        raise ValueError("adapted numerical oracle lacks a dispatch-bound review")
    review = json.loads(paths["oracle_review"].read_text())
    if (review.get("schema") != "enginetailor.text_agent_oracle_review.v1"
            or review.get("strategy") != strategy or review.get("verdict") != "approved"
            or review.get("collector_sha256") != binding["collector_sha256"]
            or review.get("oracle_sha256") != binding["oracle_sha256"]
            or len(review.get("reason", "").strip()) < 24):
        raise ValueError("oracle adaptation review differs from the exact reference implementation")
    reviewer = review.get("reviewer", {})
    if (reviewer.get("kind") not in {"agent", "human"} or not reviewer.get("name", "").strip()
            or len(reviewer.get("method", "").strip()) < 16):
        raise ValueError("oracle adaptation requires an identified reviewer")
    evidence = {}
    for name in ("full_reference", "chunked_teacher"):
        descriptor = review[name]
        path = oracle_evidence_path(descriptor, control_root=control_root)
        evidence[name] = path
        collection = runner.load_collection(path)
        observed = collection["manifest"]["binding"]
        if any(observed[key] != binding[key] for key in
               ("source", "snapshot", "materialized", "collector_sha256", "oracle_sha256")):
            raise ValueError("oracle adaptation review used different source, weights, inputs or judge")
    parity = runner.oracle_parity(evidence["full_reference"], evidence["chunked_teacher"])
    required = {"extract-zh--short--natural", "extract-en--short--natural",
                "summary-zh--2k--middle", "summary-en--2k--middle"}
    if {row["id"] for row in parity["cases"]} != required or len(parity["cases"]) != 4:
        raise ValueError("oracle adaptation lacks the fixed bilingual short/2k comparison")
    if (not parity["aggregate"]["passed"] or any(not row["agreement"]["passed"]
            or row["negative_control"]["passed"] for row in parity["cases"])):
        raise ValueError("oracle adaptation numerical parity or corrupt-output control failed")
    return {"review_sha256": sha256(paths["oracle_review"]), "parity_sha256": canonical_hash(parity)}


def join_outputs(measured, reviewed):
    accepted = {row["id"]: row for row in reviewed}
    for row in measured:
        if row["id"] not in accepted or semantic.answer_payload(row) != semantic.answer_payload(accepted[row["id"]]):
            raise ValueError("actual measured output lacks an exact complete-answer review join")


def run_draw(root, mode, output, snapshot, paths, materialized):
    from enginetailor.models.mlx import agent_text_eval as runner
    base, candidate = source_pair(root, mode)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    request = {"schema": "enginetailor.text_agent_draw.v1", "base_commit": base,
        "candidate_commit": candidate, "protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
        "manifest_sha256": sha256(paths["manifest"]), "started_at_ns": time.time_ns()}
    runner.write_exclusive(output / "request.json", request)
    arms, identities = [], {}
    reference_snapshot = runner.load_collection(paths["reference"])["manifest"]["binding"]["snapshot"]
    with (baseline_worktree(Path(root), base) if mode == "gain" else contextlib.nullcontext(Path(root))) as base_tree:
        for pair, order in enumerate(PAIRS):
            for position, letter in enumerate(order):
                role = "base" if letter == "A" else "candidate"
                tree, source = (base_tree, base) if role == "base" else (Path(root), candidate)
                data = collect_child(tree, source, output / f"arm{len(arms):02d}", snapshot,
                    paths["manifest"].parent, ids=PERFORMANCE_IDS, warmup=True)
                binding = validate_collection(data, source=source, role="candidate", materialized=materialized,
                    ids=PERFORMANCE_IDS, warmup=True)
                if binding["snapshot"] != reference_snapshot:
                    raise ValueError("performance checkpoint differs from the frozen experiment originals")
                identity = {key: binding[key] for key in ("source", "snapshot", "selection", "versions")}
                identity["environment"] = binding["environment"]
                if role in identities and identity != identities[role]:
                    raise ValueError("source execution identity changed between paired arms")
                identities[role] = identity
                arms.append({"pair": pair, "position": position, "role": role, "rows": normalized_rows(data)})
    result = {**decide_pairs(arms), "base_commit": base, "candidate_commit": candidate,
              "execution_identity": identities, "evidence_directory": str(output)}
    runner.write_exclusive(output / "summary.json", result)
    runner.write_exclusive(output / "receipt.json", {"status": "completed",
        "request_sha256": sha256(output / "request.json"), "summary_sha256": sha256(output / "summary.json"),
        "arm_receipts": {f"arm{i:02d}": sha256(output / f"arm{i:02d}" / "receipt.json") for i in range(12)}})
    return result


def load_draw(path, root, mode, materialized):
    from enginetailor.models.mlx import agent_text_eval as runner
    path = Path(path)
    receipt = json.loads((path / "receipt.json").read_text())
    if (receipt.get("status") != "completed" or receipt["request_sha256"] != sha256(path / "request.json")
            or receipt["summary_sha256"] != sha256(path / "summary.json")
            or set(receipt["arm_receipts"]) != {f"arm{i:02d}" for i in range(12)}):
        raise ValueError("paired draw receipt is incomplete or changed")
    base, candidate = source_pair(root, mode)
    expected_sources = {"base": base, "candidate": candidate}
    arms, collections = [], []
    summary = json.loads((path / "summary.json").read_text())
    for pair, order in enumerate(PAIRS):
        for position, letter in enumerate(order):
            index, role = len(arms), "base" if letter == "A" else "candidate"
            arm_path = path / f"arm{index:02d}"
            if sha256(arm_path / "receipt.json") != receipt["arm_receipts"][arm_path.name]:
                raise ValueError("raw paired arm receipt changed")
            data = runner.load_collection(arm_path)
            binding = validate_collection(data, source=expected_sources[role], role="candidate",
                materialized=materialized, ids=PERFORMANCE_IDS, warmup=True)
            warmup_rows = [json.loads((arm_path / runner._case_filename(case, "warmup")).read_text())["row"]
                           for case in PERFORMANCE_IDS]
            validate_collection({**data, "rows": warmup_rows}, source=expected_sources[role], role="candidate",
                materialized=materialized, ids=PERFORMANCE_IDS, warmup=True)
            identity = {key: binding[key] for key in ("source", "snapshot", "selection", "versions")}
            identity["environment"] = binding["environment"]
            if summary["execution_identity"][role] != identity:
                raise ValueError("paired arm execution identity differs from its summary")
            arms.append({"pair": pair, "position": position, "role": role, "rows": normalized_rows(data)})
            data["evidence_directory"] = str(arm_path)
            data["warmup_rows"] = warmup_rows
            collections.append((role, data))
    computed = decide_pairs(arms)
    if (any(summary.get(key) != value for key, value in computed.items())
            or summary["base_commit"] != base or summary["candidate_commit"] != candidate):
        raise ValueError("paired summary does not reproduce from its complete raw arms")
    return summary, collections


def confirmations(root):
    """A successful required verification can be repeated; a failed draw cannot."""
    observed = sorted(Path(root).glob("confirm-*"))
    for path in observed:
        result = path / "result.json"
        if not result.is_file() or json.loads(result.read_text()).get("passed") is not True:
            raise ValueError("earlier same-source confirmation failed or is incomplete; redraw forbidden")
    return observed


def run(root, mode, snapshot, *, corrupt=False, measure_only=False):
    from enginetailor.models.mlx import agent_text_eval as runner
    root = Path(root).resolve(strict=True)
    validate_mode_contract(root, mode)
    _contract, pins, paths = semantic.load_pins(root)
    materialized = runner.load_materialized(paths["manifest"].parent)
    full_ids = [row["id"] for row in materialized["requests"]]
    ids = round_case_ids(full_ids)
    if pins.get("round_case_ids") != ids:
        raise ValueError("compiled round32 cohort differs from the materialized manifest")
    base, candidate = source_pair(root, mode)
    candidate_evidence = evidence_root(root) / "text-agent" / candidate
    if measure_only:
        result = run_draw(root, mode, candidate_evidence / "worker", snapshot, paths, materialized)
        print("TEXT_AGENT_DRAW_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
        return 0 if result["gain_passed" if mode == "gain" else "calibration_passed" if mode == "calibrate" else "guardrails_passed"] else 1
    original = runner.load_collection(paths["reference"])
    numerical = load_numerical_collection(paths["numerical"])
    original_source = original["manifest"]["binding"]["source"]["commit"]
    for role, data in (("behavioral_reference", original), ("numerical_reference", numerical)):
        validate_collection(data, source=original_source, role=role, materialized=materialized,
                            ids=full_ids if role == "behavioral_reference" else ids)
    if original["manifest"]["binding"]["snapshot"] != numerical["manifest"]["binding"]["snapshot"]:
        raise ValueError("behavioral and numerical originals use different checkpoints")
    oracle_review = validate_oracle_approval(numerical, paths)
    semantic_dir = evidence_root(root) / "semantic"
    review = semantic.check_review(root, semantic_dir)
    reviewed = runner.load_collection(semantic_dir / "candidate")
    base_rows = reviewed["rows"]
    if mode == "gain":
        base_dir = evidence_root(root) / "text-agent" / "base-semantic"
        semantic.check_review(root, base_dir, expected_commit=base)
        base_rows = runner.load_collection(base_dir / "candidate")["rows"]
    worker, worker_arms = load_draw(candidate_evidence / "worker", root, mode, materialized) if mode in {"gain", "calibrate"} else (None, [])
    if worker is not None and not worker["gain_passed" if mode == "gain" else "calibration_passed"]:
        raise ValueError("worker paired draw failed its prospective gain/calibration rule")
    earlier = confirmations(candidate_evidence)
    if corrupt:
        if not earlier:
            raise ValueError("negative control requires this exact source's completed independent trajectory collection")
        numeric_path = earlier[-1] / "independent-numerical"
        prediction = runner.load_collection(numeric_path)
        validate_collection(prediction, source=candidate, role="teacher_forced", materialized=materialized,
            ids=ids, reference_receipt=pins["numerical"]["sha256"])
        quality = numerical_decision(prediction["rows"], ids, corrupt=True)
        ok = quality["control_passed"]
        print("TEXT_AGENT_CONTROL_JSON " + json.dumps(quality), flush=True)
        print("CONTROL PASS" if ok else "CONTROL FAIL", flush=True)
        return 0 if ok else 1
    destination = candidate_evidence / f"confirm-{time.time_ns()}"
    destination.mkdir(parents=True, exist_ok=False)
    numeric_path = destination / "independent-numerical"
    # An incomplete or failed same-source attempt permanently occupies this
    # record. Source changes require a new commit and fresh review; no redraw.
    runner.write_exclusive(destination / "admission.json", {"status": "started", "candidate_commit": candidate,
        "trusted_gate_sha256": sha256(Path(__file__)), "started_at_ns": time.time_ns()})
    independent = collect_child(root, candidate, destination / "independent-answers", snapshot,
                                paths["manifest"].parent, ids=ids)
    validate_collection(independent, source=candidate, role="candidate", materialized=materialized, ids=ids)
    join_outputs(independent["rows"], reviewed["rows"])
    if (independent["manifest"]["binding"]["snapshot"] != original["manifest"]["binding"]["snapshot"]
            or independent["manifest"]["binding"]["source"] != reviewed["manifest"]["binding"]["source"]):
        raise ValueError("independent full answers differ from reviewed source/checkpoint bindings")
    prediction = collect_child(root, candidate, numeric_path, snapshot, paths["manifest"].parent,
                               role="teacher_forced", reference=paths["numerical"], ids=ids)
    validate_collection(prediction, source=candidate, role="teacher_forced", materialized=materialized,
        ids=ids, reference_receipt=pins["numerical"]["sha256"])
    reference_rows = {row["id"]: row for row in numerical["rows"]}
    for row in prediction["rows"]:
        if (row["reference_token_ids"] != reference_rows[row["id"]]["token_ids"]
                or row["prompt_ids"] != reference_rows[row["id"]]["prompt_ids"]):
            raise ValueError("teacher forcing trajectory differs from frozen MPS oracle")
    quality = numerical_decision(prediction["rows"], ids)
    if not quality["passed"]:
        raise ValueError("round32 numerical fidelity failed; cohort cases cannot be removed")
    pair = run_draw(root, mode, destination / "independent-draw", snapshot, paths, materialized)
    pair, independent_arms = load_draw(destination / "independent-draw", root, mode, materialized)
    if worker is not None and worker["execution_identity"] != pair["execution_identity"]:
        raise ValueError("independent and worker execution identities differ")
    for role, data in worker_arms + independent_arms:
        join_outputs(data["rows"], base_rows if role == "base" else reviewed["rows"])
        # Warmup outputs are measured work too: retain and join their full text.
        join_outputs(data["warmup_rows"], base_rows if role == "base" else reviewed["rows"])
    ok = pair["gain_passed" if mode == "gain" else "calibration_passed" if mode == "calibrate" else "guardrails_passed"]
    result = {"schema": "enginetailor.text_agent_gate.v1", "source_commit": candidate,
        "mode": mode, "corrupt": False, "passed": ok, "quality": quality, "paired": pair,
        "quality_scope": {"round_case_ids": ids, "original_case_count": len(full_ids),
                          "phasefull212_status": "separate_report_not_certified_by_round_gate"},
        "semantic": review, "pins": pins, "oracle_review": oracle_review, "worker_draw": worker,
        "trusted_gate_sha256": sha256(Path(__file__)),
        "metric": {"name": METRIC, "direction": "lower", "base_ms": pair["primary_values_ms"]["base"],
            "candidate_ms": pair["primary_values_ms"]["candidate"], "candidate_base_ratio": pair["candidate_base_ratio"]}}
    runner.write_exclusive(destination / "result.json", result)
    print("MEASUREMENT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    print("GATE PASS" if ok else "GATE FAIL", flush=True)
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("gain", "calibrate", "qualify"))
    parser.add_argument("--runtime-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--measure-only", action="store_true", help="worker draw; never prints a gate verdict")
    parser.add_argument("--deadline-utc", help="bounded direct worker invocation; verifier inherits its stricter deadline")
    args = parser.parse_args(argv)
    try:
        if args.measure_only and args.negative_control:
            raise ValueError("worker measurement and negative control are distinct actions")
        snapshot = Path(os.environ["ENGINETAILOR_MODEL_DIR"]).resolve(strict=True)
        from enginetailor.models.mlx import agent_text_eval as runner
        with runner.deadline_guard(args.deadline_utc):
            return run(args.runtime_worktree, args.mode, snapshot, corrupt=args.negative_control, measure_only=args.measure_only)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"TEXT AGENT EVIDENCE REJECTED: {str(exc) or 'interrupted'}", file=sys.stderr)
        print("CONTROL FAIL" if args.negative_control else "GATE FAIL", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
