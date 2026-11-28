"""Exact-stage04 unchanged-seed reuse after a new archived final qualification."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from pathlib import Path

from orchestrate.target_agent_text_protocol import PAIRS, PERFORMANCE_IDS, PROTOCOL, canonical_hash, decide_pairs, numerical_decision, round_case_ids
from . import collect, continuation, lifecycle, promotion, verification_evidence
from .existing_source import ExistingSourceError, committed, digest, _exact_commit
from . import target_text_corpus as corpus
from .target_text_qualify import require_audit

CAMPAIGN = corpus.CAMPAIGN
SEED = corpus.SEED
SLUG = "text-agent-s04-final-source-qualification"
GATE = "enginetailor.models.mlx.gate_agent_text"
RUNTIME = [
    "enginetailor/__init__.py", "enginetailor/models/__init__.py",
    "enginetailor/models/mlx/__init__.py", "enginetailor/models/mlx/contracts.py",
    "enginetailor/models/mlx/snapshot.py", "enginetailor/models/mlx/m4/__init__.py",
    "enginetailor/models/mlx/m4/engine.py", "enginetailor/models/mlx/m4/runtime.py",
    "enginetailor/models/mlx/m4/kernels.py", "enginetailor/models/mlx/m4/prefill_schedule.py",
    "enginetailor/models/mlx/m4/support.py", "orchestrate/__init__.py", "orchestrate/lock_run.py",
]
OVERLAYS = ["environments/requirements-mac.lock", "LICENSE", "NOTICE"]
TOOLS = ["orchestrate/target_agent_text.py", "orchestrate/target_agent_text_consumer.py",
         "orchestrate/target_agent_text_protocol.py"]


def archived_tree(repo, directory):
    relative = directory.relative_to(repo).as_posix()
    tree = promotion._git(repo, "ls-tree", "-rz", "main", "--", relative, text=False)
    if tree.returncode:
        raise ExistingSourceError("cannot inspect the committed FINAL evidence tree")
    entries = {}
    for record in tree.stdout.split(b"\0"):
        if not record:
            continue
        metadata, name = record.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ExistingSourceError("FINAL archive contains nonregular evidence")
        entries[name.decode()] = blob
    actual = {p.relative_to(repo).as_posix() for p in directory.rglob("*") if p.is_file() or p.is_symlink()}
    if not entries or set(entries) != actual:
        raise ExistingSourceError("FINAL evidence is not completely archived on main")
    for name, expected in entries.items():
        path = repo / name
        if path.resolve(strict=True) != path:
            raise ExistingSourceError("FINAL evidence escaped its committed path")
        raw = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if blob != expected:
            raise ExistingSourceError("FINAL raw evidence changed after archive: " + name)


def owner_window(repo, st):
    expected = {"stage": "original", "start_utc": "2026-10-10T14:02:29Z",
        "source_search_cutoff_utc": "2026-10-11T00:02:29Z", "deadline_utc": "2026-10-11T02:02:29Z",
        "authorization_path": corpus.PREFIX + "/OBJECTIVE.md",
        "authorization_sha256": "a931cad018302ef103fb21a2c8cb3c7538a182eeb42cedb1cbff4744bd34c271",
        "spec_path": corpus.PREFIX + "/OWNER-WINDOW.json",
        "spec_sha256": "7c941ecc23807a2ee3ad44c9dbd1840c0cced493f010434193cf7248ebc987d7"}
    target = {"id": "qwen3-06b-m4-bf16-text-agent32-v1",
        "model": "Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca",
        "hardware": "Apple M4 GPU, 16 GiB unified memory, macOS 27.0.1 arm64",
        "workload": "text-agent-v1-b1-ctx32768-o1024; BF16; static-text; round32-phase212; perf8-four-lengths-zh-en; greedy-no-thinking; checkpointEOS; freshKV"}
    if (st.name != CAMPAIGN or st.created_utc != "2026-10-10T14:52:34Z"
            or st.target_identity != target or st.continuations
            or any(st.original_window.get(k) != v for k, v in expected.items())):
        raise ExistingSourceError("text delivery requires the exact original stage04 authority")
    continuation.verify_original_window(st, repo=repo)
    committed(repo, corpus.PREFIX + "/preparation/ROOT-TEXT-DELIVERY-REVIEW.json",
              "0039ad50acd61101ef801795605e7e067312b6ec171b3473df369f54310f207e")


def closure(repo, spec, reviewed):
    from .target_publish import _tree_blob
    if (spec.get("common_runtime_files") != RUNTIME or spec.get("overlay_files") != OVERLAYS
            or spec.get("generated_source_overrides") != [] or spec.get("delivery", {}).get("tools") != TOOLS
            or spec.get("reference_relocations") or "controller_overlay_files" in spec):
        raise ExistingSourceError("text seed reuse requires its exact closed reviewed inventory")
    runtime, tools = {}, {}
    for path in RUNTIME + OVERLAYS:
        blobs = [_tree_blob(repo, ref, path) for ref in (SEED, reviewed, "main")]
        if len(set(blobs)) != 1:
            raise ExistingSourceError("unchanged seed projection drifted: " + path)
        mode, blob = blobs[0]
        runtime[path] = {"origin": SEED, "mode": mode, "blob": blob}
    for path in [*TOOLS, "orchestrate/target_entry.py"]:
        mode, blob = _tree_blob(repo, reviewed, path)
        if _tree_blob(repo, "main", path) != (mode, blob):
            raise ExistingSourceError("reviewed delivery tool changed: " + path)
        tools[path] = {"origin": reviewed, "mode": mode, "blob": blob}
    return runtime, tools


def final_archive(repo, st, slug):
    if slug != SLUG:
        raise ExistingSourceError("text reuse requires its separately identified FINAL task")
    task = promotion._qualification_task(st, slug, SEED)
    if task.get("source_change_paths") != []:
        raise ExistingSourceError("final text qualification cannot authorize source edits")
    archive = repo / "runs" / slug
    material = task["task_material"]
    for name, pin, snapshot in (("TASK.md", "task_sha256", "task_snapshot"),
                               (".task-contract.json", "contract_sha256", "contract_snapshot")):
        committed(repo, (archive / name).relative_to(repo).as_posix(), material[pin])
        expected = repo / corpus.PREFIX / "dispatch-snapshots" / (
            slug + "-" + material["task_sha256"][:12] + "-" + material["contract_sha256"][:12])
        expected /= "TASK.md" if name == "TASK.md" else "task-contract.json"
        if Path(material[snapshot]) != expected:
            raise ExistingSourceError("FINAL dispatch snapshot path changed")
        committed(repo, expected.relative_to(repo).as_posix(), material[pin])
    contract = json.loads((archive / ".task-contract.json").read_text())
    front = collect.parse_front_matter((archive / "TASK.md").read_text())
    acceptance, policy = contract["acceptance"], contract["policy"]
    expected_pins = {**corpus.PINS, "protocol_sha256": canonical_hash(PROTOCOL),
        "round_case_ids": round_case_ids([r["id"] for r in json.loads(
            (repo / corpus.PINS["manifest"]["path"]).read_text())["rows"]])}
    if (front.get("qualification_purpose") != "final_own_corpus_source"
            or contract.get("source_sha256") != material["task_sha256"]
            or policy.get("change_class") != "measurement" or policy.get("integration_policy") != "archive_only"
            or policy.get("source_change_paths") != []
            or acceptance.get("gate_module") != GATE
            or acceptance.get("argv") != ["python", "-m", GATE, "--mode=qualify"]
            or acceptance.get("precision") != "bf16" or acceptance.get("environment") != {}
            or acceptance.get("text_agent") != expected_pins):
        raise ExistingSourceError("calibration or other work cannot replace fresh FINAL mode=qualify")
    committed(repo, (archive / "RESULT.md").relative_to(repo).as_posix())
    report = collect.collect(archive / "RESULT.md")
    front = report["front_matter"]
    if (collect._to_bool(front.get("successful_source_qualification", "")) is not True
            or front.get("slug") != slug or front.get("candidate_commit") != SEED
            or task["result"].get("candidate_commit") != SEED or report["gate"] != "PASS"
            or report["verdict"] != "STOP" or report["default_on"] is not False
            or task["result"].get("verdict") != "STOP" or report["task_done_slug"] != slug):
        raise ExistingSourceError("FINAL report lacks successful exact-tip source qualification")
    meta = committed(repo, (archive / "META.md").relative_to(repo).as_posix()).decode()
    if (f"- base:        {SEED}" not in meta or f"- head:        {SEED}" not in meta
            or committed(repo, (archive / "diff.patch").relative_to(repo).as_posix()).strip()
            or committed(repo, (archive / ".task-base").relative_to(repo).as_posix()).decode().strip() != SEED):
        raise ExistingSourceError("FINAL archive source is not the exact unchanged seed")
    archived_tree(repo, archive / "evidence")
    return task, contract, archive


def independent(repo, st, task, contract, archive, native):
    from enginetailor.models.mlx import agent_text_eval as runner, gate_agent_text as gate, gate_semantic_agent_text as semantic
    record = task["verify"]["evidence"]
    prefix = corpus.PREFIX + "/independent-verification/" + SLUG + "/"
    if not record.get("path", "").startswith(prefix) or Path(record["path"]).name != "receipt.json":
        raise ExistingSourceError("FINAL independent receipt path differs")
    verification_evidence.validate_record(repo, record, {**task, "worktree": st.integration_worktree}, SEED)
    receipt = json.loads(committed(repo, record["path"], record["sha256"]))
    if (receipt.get("returncode") != 0 or receipt.get("selected_gate") != GATE
            or receipt.get("slug") != SLUG or receipt.get("effective_verify_env") != task.get("verify_env")
            or receipt.get("argv") != ["bash", str(repo / "orchestrate/verify.sh"), SLUG]
            or Path(receipt.get("accelerator_lock", "")).expanduser().resolve()
                != Path("~/.cache/enginetailor/metal-measure.lock").expanduser().resolve()):
        raise ExistingSourceError("FINAL independent verifier or lock binding differs")
    _exact_commit(repo, receipt["controller_commit"])
    start, end = st.wall_window()
    times = [dt.datetime.fromisoformat(v.replace("Z", "+00:00")) for v in (
        task["dispatched_utc"], receipt["started_utc"], receipt["ended_utc"])]
    if not start <= times[0] <= times[1] <= times[2] <= end:
        raise ExistingSourceError("FINAL independent verification exceeded its original window")
    expected_tools = {p.relative_to(repo).as_posix() for pattern in ("*.py", "*.sh")
                      for p in (repo / "orchestrate").rglob(pattern)}
    expected_tools |= {p.relative_to(repo).as_posix() for p in (repo / "enginetailor/models/mlx").glob("*.py")}
    expected_tools.add("targets/text-agent-eval-v1/suite.py")
    expected_inputs = {str(p.relative_to(Path("/"))) for p in
        verification_evidence.text_agent_inputs(repo, contract)}
    expected_inputs |= {str(p.relative_to(Path("/"))) for p in (repo / "targets/text-agent-eval-v1").glob("*.json")}
    expected_sources = {p for p in promotion._git(repo, "ls-tree", "-r", "--name-only", SEED, "--",
        "enginetailor/models/mlx").stdout.splitlines() if p.endswith(".py") and p.count("/") == 3}
    for key, paths in (("tools_after", expected_tools), ("inputs_after", expected_inputs), ("source_after", expected_sources)):
        if {b["path"] for b in receipt[key]} != paths:
            raise ExistingSourceError("FINAL receipt omits complete " + key + " binding")
    for binding in receipt["tools_after"]:
        committed(repo, binding["path"], binding["sha256"])
    folder = Path(record["path"]).parent
    for binding in receipt["raw_output"]:
        committed(repo, (folder / binding["path"]).as_posix(), binding["sha256"])
    stdout = (repo / folder / "stdout.log").read_text()
    records = [json.loads(line.removeprefix("MEASUREMENT_JSON ")) for line in stdout.splitlines()
               if line.startswith("MEASUREMENT_JSON ")]
    controls = [json.loads(line.removeprefix("TEXT_AGENT_CONTROL_JSON ")) for line in stdout.splitlines()
                if line.startswith("TEXT_AGENT_CONTROL_JSON ")]
    confirms = sorted((archive / "evidence/text-agent" / SEED).glob("confirm-*"))
    if len(records) != 1 or len(controls) != 1 or len(confirms) != 2:
        raise ExistingSourceError("FINAL needs one worker and one independent confirmation plus the captured corrupt control")
    semantic_path = archive / "evidence/semantic"
    semantic_proof = semantic.check_review(archive, semantic_path, expected_commit=SEED)
    reviewed = runner.load_collection(semantic_path / "candidate")
    for index, confirmation in enumerate(confirms):
        _confirmation(repo, confirmation, native, reviewed, semantic_proof,
                      contract["acceptance"]["text_agent"],
                      expected_result=records[0] if index == 1 else None,
                      expected_control=controls[0] if index == 1 else None)
    # final_archive already checked every raw file against its main Git blob.
    for path in (semantic_path / "pairs.json", semantic_path / "review.json"):
        committed(repo, path.relative_to(repo).as_posix())
    return dict(record), semantic_proof


def _confirmation(repo, confirmation, native, reviewed, semantic_proof, pins,
                  *, expected_result=None, expected_control=None):
    from enginetailor.models.mlx import agent_text_eval as runner, gate_agent_text as gate
    result = json.loads(committed(repo, (confirmation / "result.json").relative_to(repo).as_posix()))
    if ((expected_result is not None and result != expected_result)
            or result.get("schema") != "enginetailor.text_agent_gate.v1"
            or result.get("mode") != "qualify" or result.get("passed") is not True
            or result.get("corrupt") is not False or result.get("source_commit") != SEED
            or result.get("worker_draw") is not None or result.get("pins") != pins
            or result.get("trusted_gate_sha256") != digest(Path(gate.__file__).read_bytes())):
        raise ExistingSourceError("FINAL raw gate is not the faithful qualify decision for this source")
    if result["semantic"] != semantic_proof:
        raise ExistingSourceError("FINAL raw gate differs from the archived full-answer review")
    cohort = round_case_ids([r["id"] for r in native["original"]["rows"]])
    if (result.get("oracle_review") != native["oracle_review"]
            or result.get("quality_scope") != {"round_case_ids": cohort, "original_case_count": 212,
                "phasefull212_status": "separate_report_not_certified_by_round_gate"}):
        raise ExistingSourceError("FINAL oracle authority or quality denominator differs")
    for directory, role in (("independent-answers", "candidate"), ("independent-numerical", "teacher_forced")):
        data = runner.load_collection(confirmation / directory)
        gate.validate_collection(data, source=SEED, role=role, materialized=native["materialized"],
            ids=cohort, reference_receipt=corpus.PINS["numerical"]["sha256"] if role == "teacher_forced" else None)
        if role == "candidate":
            gate.join_outputs(data["rows"], reviewed["rows"])
            binding = data["manifest"]["binding"]
            if (binding["snapshot"] != native["original"]["manifest"]["binding"]["snapshot"]
                    or binding["source"] != reviewed["manifest"]["binding"]["source"]):
                raise ExistingSourceError("FINAL independent answers changed checkpoint or runtime binding")
        else:
            for row in data["rows"]:
                if (row["reference_token_ids"] != native["bundle"]["numerical"][row["id"]]
                        or row["prompt_ids"] != native["bundle"]["prepared"][row["id"]]["prompt_ids"]):
                    raise ExistingSourceError("FINAL numerical trajectory changed")
            control = numerical_decision(data["rows"], cohort, corrupt=True)
            if (result["quality"] != numerical_decision(data["rows"], cohort)
                    or (expected_control is not None and expected_control != control)):
                raise ExistingSourceError("FINAL numerical/control cannot be reproduced")
            if not result["quality"]["passed"] or not control["control_passed"]:
                raise ExistingSourceError("FINAL numerical/control is red")
    draw = confirmation / "independent-draw"
    draw_receipt = json.loads((draw / "receipt.json").read_text())
    request = json.loads((draw / "request.json").read_text())
    summary = json.loads((draw / "summary.json").read_text())
    if (draw_receipt.get("status") != "completed"
            or draw_receipt.get("request_sha256") != digest((draw / "request.json").read_bytes())
            or draw_receipt.get("summary_sha256") != digest((draw / "summary.json").read_bytes())
            or set(draw_receipt.get("arm_receipts", {})) != {f"arm{i:02d}" for i in range(12)}):
        raise ExistingSourceError("FINAL draw receipt is incomplete")
    if ({k: v for k, v in request.items() if k != "started_at_ns"} != {
            "schema": "enginetailor.text_agent_draw.v1", "base_commit": SEED,
            "candidate_commit": SEED, "protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
            "manifest_sha256": corpus.PINS["manifest"]["sha256"]}
            or type(request.get("started_at_ns")) is not int or request["started_at_ns"] <= 0):
        raise ExistingSourceError("FINAL draw request differs from its immutable qualification protocol")
    arms = []
    for pair, order in enumerate(PAIRS):
        for position, letter in enumerate(order):
            arm = draw / f"arm{len(arms):02d}"
            if draw_receipt["arm_receipts"][arm.name] != digest((arm / "receipt.json").read_bytes()):
                raise ExistingSourceError("FINAL arm receipt changed")
            data = runner.load_collection(arm)
            binding = gate.validate_collection(data, source=SEED, role="candidate", materialized=native["materialized"],
                                               ids=PERFORMANCE_IDS, warmup=True)
            role = "base" if letter == "A" else "candidate"
            identity = {key: binding[key] for key in ("source", "snapshot", "selection", "versions", "environment")}
            if (summary["execution_identity"][role] != identity
                    or binding["snapshot"] != native["original"]["manifest"]["binding"]["snapshot"]
                    or binding["source"] != reviewed["manifest"]["binding"]["source"]):
                raise ExistingSourceError("FINAL arm execution identity differs from its source, originals or summary")
            warmup = [json.loads((arm / runner._case_filename(case, "warmup")).read_text())["row"] for case in PERFORMANCE_IDS]
            gate.validate_collection({**data, "rows": warmup}, source=SEED, role="candidate",
                                     materialized=native["materialized"], ids=PERFORMANCE_IDS, warmup=True)
            gate.join_outputs(data["rows"], reviewed["rows"])
            gate.join_outputs(warmup, reviewed["rows"])
            arms.append({"pair": pair, "position": position, "role": role,
                         "rows": gate.normalized_rows(data)})
    calculated = decide_pairs(arms)
    if (any(summary.get(k) != v for k, v in calculated.items()) or result["paired"] != summary
            or summary.get("base_commit") != SEED or summary.get("candidate_commit") != SEED
            or not calculated["guardrails_passed"]):
        raise ExistingSourceError("FINAL qualification draw cannot be reproduced")
    from orchestrate.target_agent_text_protocol import METRIC
    if result.get("metric") != {"name": METRIC, "direction": "lower",
            "base_ms": calculated["primary_values_ms"]["base"],
            "candidate_ms": calculated["primary_values_ms"]["candidate"],
            "candidate_base_ratio": calculated["candidate_base_ratio"]}:
        raise ExistingSourceError("FINAL reported metric differs from the complete recorded draw")


def validate(st, slug, *, repo, spec_path, reviewed_main_commit, evidence_path):
    from .target_publish import _validate_delivery
    from orchestrate.target_agent_text import validate_spec
    repo = repo.resolve(strict=True)
    owner_window(repo, st)
    if (st.substrate_kind != "existing_target" or st.substrate_commit != SEED
            or st.status not in promotion._PROMOTABLE_CAMPAIGN_STATES or st.running_tasks()
            or any(t.get("merge", {}).get("archived") is not True for t in st.tasks.values())
            or st.target_branch != "target/qwen3-06b-m4-bf16-text-agent32-v1"
            or promotion._integration_head(st, repo) != SEED
            or promotion._git(repo, "diff", "--name-only", st.substrate_commit, SEED).stdout):
        raise ExistingSourceError("text reuse requires terminal fully archived unchanged-seed campaign")
    reviewed = _exact_commit(repo, reviewed_main_commit)
    for path in (spec_path, evidence_path):
        if not isinstance(path, str) or not path.startswith(corpus.PREFIX + "/delivery-review/"):
            raise ExistingSourceError("text reuse spec/review must stay in this campaign delivery-review")
    raw_spec = committed(repo, spec_path, ref=reviewed)
    committed(repo, spec_path, digest(raw_spec))
    spec = json.loads(raw_spec)
    validate_spec(spec)
    _validate_delivery(spec)
    require_audit(repo, spec)
    if spec.get("source_commit") != SEED:
        raise ExistingSourceError("text reuse cannot admit a changed source")
    runtime, tools = closure(repo, spec, reviewed)
    native = corpus.native_corpus(repo, spec)
    task, contract, archive = final_archive(repo, st, slug)
    receipt, answers = independent(repo, st, task, contract, archive, native)
    raw_review = committed(repo, evidence_path, ref=reviewed)
    committed(repo, evidence_path, digest(raw_review))
    review = json.loads(raw_review)
    expected = {"schema": "enginetailor.text_existing_source_review.v1", "campaign": st.name,
        "source_commit": SEED, "qualification_task": slug, "spec_sha256": digest(raw_spec),
        "independent_verification": receipt, "full_answer_proof": answers,
        "seed_closure": {p: {k: v for k, v in b.items() if k != "origin"} for p, b in runtime.items()},
        "delivery_tools": {p: {k: v for k, v in b.items() if k != "origin"} for p, b in tools.items()}}
    if (set(review) != set(expected) | {"reviewer", "reason", "verdict"}
            or any(review.get(k) != v for k, v in expected.items()) or review.get("verdict") != "PASS"
            or any(not isinstance(review.get(k), str) or not review[k].strip() for k in ("reviewer", "reason"))):
        raise ExistingSourceError("text seed reuse needs the exact independent final/source/tool review")
    return {"schema_version": 1, "kind": "reused_text_agent_source", "campaign": st.name,
        "source_commit": SEED, "source_applied": False, "changed_paths": [], "qualification_task": slug,
        "reviewed_main_commit": reviewed, "spec_path": spec_path, "spec_sha256": digest(raw_spec),
        "evidence_path": evidence_path, "evidence_sha256": digest(raw_review), "search_outcome": st.status,
        "independent_verification": receipt, "full_answer_proof": answers, "seed_closure": runtime,
        "delivery_tools": tools, "task_material": copy.deepcopy(task["task_material"]),
        "target_identity": copy.deepcopy(st.target_identity), "owner_window": copy.deepcopy(st.original_window)}


def validate_public_spec(repo, spec, proof):
    original = json.loads(committed(repo, proof["spec_path"], proof["spec_sha256"]))
    generated = {"branch", "family", "model", "hardware", "workload", "history_mode", "source_repository",
                 "base_commit", "previous_projection_commit", "qualification", "delivery_source_commit"}
    if ({k: v for k, v in spec.items() if k not in generated}
            != {k: v for k, v in original.items() if k not in generated}
            or spec.get("source_commit") != SEED or spec.get("delivery_source_commit") != proof["reviewed_main_commit"]
            or any(spec.get(k) != proof["target_identity"][k] for k in ("model", "hardware", "workload"))
            or spec.get("branch") != "target/qwen3-06b-m4-bf16-text-agent32-v1"
            or spec.get("family") != (original.get("family") or proof["target_identity"]["id"])
            or spec.get("history_mode") != "orphan_root" or spec.get("base_commit") != ""):
        raise ExistingSourceError("public text spec differs from the reviewed unchanged-seed proof")
