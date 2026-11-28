"""Fail-closed public evidence joins, full212 reviews and immutable attempt seals."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrate import target_agent_text as adapter
from orchestrate.target_agent_text_consumer import _case_filename, file_digest, numerical_agreement
from orchestrate.target_agent_text_protocol import (
    COHORT32, PAIRS, PERFORMANCE_IDS, PROTOCOL, canonical_hash, decide_pairs, numerical_decision,
)
from orchestrate.campaign import target_text_corpus as corpus, target_text_qualify as qualifier
from orchestrate.campaign.target_publish import PublishError


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    return file_digest(path)


@pytest.fixture
def public_case(tmp_path, monkeypatch):
    tmp_path = tmp_path / "delivery-qualification" / "sealed"
    tmp_path.mkdir(parents=True)
    ids = sorted(COHORT32) + ["other-" + str(i) for i in range(180)]
    requests, metadata, prepared = [], [], {}
    for case_id in ids:
        request = {"id": case_id, "messages": [{"role": "user", "content": "A real fixture question"}],
            "generation": {"do_sample": False, "enable_thinking": False,
                           "add_generation_prompt": True, "max_new_tokens": 256}}
        requests.append(request)
        metadata.append({"id": case_id, "max_new_tokens": 256, "input_tokens": 2,
                         "required_context_tokens": 258, "request_sha256": canonical_hash(request)})
        prepared[case_id] = {"prompt_ids": [1, 2], "rendered_prompt": "A real fixture question"}
    data = {"manifest": {"instance_count": 212, "rows": metadata},
            "requests": requests, "binding": {"manifest.json": "a" * 64}}
    bundle = {"schema": adapter.BUNDLE_SCHEMA, "materialized": data, "prepared": prepared,
              "numerical": {i: [10, 11, 151645] for i in sorted(COHORT32)}, "eos_token_ids": [151643, 151645]}
    review = {"schema": adapter.REVIEW_SCHEMA, "selected_api": "Session.prefill_top1/decode_top1",
              "suite_sha256": "a" * 64, "inputs_sha256": canonical_hash(bundle),
              "protocol_sha256": canonical_hash(PROTOCOL)}
    spec = {"schema_version": 3, "model_revision": adapter.MODEL_REVISION, "source_commit": corpus.SEED, "delivery_source_commit": "d" * 40,
        "branch": "target/qwen3-06b-m4-bf16-text-agent32-v1", "precision": "bf16",
        "selected_variant": "fusion", "scope": {"max_context": 32768},
        "text_agent_inputs": bundle, "delivery": {"schema_version": 1, "python": "3.14",
            "requirements": "environments/requirements-mac.lock", "qualification_review": review,
            "generation": {"max_new_tokens": 1024, "max_context": 32768, "sampling": "greedy",
                           "thinking": False, "stop": "checkpoint EOS or token budget"},
            "checkpoint": {"repo_id": "Qwen/Qwen3-0.6B", "manifest_sha256": adapter.SNAPSHOT_SHA256},
            "hardware": {"device_name": "Apple M4", "memory_bytes": 17179869184}}}
    environment = {"status": "PASS", "hardware": spec["delivery"]["hardware"], "versions": {"mlx": "0.31.2"},
        "python": "3.14.3", "snapshot_sha256": adapter.SNAPSHOT_SHA256,
        "environment": {"platform": "fixture-platform", "python": "3.14.3", "mlx_variant": "fusion",
                        "packages": {"mlx": "0.31.2"},
                        "mlx_device": {"device_name": "Apple M4", "memory_size": 17179869184}}}
    binding = {**corpus.expected_identity(spec, "c" * 64), "environment": environment,
               "environment_sha256": canonical_hash(environment)}
    memory = {"active_bytes": 100, "cache_bytes": 200, "peak_bytes": 300}
    def row(case_id, phase="cases", teacher=False):
        i = ids.index(case_id)
        value = {"id": case_id, "phase": phase, "request": requests[i], "messages": requests[i]["messages"],
            **prepared[case_id], "metadata": metadata[i], "token_ids": [10, 11, 151645],
            "text": "Complete answer.", "raw_text": "Complete answer.<eos>", "input_tokens": 2,
            "output_tokens": 3, "error": None, "finish_reason": "teacher_forced" if teacher else "stop",
            "runtime_preparation_memory": memory, "memory": {"before": memory, "after": memory},
            "selected_api": review["selected_api"], "runtime_weight_dtypes": {"bfloat16": 20},
            "scoring": {"status": "deferred", "authority": "native suite controller after collection"},
            "timing": {"token_arrivals_ms": [1, 2, 3], "e2e_ms": 4, "ttft_ms": 1, "tpot_ms": 1,
                       "non_eos_output_tokens": 2,
                       "boundary": "native request start through selected-stream drain, synchronization and full text decoding"}}
        if teacher:
            value["reference_token_ids"] = [10, 11, 151645]
            value["agreement"] = numerical_agreement(value["token_ids"], value["reference_token_ids"], vocab_size=151936)
            value["negative_control"] = numerical_agreement(value["token_ids"], value["reference_token_ids"], corrupt=True, vocab_size=151936)
        return value
    def collection(path, selected, teacher=False, warmup=False):
        write(path / "request.json", {"schema": adapter.COLLECTION_SCHEMA, "binding": binding,
            "case_ids": list(selected), "teacher": teacher, "warmup": warmup})
        rows, warmups = [], []
        for phase in (["warmup", "cases"] if warmup else ["cases"]):
            for case_id in selected:
                value = row(case_id, phase, teacher)
                write(path / _case_filename(case_id, phase), value)
                (rows if phase == "cases" else warmups).append(value)
        write(path / "receipt.json", {"schema": adapter.COLLECTION_SCHEMA, "status": "completed",
            "binding": binding, "artifacts": {p.relative_to(path).as_posix(): file_digest(p)
                                            for p in path.rglob("*") if p.is_file()}})
        return {"rows": rows, "warmup_rows": warmups, "binding": binding}
    infer = collection(tmp_path / "answers.collection", ids)
    write(tmp_path / "answers.json", {"binding": binding, "answers": infer["rows"]})
    originals = copy.deepcopy(infer["rows"])
    for index, original in enumerate(originals):
        original["scoring"] = {"status": "pass" if index < 15 else "fail" if index < 211 else "needs_review"}
        if index == 211:
            original["scoring"].update(criteria=["Preserves the full claim"], critical_failures=["Contradicts the supplied fact"])
    native = {"bundle": bundle, "materialized": {**data, "keys": {r["id"]: {"scoring": r["scoring"]} for r in originals}},
              "original_absolute_cases": {r["id"]: {"pass": "passed", "fail": "failed", "needs_review": "uncertain"}[r["scoring"]["status"]] for r in originals},
              "original": {"rows": originals, "manifest": {"binding": {
                  "versions": environment["versions"], "environment": environment["environment"]}}}}
    cohort = sorted(COHORT32)
    numerical = collection(tmp_path / "benchmark/numerical", cohort, teacher=True)
    write(tmp_path / "benchmark/gate.json", numerical_decision(numerical["rows"], cohort))
    write(tmp_path / "benchmark/control.json", numerical_decision(numerical["rows"], cohort, corrupt=True))
    draw = tmp_path / "benchmark/draw"
    arms = []
    for pair, order in enumerate(PAIRS):
        for position, letter in enumerate(order):
            current = collection(draw / f"arm{len(arms):02d}", PERFORMANCE_IDS, warmup=True)
            arms.append({"pair": pair, "position": position, "role": "base" if letter == "A" else "candidate",
                         "rows": adapter.normalized_rows(current)})
    write(draw / "request.json", {"protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
                                  "mode": "qualify", "same_source": True})
    write(draw / "summary.json", decide_pairs(arms))
    write(draw / "receipt.json", {"status": "completed", "binding": binding,
        "artifacts": {n: file_digest(draw / n) for n in ("request.json", "summary.json")},
        "arm_receipts": {f"arm{i:02d}": file_digest(draw / f"arm{i:02d}/receipt.json") for i in range(12)}})
    from enginetailor.models.mlx import agent_text_eval
    monkeypatch.setattr(agent_text_eval, "_suite", lambda: SimpleNamespace(grade=lambda scoring, _: scoring))
    return SimpleNamespace(folder=tmp_path, spec=spec, native=native, ids=ids, binding=binding,
                           commit="e" * 40, manifest="c" * 64, collection=collection)


def evidence(case):
    return corpus.validate_evidence(case.folder, case.spec, case.commit, case.manifest, case.native)


def accepted_review(value):
    keys = ("target_commit", "manifest_sha256", "source_commit", "delivery_source_commit",
            "reference_receipt_sha256", "numerical_receipt_sha256", "answers_sha256",
            "pairs_sha256", "occurrences_sha256", "original_absolute_quality")
    return {"schema": adapter.REVIEW_SCHEMA, **{k: value[k] for k in keys},
        "reviewer": {"kind": "agent", "name": "CPU fixture", "method": "Reads all complete fixture pairs."},
        "cases": [{"id": p["id"], "status": "identical", "complete_answers_read": True,
                   "reason": "The complete fixture answer is unchanged in every recorded field.",
                   "original_task_status": p["original_task_status"], "candidate_task_status": p["original_task_status"],
                   "original_task_reason": "The frozen original assessment remains explicit and unchanged.",
                   "candidate_task_reason": "The identical output retains the frozen assessment and uncertainty.",
                   **{role + "_rubric": [{"criterion": criterion, "status": "uncertain",
                        "reason": "The fixture leaves this absolute criterion unresolved."}
                        for criterion in p[role]["scoring"].get("criteria", [])] for role in ("original", "candidate")},
                   **{role + "_critical_failures": [{"criterion": criterion, "present": None,
                        "reason": "The fixture preserves the original unresolved assessment."}
                        for criterion in p[role]["scoring"].get("critical_failures", [])] for role in ("original", "candidate")}}
                  for p in value["pairs"]]}


def test_complete_public_work_reproduces_but_is_unqualified_without_full_review(public_case):
    case = public_case
    assert adapter.validate_spec(case.spec) == case.native["bundle"]
    value = evidence(case)
    assert value["status"] == "review_required"
    assert len(value["pairs"]) == 212
    assert len(value["occurrences"]) == 192
    assert value["numerical"]["passed"] and value["control"]["control_passed"]
    assert value["paired"]["guardrails_passed"]
    assert value["full_lifetime_reserved_peak_bytes"] is None
    assert value["original_absolute_quality"] == corpus.ORIGINAL_QUALITY
    assert corpus.review_answers(value, accepted_review(value))["status"] == "PASS"


@pytest.mark.parametrize("change", ["missing-rubric", "missing-critical", "unsupported-pass", "unexplained"])
def test_full_review_preserves_itemized_rubric_and_absolute_uncertainty(public_case, change):
    value = evidence(public_case)
    review = accepted_review(value)
    case = review["cases"][-1]
    if change == "missing-rubric":
        case["candidate_rubric"] = []
    elif change == "missing-critical":
        case["candidate_critical_failures"] = []
    elif change == "unsupported-pass":
        case["candidate_task_status"] = "passed"
    else:
        case["candidate_rubric"][0]["reason"] = ""
    with pytest.raises(PublishError):
        corpus.review_answers(value, review)


@pytest.mark.parametrize("change", ["case-order", "missing-case", "numerical-case", "cap", "precision", "protocol", "eos",
                                   "schema", "revision", "checkpoint", "hardware", "requirements", "python"])
def test_public_spec_rejects_workload_changes_even_when_input_hash_is_rebound(public_case, change):
    spec = copy.deepcopy(public_case.spec)
    bundle = spec["text_agent_inputs"]
    if change == "case-order":
        bundle["materialized"]["requests"].reverse()
    elif change == "missing-case":
        bundle["materialized"]["requests"].pop()
    elif change == "numerical-case":
        bundle["numerical"].pop(next(iter(bundle["numerical"])))
    elif change == "cap":
        bundle["materialized"]["requests"][0]["generation"]["max_new_tokens"] = 16
    elif change == "precision":
        spec["precision"] = "fp16"
    elif change == "protocol":
        spec["delivery"]["qualification_review"]["protocol_sha256"] = "0" * 64
    elif change == "eos":
        bundle["eos_token_ids"] = [10]
    elif change == "schema":
        spec["schema_version"] = 2
    elif change == "revision":
        spec["model_revision"] = "f" * 40
    elif change == "checkpoint":
        spec["delivery"]["checkpoint"]["repo_id"] = "another/model"
    elif change == "hardware":
        spec["delivery"]["hardware"]["device_name"] = "Different device"
    elif change == "requirements":
        spec["delivery"]["requirements"] = "unreviewed.lock"
    else:
        spec["delivery"]["python"] = "3.0"
    spec["delivery"]["qualification_review"]["inputs_sha256"] = canonical_hash(bundle)
    with pytest.raises(ValueError):
        adapter.validate_spec(spec)


@pytest.mark.parametrize("change", ["row-hash", "receipt-role", "extra-row", "symlink", "summary",
                                   "omitted-arm", "wrong-control", "wrong-answers"])
def test_public_raw_tampering_is_rejected(public_case, change):
    case = public_case
    draw = case.folder / "benchmark/draw"
    if change == "row-hash":
        path = draw / "arm00" / _case_filename(PERFORMANCE_IDS[0])
        path.write_text(path.read_text() + " ")
    elif change == "receipt-role":
        path = draw / "arm00/request.json"
        data = json.loads(path.read_text())
        data["warmup"] = False
        write(path, data)
    elif change == "extra-row":
        write(draw / "arm00/extra.json", {})
    elif change == "symlink":
        path = draw / "arm00" / _case_filename(PERFORMANCE_IDS[0])
        real = path.with_suffix(".saved")
        path.rename(real)
        path.symlink_to(real)
    elif change == "summary":
        write(draw / "summary.json", {"guardrails_passed": True})
    elif change == "omitted-arm":
        (draw / "arm11/receipt.json").unlink()
    elif change == "wrong-control":
        write(case.folder / "benchmark/control.json", {"control_passed": True})
    else:
        write(case.folder / "answers.json", {"answers": []})
    with pytest.raises((ValueError, OSError, PublishError)):
        evidence(case)


@pytest.mark.parametrize("change", ["source", "api", "environment", "prompt", "trajectory", "memory", "warmup-output"])
def test_resealed_invalid_public_evidence_is_rejected(public_case, change):
    case = public_case
    numerical = change == "trajectory"
    directory = case.folder / ("benchmark/numerical" if numerical else "benchmark/draw/arm00")
    receipt = json.loads((directory / "receipt.json").read_text())
    if change in {"source", "api", "environment"}:
        request = json.loads((directory / "request.json").read_text())
        binding = request["binding"]
        if change == "source":
            binding["source_commit"] = "f" * 40
        elif change == "api":
            binding["selected_api"] = "different"
        else:
            binding["environment"]["versions"]["mlx"] = "different"
            binding["environment_sha256"] = canonical_hash(binding["environment"])
        receipt["binding"] = binding
        write(directory / "request.json", request)
    else:
        case_id = sorted(COHORT32)[0] if numerical else PERFORMANCE_IDS[0]
        path = directory / _case_filename(case_id, "warmup" if change == "warmup-output" else "cases")
        row = json.loads(path.read_text())
        if change == "prompt":
            row["prompt_ids"][0] = 99
        elif change == "trajectory":
            row["reference_token_ids"][0] += 1
            row["agreement"] = numerical_agreement(row["token_ids"], row["reference_token_ids"], vocab_size=151936)
            row["negative_control"] = numerical_agreement(row["token_ids"], row["reference_token_ids"], corrupt=True, vocab_size=151936)
        elif change == "memory":
            row["memory"]["after"]["cache_bytes"] = 17179869185
        else:
            row["text"] = "Changed full answer."
        write(path, row)
    receipt["artifacts"] = {name: file_digest(directory / name) for name in receipt["artifacts"]}
    write(directory / "receipt.json", receipt)
    if not numerical:
        draw = case.folder / "benchmark/draw"
        draw_receipt = json.loads((draw / "receipt.json").read_text())
        draw_receipt["arm_receipts"]["arm00"] = file_digest(directory / "receipt.json")
        write(draw / "receipt.json", draw_receipt)
    with pytest.raises((ValueError, PublishError)):
        evidence(case)


@pytest.mark.parametrize("change", ["stale", "missing", "uncertain", "regressed", "unread", "empty-reason", "baseline-count", "task-score"])
def test_unreviewed_or_changed_semantic_review_blocks_qualification(public_case, change):
    value = evidence(public_case)
    review = accepted_review(value)
    if change == "stale":
        review["target_commit"] = "f" * 40
    elif change == "missing":
        review["cases"].pop()
    elif change in {"uncertain", "regressed"}:
        review["cases"][0]["status"] = change
    elif change == "unread":
        review["cases"][0]["complete_answers_read"] = False
    elif change == "empty-reason":
        review["cases"][0]["reason"] = ""
    elif change == "baseline-count":
        review["original_absolute_quality"] = {"passed": 212}
    else:
        review["cases"][0]["candidate_task_status"] = "failed"
    with pytest.raises(PublishError):
        corpus.review_answers(value, review)


def test_artifact_seal_includes_nested_receipts_and_detects_added_files(tmp_path):
    write(tmp_path / "receipt.json", {})
    write(tmp_path / "nested/receipt.json", {})
    write(tmp_path / "evidence.json", {})
    first = qualifier.sealed_artifacts(tmp_path)
    assert set(first) == {"nested/receipt.json", "evidence.json"}
    write(tmp_path / "extra.json", {})
    assert qualifier.sealed_artifacts(tmp_path) != first

def test_public_runtime_imports_must_come_from_the_projected_checkout(tmp_path, monkeypatch):
    modules = {}
    for name in adapter.SELECTED_MODULES:
        path = tmp_path.joinpath(*name.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# CPU fixture")
        modules[name] = SimpleNamespace(__file__=str(path))
    monkeypatch.setattr(adapter.importlib, "import_module", lambda name: modules[name])
    adapter.require_projected_imports(tmp_path)
    modules["enginetailor.models.mlx.m4.engine"].__file__ = __file__
    with pytest.raises(ValueError, match="immutable public target"):
        adapter.require_projected_imports(tmp_path)


def controller(case, monkeypatch):
    from datetime import datetime, timezone, timedelta
    from orchestrate.campaign import text_existing_source
    root = case.folder.parents[1]
    now = datetime.now(timezone.utc)
    campaign = SimpleNamespace(name=corpus.CAMPAIGN, target_branch=case.spec["branch"], promotion={},
        wall_window=lambda: (now - timedelta(hours=1), now + timedelta(hours=2)))
    monkeypatch.setattr(qualifier.state, "campaign_dir", lambda _: root)
    monkeypatch.setattr(qualifier.state, "save", lambda _: None)
    monkeypatch.setattr(text_existing_source, "owner_window", lambda *_: None)
    monkeypatch.setattr(qualifier, "require_audit", lambda *_: None)
    monkeypatch.setattr(corpus, "native_corpus", lambda *_: case.native)
    monkeypatch.setattr(qualifier, "_target_manifest_sha256", lambda *_: case.manifest)
    monkeypatch.setattr(qualifier, "_git", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=case.commit))
    def no_model(*a, **kw):
        pytest.fail("review-only or already attempted qualification must not execute a model")
    monkeypatch.setattr(qualifier, "_run_captured", no_model)
    monkeypatch.setattr(qualifier, "_register_receipt", lambda *args: args[-1])
    return root, campaign, now


def seal(case, campaign, root, now):
    from datetime import timedelta
    receipt = {"schema": qualifier.SCHEMA, "status": "review_required", "target_commit": case.commit,
        "source_commit": case.spec["source_commit"], "delivery_source_commit": case.spec["delivery_source_commit"],
        "deadline_utc": (now + timedelta(hours=1)).isoformat(),
        "qualifier_sha256": file_digest(Path(qualifier.__file__)),
        "corpus_validator_sha256": file_digest(Path(corpus.__file__)),
        "commands": {name: {"returncode": 0} for name in (
            "verify-source-before", "check", "infer", "gate", "control", "bench", "verify-source-after")},
        "artifacts": qualifier.sealed_artifacts(case.folder)}
    path = case.folder / "receipt.json"
    write(path, receipt)
    campaign.promotion["pending_hardware_review"] = {
        "receipt": path.relative_to(root).as_posix(), "receipt_sha256": file_digest(path),
        "target_commit": case.commit}
    return path, receipt


def test_sealed_review_resume_runs_no_models_and_preserves_original_receipt(public_case, monkeypatch):
    case = public_case
    root, campaign, now = controller(case, monkeypatch)
    path, receipt = seal(case, campaign, root, now)
    previous = path.read_bytes()
    review = root / "review.json"
    write(review, accepted_review(evidence(case)))
    result = qualifier.qualify(campaign, repo=root, spec=case.spec, commit=case.commit,
        snapshot="unused", timeout=7200, end=None, review_path=review, resume_receipt=path)
    assert result["status"] == "PASS"
    assert result["deadline_utc"] == receipt["deadline_utc"]
    assert result["commands"] == {}
    assert path.read_bytes() == previous
    assert result["sealed_collection"]["sha256"] == file_digest(path)


@pytest.mark.parametrize("mutation", ["artifact", "extra", "receipt", "pending", "expired", "extended"])
def test_staged_receipt_rejects_tampering_or_deadline_extension_without_model_work(public_case, monkeypatch, mutation):
    from datetime import timedelta
    case = public_case
    root, campaign, now = controller(case, monkeypatch)
    path, receipt = seal(case, campaign, root, now)
    end = None
    if mutation == "artifact":
        target = case.folder / "answers.json"
        target.write_text(target.read_text() + " ")
    elif mutation == "extra":
        write(case.folder / "extra.json", {})
    elif mutation == "receipt":
        receipt["source_commit"] = "f" * 40
        write(path, receipt)
    elif mutation == "pending":
        campaign.promotion["pending_hardware_review"]["target_commit"] = "f" * 40
    elif mutation == "expired":
        receipt["deadline_utc"] = (now - timedelta(seconds=1)).isoformat()
        write(path, receipt)
        campaign.promotion["pending_hardware_review"]["receipt_sha256"] = file_digest(path)
    else:
        end = now + timedelta(hours=3)
    with pytest.raises(PublishError):
        qualifier.qualify(campaign, repo=root, spec=case.spec, commit=case.commit,
            snapshot="unused", timeout=7200, end=end, review_path=root / "unused.json", resume_receipt=path)


def test_rejected_review_is_retained_and_cannot_be_replaced(public_case, monkeypatch):
    case = public_case
    root, campaign, now = controller(case, monkeypatch)
    path, _ = seal(case, campaign, root, now)
    previous = path.read_bytes()
    review = accepted_review(evidence(case))
    review["cases"][0]["status"] = "regressed"
    review_path = root / "review.json"
    write(review_path, review)
    with pytest.raises(PublishError):
        qualifier.qualify(campaign, repo=root, spec=case.spec, commit=case.commit,
            snapshot="unused", timeout=7200, end=None, review_path=review_path, resume_receipt=path)
    failed = [json.loads(p.read_text()) for p in path.parent.parent.glob("*-review-*/receipt.json")]
    assert len(failed) == 1 and failed[0]["status"] == "failed"
    assert "pending_hardware_review" not in campaign.promotion
    assert path.read_bytes() == previous


@pytest.mark.parametrize("record", ["admission.json", "receipt.json"])
def test_failed_or_crashed_attempt_blocks_fresh_public_redraw(public_case, monkeypatch, record):
    case = public_case
    root, campaign, now = controller(case, monkeypatch)
    write(case.folder / record, {"schema": qualifier.SCHEMA, "target_commit": case.commit,
                                "status": "started" if record == "admission.json" else "failed"})
    with pytest.raises(PublishError, match="already has an attempt"):
        qualifier.qualify(campaign, repo=root, spec=case.spec, commit=case.commit,
            snapshot="unused", timeout=7200, end=None)


@pytest.mark.parametrize("failure", [None, "infer", "bench", "cleanup", "duplicate-success"])
def test_public_controller_collects_once_cleans_checkout_and_seals_before_review(public_case, monkeypatch, failure):
    import shutil
    import time
    case = public_case
    root, campaign, now = controller(case, monkeypatch)
    case.spec["delivery"]["validators"] = {"check": "CHECK_JSON ", "gate": "GATE PASS",
        "control": "CONTROL PASS", "bench": "BENCHMARK_JSON "}
    commands, git_calls = [], []
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    def git(repo, *args, **kwargs):
        git_calls.append(args)
        return SimpleNamespace(returncode=1 if failure == "cleanup" and args[:2] == ("worktree", "remove") else 0,
                               stdout=case.commit)
    monkeypatch.setattr(qualifier, "_git", git)
    def capture(argv, *, cwd, environment, timeout_seconds):
        action = argv[2]
        commands.append(action)
        assert "PYTHONSAFEPATH" not in environment
        assert 0 < timeout_seconds <= 120
        assert 0 < float(environment["ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC"]) - time.monotonic() <= 120
        output = Path(environment["ENGINETAILOR_TARGET_EVIDENCE_DIR"]).parent
        if action == "infer":
            shutil.copytree(case.folder / "answers.collection", output / "answers.collection")
            shutil.copyfile(case.folder / "answers.json", output / "answers.json")
        elif action == "gate":
            shutil.copytree(case.folder / "benchmark/numerical", output / "benchmark/numerical")
            shutil.copyfile(case.folder / "benchmark/gate.json", output / "benchmark/gate.json")
        elif action == "control":
            shutil.copyfile(case.folder / "benchmark/control.json", output / "benchmark/control.json")
        elif action == "bench":
            shutil.copytree(case.folder / "benchmark/draw", output / "benchmark/draw")
        text = case.spec["delivery"]["validators"].get(action, "SOURCE VERIFIED") + "{}\n"
        if failure == "duplicate-success" and action == "check":
            text += text
        print(text, end="")
        return (1 if action == failure else 0), text
    monkeypatch.setattr(qualifier, "_run_captured", capture)
    def collect():
        return qualifier.qualify(campaign, repo=root, spec=case.spec, commit=case.commit,
                                 snapshot="CPU fake only", timeout=120, end=None)
    if failure is None:
        result = collect()
        assert result["status"] == "review_required"
        assert commands == ["verify-source", "check", "infer", "gate", "control", "bench", "verify-source"]
        path = Path(result["receipt"])
        receipt = json.loads(path.read_text())
        qualifier.check_seal(path, receipt, campaign, case.spec, case.commit, root)
        assert receipt["status"] == "review_required"
        assert "hardware_qualification" not in campaign.promotion
    else:
        with pytest.raises(PublishError):
            collect()
        receipts = [json.loads(p.read_text()) for p in (root / "delivery-qualification").glob("*/receipt.json")]
        assert len(receipts) == 1 and receipts[0]["status"] == "failed"
        assert "pending_hardware_review" not in campaign.promotion
    assert any(args[:2] == ("worktree", "remove") for args in git_calls)
    count = len(commands)
    with pytest.raises(PublishError, match="already has an attempt"):
        collect()
    assert len(commands) == count

@pytest.mark.parametrize("mode", ["full212", "teacher32", "arm"])
def test_public_collector_wires_exact_scope_caps_fresh_sessions_and_cleanup(public_case, monkeypatch, mode):
    import sys
    from enginetailor.models.mlx.m4 import engine
    from enginetailor.models.mlx import snapshot as snapshots
    case = public_case
    spec = copy.deepcopy(case.spec)
    bundle = spec["text_agent_inputs"]
    for index, cap in ((0, 512), (1, 1024)):
        request = bundle["materialized"]["requests"][index]
        request["generation"]["max_new_tokens"] = cap
        metadata = bundle["materialized"]["manifest"]["rows"][index]
        metadata.update(max_new_tokens=cap, required_context_tokens=2 + cap,
                        request_sha256=canonical_hash(request))
    spec["delivery"]["qualification_review"]["inputs_sha256"] = canonical_hash(bundle)
    model_path = case.folder / "fake-weights"
    write(model_path / "config.json", {"vocab_size": 151936, "max_position_embeddings": 32768})
    write(model_path / "generation_config.json", {"eos_token_id": [151643, 151645]})
    snap = SimpleNamespace(path=model_path, manifest_sha256=adapter.SNAPSHOT_SHA256)
    events, caps = [], []
    class Session:
        def __init__(self):
            self.values = iter([10, 11, 151645])
        def prefill_top1(self, prompt):
            events.append(("prefill", prompt))
            return next(self.values)
        def decode_top1(self, token):
            events.append(("decode", token))
            return next(self.values)
        def close(self):
            events.append(("session-close",))
    class Runner:
        def __init__(self, snapshot, variant):
            assert snapshot is snap and variant == "fusion"
            self.variant = variant
            self.model = SimpleNamespace(parameters=lambda: {})
            self.weight_dtypes = {"bfloat16": 1}
            self.mx = SimpleNamespace(synchronize=lambda: events.append(("sync",)))
        def memory_stats(self):
            return {"active_bytes": 100, "cache_bytes": 200, "peak_bytes": 300}
        def reset_peak_memory(self):
            events.append(("reset-peak",))
        def new_session(self):
            events.append(("new-session",))
            return Session()
        def close(self):
            events.append(("runner-close",))
    original_stream = adapter.selected_stream
    def stream(*args, **kwargs):
        caps.append(kwargs["max_new_tokens"])
        return original_stream(*args, **kwargs)
    tokenizer = SimpleNamespace(decode=lambda tokens, skip_special_tokens: "Complete answer." if skip_special_tokens else "Complete answer.<eos>")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)))
    monkeypatch.setitem(sys.modules, "mlx.utils", SimpleNamespace(
        tree_flatten=lambda _: [("weight", SimpleNamespace(dtype="bfloat16"))]))
    monkeypatch.setattr(engine, "MlxRunner", Runner)
    monkeypatch.setattr(snapshots, "snapshot_manifest", lambda _: (adapter.SNAPSHOT_SHA256, []))
    monkeypatch.setattr(adapter, "inherited_metal_lock_fd", lambda: 123)
    monkeypatch.setattr(adapter, "check_deadline", lambda: 60)
    from orchestrate import target_agent_text_consumer
    monkeypatch.setattr(target_agent_text_consumer, "check_deadline", lambda: 60)
    monkeypatch.setattr(adapter, "check", lambda *_: case.binding["environment"])
    monkeypatch.setattr(adapter, "identity", lambda *_: {
        **case.binding, "inputs_sha256": spec["delivery"]["qualification_review"]["inputs_sha256"]})
    monkeypatch.setattr(adapter, "prepare_inputs", lambda *_: bundle["prepared"])
    monkeypatch.setattr(adapter, "selected_stream", stream)
    ids = case.ids if mode == "full212" else sorted(COHORT32) if mode == "teacher32" else list(PERFORMANCE_IDS)
    output = case.folder / ("collected-" + mode)
    result = adapter.collect(spec, snap, output, ids, teacher=mode == "teacher32", warmup=mode == "arm")
    count = len(ids) * (2 if mode == "arm" else 1)
    assert sum(event[0] == "new-session" for event in events) == count
    assert sum(event[0] == "session-close" for event in events) == count
    assert events[-1] == ("runner-close",)
    expected_caps = {r["id"]: r["generation"]["max_new_tokens"] for r in bundle["materialized"]["requests"]}
    assert caps == [expected_caps[i] for i in ids] * (2 if mode == "arm" else 1)
    assert [r["id"] for r in result["rows"]] == ids
    assert len(result["warmup_rows"]) == (8 if mode == "arm" else 0)
    assert all(row["selected_api"] == "Session.prefill_top1/decode_top1" for row in result["rows"])
    if mode == "teacher32":
        assert all(row["reference_token_ids"] == bundle["numerical"][row["id"]] for row in result["rows"])
        assert numerical_decision(result["rows"], ids)["passed"]
    with pytest.raises(FileExistsError):
        adapter.collect(spec, snap, output, ids, teacher=mode == "teacher32", warmup=mode == "arm")


@pytest.mark.parametrize("change", [None, "hardware", "python", "dependency", "tokenizer"])
def test_public_environment_check_enforces_actual_pins_without_loading_a_model(public_case, monkeypatch, change):
    import sys
    from enginetailor.models.mlx.m4 import support
    case = public_case
    spec = copy.deepcopy(case.spec)
    root = case.folder / "target"
    root.mkdir()
    (root / "requirements.lock").write_text("fixture-package==1.2.3\n")
    spec["delivery"].update(python=f"{sys.version_info.major}.{sys.version_info.minor}", requirements="requirements.lock")
    spec["text_agent_inputs"]["materialized"]["manifest"].update(transformers_version="5.4.0", tokenizers_version="0.22.2")
    device = {"device_name": "Apple M4", "memory_size": 17179869184}
    versions = {"transformers": "5.4.0", "tokenizers": "0.22.2"}
    installed = "1.2.3"
    if change == "hardware":
        device["device_name"] = "Different hardware"
    elif change == "python":
        spec["delivery"]["python"] = "3.0"
    elif change == "dependency":
        installed = "changed"
    elif change == "tokenizer":
        versions["tokenizers"] = "changed"
    core = SimpleNamespace(device_info=lambda: device)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setenv("ENGINETAILOR_TARGET_SPEC", str(root / "target-spec.json"))
    monkeypatch.setattr(adapter.importlib.metadata, "version", lambda _: installed)
    monkeypatch.setattr(support, "package_versions", lambda: versions)
    monkeypatch.setattr(support, "environment_manifest", lambda: {"platform": "CPU fake device"})
    def check():
        return adapter.check(spec, SimpleNamespace(manifest_sha256=adapter.SNAPSHOT_SHA256))
    if change is None:
        assert check()["status"] == "PASS"
    else:
        with pytest.raises(ValueError):
            check()


@pytest.fixture
def native_confirmation(public_case, monkeypatch):
    from enginetailor.models.mlx import agent_text_eval as runner, gate_agent_text as gate
    from orchestrate.campaign import text_existing_source as reuse
    from orchestrate.target_agent_text_protocol import METRIC
    case = public_case
    repo = case.folder
    destination = repo / "confirm-fixture"
    destination.mkdir()
    source = {"commit": reuse.SEED, "runtime_bindings": {"fixture": "unchanged"}}
    snapshot = {"manifest_sha256": adapter.SNAPSHOT_SHA256}
    environment = {"mlx_device": {"device_name": "Apple M4", "memory_size": 17179869184},
                   "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}}
    cohort = sorted(COHORT32)
    monkeypatch.setattr(runner, "_suite", lambda: SimpleNamespace(strict_json=json.loads))
    monkeypatch.setattr(reuse, "committed", lambda repo, path, *a, **kw: (repo / path).read_bytes())
    original_binding = case.native["original"]["manifest"]["binding"]
    original_binding.update(source=source, snapshot=snapshot)
    case.native["oracle_review"] = {"review_sha256": "approved-fixture"}
    oracle = {name: file_digest(gate.CONTROL_ROOT / name) for name in (
        "enginetailor/models/mlx/m4/reference.py", "enginetailor/checkpoint.py", "enginetailor/kv_cache.py")}

    def collection(path, ids, *, teacher=False, warmup=False):
        public = case.collection(path, ids, teacher=teacher, warmup=warmup)
        binding = {"source": source, "snapshot": snapshot, "environment": environment,
            "versions": {"mlx": "0.31.2"}, "selection": "fusion",
            "role": "teacher_forced" if teacher else "candidate", "warmup": warmup,
            "materialized": case.native["materialized"]["binding"], "case_ids": list(ids),
            "reference_receipt_sha256": corpus.PINS["numerical"]["sha256"] if teacher else None,
            "oracle_sha256": oracle, "collector_sha256": file_digest(Path(runner.__file__)),
            "vocab_size": 151936, "eos_token_ids": [151643, 151645]}
        bound = canonical_hash(binding)
        artifacts = {"manifest.json": write(path / "manifest.json", {
            "schema": runner.SCHEMA, "binding": binding, "binding_sha256": bound})}
        for phase, rows in (("cases", public["rows"]), ("warmup", public["warmup_rows"])):
            for row in rows:
                name = _case_filename(row["id"], phase)
                artifacts[name] = write(path / name, {"row": row, "sha256": canonical_hash(row),
                                                     "binding_sha256": bound})
        write(path / "receipt.json", {"schema": runner.SCHEMA, "status": "completed",
                                      "binding_sha256": bound, "artifacts": artifacts})
        return runner.load_collection(path)

    reviewed = collection(destination / "independent-answers", cohort)
    numerical = collection(destination / "independent-numerical", cohort, teacher=True)
    draw = destination / "independent-draw"
    arms, identities = [], {}
    for pair, order in enumerate(PAIRS):
        for position, letter in enumerate(order):
            data = collection(draw / f"arm{len(arms):02d}", PERFORMANCE_IDS, warmup=True)
            role = "base" if letter == "A" else "candidate"
            binding = data["manifest"]["binding"]
            identities[role] = {k: binding[k] for k in ("source", "snapshot", "selection", "versions", "environment")}
            arms.append({"pair": pair, "position": position, "role": role, "rows": gate.normalized_rows(data)})
    summary = {**decide_pairs(arms), "base_commit": reuse.SEED, "candidate_commit": reuse.SEED,
               "execution_identity": identities, "evidence_directory": str(draw)}
    write(draw / "request.json", {"schema": "enginetailor.text_agent_draw.v1", "base_commit": reuse.SEED,
        "candidate_commit": reuse.SEED, "protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
        "manifest_sha256": corpus.PINS["manifest"]["sha256"], "started_at_ns": 1})
    write(draw / "summary.json", summary)
    write(draw / "receipt.json", {"status": "completed", "request_sha256": file_digest(draw / "request.json"),
        "summary_sha256": file_digest(draw / "summary.json"),
        "arm_receipts": {f"arm{i:02d}": file_digest(draw / f"arm{i:02d}/receipt.json") for i in range(12)}})
    semantic = {"candidate_receipt_sha256": "reviewed", "pairs_sha256": "all-full-pairs", "review_sha256": "read"}
    result = {"schema": "enginetailor.text_agent_gate.v1", "mode": "qualify", "passed": True,
        "corrupt": False, "source_commit": reuse.SEED, "worker_draw": None, "pins": corpus.PINS,
        "trusted_gate_sha256": file_digest(Path(gate.__file__)), "semantic": semantic,
        "oracle_review": case.native["oracle_review"], "quality_scope": {"round_case_ids": cohort,
            "original_case_count": 212, "phasefull212_status": "separate_report_not_certified_by_round_gate"},
        "quality": numerical_decision(numerical["rows"], cohort), "paired": summary,
        "metric": {"name": METRIC, "direction": "lower", "base_ms": summary["primary_values_ms"]["base"],
            "candidate_ms": summary["primary_values_ms"]["candidate"], "candidate_base_ratio": summary["candidate_base_ratio"]}}
    write(destination / "result.json", result)
    return SimpleNamespace(repo=repo, folder=destination, native=case.native, reviewed=reviewed,
        semantic=semantic, result=result, control=numerical_decision(numerical["rows"], cohort, corrupt=True))


@pytest.mark.parametrize("change", [None, "calibration", "oracle", "denominator", "metric", "identity", "request", "warmup"])
def test_final_confirmation_replays_all_fresh_source_bound_work(native_confirmation, change):
    from orchestrate.campaign import text_existing_source as reuse
    case = native_confirmation
    if change in {"calibration", "oracle", "denominator", "metric"}:
        if change == "calibration":
            case.result["mode"] = "calibrate"
        elif change == "oracle":
            case.result["oracle_review"] = {"review_sha256": "substituted"}
        elif change == "denominator":
            case.result["quality_scope"]["original_case_count"] = 32
        else:
            case.result["metric"]["candidate_ms"] = 0
        write(case.folder / "result.json", case.result)
    elif change in {"identity", "request"}:
        draw = case.folder / "independent-draw"
        path = draw / ("summary.json" if change == "identity" else "request.json")
        payload = json.loads(path.read_text())
        if change == "identity":
            payload["execution_identity"]["base"]["snapshot"] = {"manifest_sha256": "substituted"}
        else:
            payload["protocol_sha256"] = "substituted"
        write(path, payload)
        receipt = json.loads((draw / "receipt.json").read_text())
        receipt["summary_sha256" if change == "identity" else "request_sha256"] = file_digest(path)
        write(draw / "receipt.json", receipt)
    elif change == "warmup":
        path = case.folder / "independent-draw/arm00" / _case_filename(PERFORMANCE_IDS[0], "warmup")
        value = json.loads(path.read_text())
        value["row"]["text"] = "Unreviewed changed warmup answer"
        write(path, value)
    def replay():
        reuse._confirmation(case.repo, case.folder, case.native, case.reviewed, case.semantic, corpus.PINS,
                            expected_result=case.result, expected_control=case.control)
    if change is None:
        replay()
    else:
        with pytest.raises((ValueError, reuse.ExistingSourceError)):
            replay()
