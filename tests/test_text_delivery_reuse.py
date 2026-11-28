"""The unchanged-source exception stays limited to its reviewed stage and closure."""
import copy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from orchestrate.campaign import text_existing_source as reuse, target_text_qualify as qualification
from orchestrate.campaign.existing_source import ExistingSourceError
from orchestrate.campaign.target_publish import PublishError

ROOT = Path(__file__).resolve().parents[1]

# These boundaries are checked against historical campaign records, which stay
# outside Git since 2026-10-14 (docs/ARCHIVE.md).
needs_campaign_records = pytest.mark.skipif(
    not (ROOT / "campaigns/qwen3-m4-text-agent-12h-20261010-s04/campaign_state.json").exists(),
    reason="historical campaign records are local-only (docs/ARCHIVE.md)")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def authority(monkeypatch):
    recorded = json.loads((ROOT / reuse.corpus.PREFIX / "campaign_state.json").read_text())
    state = SimpleNamespace(**{k: copy.deepcopy(recorded[k]) for k in (
        "name", "created_utc", "target_identity", "continuations", "original_window")})
    calls = []
    monkeypatch.setattr(reuse.continuation, "verify_original_window", lambda st, **kw: calls.append("original-window"))
    monkeypatch.setattr(reuse, "committed", lambda *a, **kw: calls.append(a[1:]) or b"{}")
    return state, calls


@needs_campaign_records
def test_exact_owner_scope_still_calls_canonical_window_and_root_review(authority):
    state, calls = authority
    reuse.owner_window(ROOT, state)
    assert calls == ["original-window", (
        reuse.corpus.PREFIX + "/preparation/ROOT-TEXT-DELIVERY-REVIEW.json",
        "0039ad50acd61101ef801795605e7e067312b6ec171b3473df369f54310f207e")]


@pytest.mark.parametrize("field", ["name", "created_utc", "target", "continuation", "start_utc", "source_search_cutoff_utc",
                                   "deadline_utc", "authorization_sha256", "spec_sha256", "spec_path"])
@needs_campaign_records
def test_owner_exception_rejects_other_stage_or_clock_before_any_other_work(authority, field):
    state, calls = authority
    if field in {"name", "created_utc"}:
        setattr(state, field, getattr(state, field) + "changed")
    elif field == "target":
        state.target_identity["workload"] += "changed"
    elif field == "continuation":
        state.continuations = [{}]
    else:
        state.original_window[field] += "changed"
    with pytest.raises(ExistingSourceError):
        reuse.owner_window(ROOT, state)
    assert calls == []


@pytest.fixture
def closure_repo(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.name", "CPU test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    for name in reuse.RUNTIME + reuse.OVERLAYS + reuse.TOOLS + ["orchestrate/target_entry.py"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("reviewed fixture: " + name)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "unchanged seed and reviewed tools")
    seed = git(tmp_path, "rev-parse", "HEAD")
    monkeypatch.setattr(reuse, "SEED", seed)
    spec = {"common_runtime_files": list(reuse.RUNTIME), "overlay_files": list(reuse.OVERLAYS),
            "generated_source_overrides": [], "delivery": {"tools": list(reuse.TOOLS)}}
    return tmp_path, seed, spec


def test_closed_seed_runtime_and_reviewed_tools_bind_actual_git_blobs(closure_repo):
    repo, reviewed, spec = closure_repo
    runtime, tools = reuse.closure(repo, spec, reviewed)
    assert set(runtime) == set(reuse.RUNTIME + reuse.OVERLAYS)
    assert set(tools) == set(reuse.TOOLS + ["orchestrate/target_entry.py"])
    assert all(v["origin"] == reviewed for v in [*runtime.values(), *tools.values()])


@pytest.mark.parametrize("change", ["runtime", "tool", "extra-runtime", "extra-tool", "relocation", "override"])
def test_closed_inventory_rejects_runtime_tool_or_projection_substitution(closure_repo, change):
    repo, reviewed, spec = closure_repo
    if change in {"runtime", "tool"}:
        path = repo / (reuse.RUNTIME[0] if change == "runtime" else reuse.TOOLS[0])
        path.write_text("changed")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "unreviewed drift")
    elif change == "extra-runtime":
        spec["common_runtime_files"].append("extra.py")
    elif change == "extra-tool":
        spec["delivery"]["tools"].append("orchestrate/extra.py")
    elif change == "relocation":
        spec["reference_relocations"] = [{}]
    else:
        spec["generated_source_overrides"] = ["run.py"]
    with pytest.raises(ExistingSourceError):
        reuse.closure(repo, spec, reviewed)


def test_calibration_slug_cannot_enter_final_archive(tmp_path):
    with pytest.raises(ExistingSourceError, match="FINAL"):
        reuse.final_archive(tmp_path, None, "text-agent-s04-baseline-calibration-v2")


@pytest.mark.parametrize("change", ["missing", "unverified", "wrong-candidate", "unarchived", "worker-gate-pending"])
def test_final_reuse_requires_real_independent_qualification_before_reading_an_archive(tmp_path, change):
    task = {"change_class": "measurement", "integration_policy": "archive_only",
            "base_commit": reuse.SEED, "candidate_commit": reuse.SEED, "source_change_paths": [],
            "verify": {"green": True, "candidate_commit": reuse.SEED},
            "result": {"gate": "PASS"}, "merge": {"archived": True, "action": "archive"}}
    state = SimpleNamespace(tasks={reuse.SLUG: task})
    if change == "missing":
        state.tasks.clear()
    elif change == "unverified":
        task["verify"]["green"] = False
    elif change == "wrong-candidate":
        task["verify"]["candidate_commit"] = "f" * 40
    elif change == "unarchived":
        task["merge"]["archived"] = False
    else:
        task["result"]["gate"] = "n/a"
    with pytest.raises(reuse.promotion.PromotionError):
        reuse.final_archive(tmp_path, state, reuse.SLUG)


@pytest.mark.parametrize("mutation", ["source", "nonterminal", "active", "unarchived", "target"])
def test_changed_runtime_or_unfinished_campaign_cannot_reuse(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(reuse, "owner_window", lambda *_: None)
    monkeypatch.setattr(reuse.promotion, "_integration_head", lambda *_: reuse.SEED)
    monkeypatch.setattr(reuse.promotion, "_git", lambda *_: SimpleNamespace(stdout=""))
    state = SimpleNamespace(substrate_kind="existing_target", substrate_commit=reuse.SEED,
        status="stopped_incomplete", tasks={"task": {"merge": {"archived": True}}},
        target_branch="target/qwen3-06b-m4-bf16-text-agent32-v1", running_tasks=lambda: [])
    if mutation == "source":
        state.substrate_commit = "f" * 40
    elif mutation == "nonterminal":
        state.status = "running"
    elif mutation == "active":
        state.running_tasks = lambda: ["still-running"]
    elif mutation == "unarchived":
        state.tasks["task"]["merge"]["archived"] = False
    else:
        state.target_branch = "target/other"
    with pytest.raises(ExistingSourceError):
        reuse.validate(state, reuse.SLUG, repo=tmp_path, spec_path="", reviewed_main_commit="", evidence_path="")


def test_implementation_permission_is_not_public_hardware_audit(tmp_path):
    spec = {"text_agent_audit": {"path": reuse.corpus.PREFIX + "/preparation/ROOT-TEXT-DELIVERY-REVIEW.json",
                                 "sha256": "0" * 64}}
    with pytest.raises(PublishError, match="implementation audit"):
        qualification.require_audit(tmp_path, spec)

@pytest.mark.parametrize("mutation", [None, "changed", "extra", "missing", "symlink"])
def test_final_raw_archive_must_match_complete_committed_git_tree(tmp_path, mutation):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.name", "CPU test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    directory = tmp_path / "runs/final/evidence"
    directory.mkdir(parents=True)
    artifact = directory / "raw.json"
    artifact.write_text('{"raw":"complete"}')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "complete raw evidence")
    if mutation == "changed":
        artifact.write_text('{"raw":"changed"}')
    elif mutation == "extra":
        (directory / "extra.json").write_text("{}")
    elif mutation == "missing":
        artifact.unlink()
    elif mutation == "symlink":
        saved = tmp_path / "saved.json"
        artifact.rename(saved)
        artifact.symlink_to(saved)
    if mutation is None:
        reuse.archived_tree(tmp_path, directory)
    else:
        with pytest.raises(ExistingSourceError):
            reuse.archived_tree(tmp_path, directory)



@pytest.mark.parametrize("change", ["status", "missing-implementation", "missing-protected", "root-hash", "tool-drift"])
def test_public_audit_requires_exact_passing_validated_source(tmp_path, monkeypatch, change):
    from orchestrate.campaign import existing_source
    hashes = {p: "a" * 64 for p in qualification.IMPLEMENTATION_PATHS}
    record = {"status": "PASS", "implementation_sha256": hashes,
              "unchanged_protected_sha256": {p: "e" * 64 for p in qualification.PROTECTED_PATHS}}
    review = {"schema": "enginetailor.text_delivery_implementation_review.v1",
              "decision": "approved_for_public_qualification", "reviewer": "independent CPU fixture",
              "validation": {"path": reuse.corpus.PREFIX + "/preparation/TEXT-DELIVERY-VALIDATION.json",
                             "sha256": "b" * 64}, "implementation_sha256": copy.deepcopy(hashes)}
    audit = reuse.corpus.PREFIX + "/preparation/ROOT-TEXT-DELIVERY-IMPLEMENTATION-REVIEW.json"
    spec = {"text_agent_audit": {"path": audit, "sha256": "c" * 64}}
    if change == "status":
        record["status"] = "failed"
    elif change == "missing-implementation":
        record["implementation_sha256"].pop(next(iter(hashes)))
    elif change == "missing-protected":
        record["unchanged_protected_sha256"].pop(next(iter(qualification.PROTECTED_PATHS)))
    elif change == "root-hash":
        review["implementation_sha256"][next(iter(hashes))] = "d" * 64
    def committed(repo, path, sha=None):
        if path == audit:
            return json.dumps(review).encode()
        if path == review["validation"]["path"]:
            return json.dumps(record).encode()
        raise ExistingSourceError("reviewed file drifted")
    monkeypatch.setattr(existing_source, "committed", committed)
    with pytest.raises((PublishError, ExistingSourceError)):
        qualification.require_audit(tmp_path, spec)


def test_valid_root_audit_checks_every_implementation_and_unchanged_protected_file(tmp_path, monkeypatch):
    from orchestrate.campaign import existing_source
    implementation = {p: "a" * 64 for p in qualification.IMPLEMENTATION_PATHS}
    protected = {p: "b" * 64 for p in qualification.PROTECTED_PATHS}
    record = {"status": "PASS", "implementation_sha256": implementation, "unchanged_protected_sha256": protected}
    validation = reuse.corpus.PREFIX + "/preparation/TEXT-DELIVERY-VALIDATION.json"
    audit = reuse.corpus.PREFIX + "/preparation/ROOT-TEXT-DELIVERY-IMPLEMENTATION-REVIEW.json"
    review = {"schema": "enginetailor.text_delivery_implementation_review.v1",
        "decision": "approved_for_public_qualification", "reviewer": "Independent CPU fixture",
        "validation": {"path": validation, "sha256": "c" * 64}, "implementation_sha256": implementation}
    calls = {}
    def committed(repo, path, sha=None):
        calls[path] = sha
        if path == audit:
            return json.dumps(review).encode()
        if path == validation:
            return json.dumps(record).encode()
        assert sha == {**implementation, **protected}[path]
        return b"committed bytes verified by the separately tested helper"
    monkeypatch.setattr(existing_source, "committed", committed)
    descriptor = {"path": audit, "sha256": "d" * 64}
    assert qualification.require_audit(tmp_path, {"text_agent_audit": descriptor}) == descriptor
    assert calls == {audit: "d" * 64, validation: "c" * 64, **implementation, **protected}
