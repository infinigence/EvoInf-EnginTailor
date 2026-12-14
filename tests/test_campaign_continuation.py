"""Continuation is a new reviewed epoch, never an admission/clock bypass."""
import contextlib
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess

import pytest
from orchestrate.campaign import cleanup, continuation as c, iteration, lifecycle, merge, promotion, state, supervisor
from orchestrate.campaign import search_finalize
from orchestrate.campaign import collect


def git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def commit(repo, message):
    git(repo, "add", ".")
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


def qualify(st, slug, head):
    st.tasks[slug] = {"status": "archived", "change_class": "measurement",
        "integration_policy": "archive_only", "base_commit": head, "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head}, "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"}}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "tests@example.invalid")
    git(repo, "config", "user.name", "Tests")
    prefix = "enginetailor/models/demo/"
    (repo / prefix).mkdir(parents=True)
    (repo / prefix / "reference.py").write_text("ORACLE = 1\n")
    (repo / "frozen.json").write_text('{"original":true}\n')
    origin = commit(repo, "trusted judges")
    git(repo, "switch", "-qc", "campaign/old")
    (repo / prefix / "engine.py").write_text("ENGINE = 2\n")
    (repo / prefix / "candidate.py").write_text("CANDIDATE = 3\n")
    (repo / "campaigns/old").mkdir(parents=True)
    (repo / "campaigns/old/control.md").write_text("not runtime\n")
    source = commit(repo, "previous qualified source and historical control")
    git(repo, "switch", "-q", "main")
    (repo / ".gitignore").write_text("/runs/\n")
    archive = repo / "runs/final-check"
    archive.mkdir(parents=True)
    (archive / "META.md").write_text(f"- base:        {source}\n- head:        {source}\n")
    for name in ("TASK.md", "RESULT.md", ".task-contract.json"):
        (archive / name).write_text("archived\n")
    (archive / "diff.patch").write_text("")
    root = repo / "campaigns/old/continuation"
    root.mkdir(parents=True)
    (root / "OWNER.md").write_text("Owner authorizes a new 24h epoch and reviewed recovery.\n")
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    fmt = lambda x: x.strftime("%Y-%m-%dT%H:%M:%SZ")
    start = now - dt.timedelta(minutes=1)
    st = state.CampaignState("old", created_utc=fmt(now - dt.timedelta(days=2)), status="escalated")
    st.lifecycle_policy_version = 1
    st.target_identity = {"id": "M-H-W", "model": "M", "hardware": "H", "workload": "W"}
    st.substrate_kind = "existing_target"
    st.substrate_ref = st.substrate_commit = origin
    st.integration_branch = "campaign/old"
    st.integration_worktree = str(tmp_path / "old-integration")
    st.integration_head = source
    st.target_branch = "target/M-H-W"
    st.cleanup_policy = "safe"
    st.budget.update(max_wall_hours=18, max_parallel_workers=1)
    st.counters.update(dispatched=1, stops=1)
    qualify(st, "final-check", source)
    st.tasks["final-check"]["merge"]["archive_sha256"] = cleanup.archive_receipt(archive, source)
    budget = {"parent_campaign": "old", "original_stage_start_utc": st.created_utc,
        "original_stage_deadline_utc": fmt(c._parse(st.created_utc) + dt.timedelta(hours=18)),
        "start_utc": fmt(start), "deadline_utc": fmt(start + dt.timedelta(hours=24)),
        "source_search_cutoff_utc": fmt(start + dt.timedelta(hours=22.5)),
        "additional_wall_hours": 24, "max_parallel_metal_workers": 1,
        "historical_contracts_unchanged": True, "original_frozen_answers_preserved": True,
        "qualified_starting_source": source}
    (root / "budget.json").write_bytes(c._json_bytes(budget))
    seed = commit(repo, "owner authorization")
    assert git(repo, "ls-files", "runs") == ""
    bindings = {prefix + name: c._digest(c._committed(repo, source, prefix + name))
                for name in ("engine.py", "candidate.py", "reference.py")}
    spec = {"schema_version": 1, "campaign": "old", "stage": "additional-24h",
        "before_state_sha256": c._digest(c._json_bytes(st.to_dict())),
        "authorization_path": "campaigns/old/continuation/OWNER.md",
        "authorization_sha256": c._digest((root / "OWNER.md").read_bytes()),
        "budget_path": "campaigns/old/continuation/budget.json",
        "budget_sha256": c._digest((root / "budget.json").read_bytes()),
        "qualified_source_commit": source, "qualification_task": "final-check",
        "main_seed_commit": seed, "integration_branch": "campaign/old-additional-24h",
        "integration_worktree": str(tmp_path / "new-integration"),
        "runtime_paths": [prefix + "engine.py", prefix + "candidate.py"],
        "source_bindings": bindings, "preserved_inputs": {"frozen.json": c._digest((repo / "frozen.json").read_bytes())}}
    (root / "spec.json").write_bytes(c._json_bytes(spec))
    review = commit(repo, "reviewed continuation spec")
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    monkeypatch.setattr(merge, "_merge_lock", contextlib.nullcontext)
    state.save(st)
    return repo, st, spec, review


def test_dry_run_preserves_all_refs_state_and_main_index(prepared):
    repo, st, spec, review = prepared
    before = state.state_path(st.name).read_bytes()
    refs = git(repo, "show-ref")
    result = c.continue_campaign(st.name, "campaigns/old/continuation/spec.json", repo=repo, dry_run=True)
    assert result["dry_run"] is True
    assert git(repo, "show-ref") == refs
    assert state.state_path(st.name).read_bytes() == before
    assert not list((repo / "campaigns/old/continuation").glob("*-before-state.json"))


def test_seed_is_exact_qualified_runtime_without_historical_control_and_originals(prepared):
    repo, old, spec, review = prepared
    result = c.continue_campaign(old.name, "campaigns/old/continuation/spec.json", repo=repo)
    current = state.load(old.name)
    assert current.status == "running"
    assert current.created_utc == old.created_utc
    assert current.budget == old.budget and current.counters == old.counters and current.tasks == old.tasks
    assert git(repo, "rev-parse", "campaign/old") == spec["qualified_source_commit"]
    assert git(repo, "rev-parse", "main") == review
    assert set(git(repo, "diff", "--name-only", spec["main_seed_commit"], result["seed_commit"]).splitlines()) == set(spec["runtime_paths"])
    for path in spec["source_bindings"]:
        assert c._committed(repo, result["seed_commit"], path) == c._committed(repo, spec["qualified_source_commit"], path)
    lifecycle.validate_state(current, repo=repo)
    assert iteration.campaign_stop_condition(current) is None
    assert supervisor._campaign_deadline(current) == current.wall_window()[1].timestamp()
    at_end = current.wall_window()[1]
    assert iteration.campaign_stop_condition(current, now_utc=at_end)["kind"] == "budget"
    assert json.loads((repo / result["before_state_path"]).read_bytes()) == old.to_dict()
    current.status = "stopped_incomplete"
    with pytest.raises(promotion.PromotionError, match="current integration tip"):
        promotion.validate(current, "final-check", repo=repo)
    qualify(current, "fresh-check", result["seed_commit"])
    plan = promotion.validate(current, "fresh-check", repo=repo)
    assert set(plan["changed_paths"]) == set(spec["runtime_paths"])
    (repo / spec["runtime_paths"][0]).write_text("owner main drift\n")
    commit(repo, "concurrent main runtime edit")
    with pytest.raises(promotion.PromotionError, match="main changed"):
        promotion.validate(current, "fresh-check", repo=repo)


@pytest.mark.parametrize("mutation,match", [
    ("expired", "expired"), ("future", "future"), ("clock-reset", "original"),
    ("no-reserve", "90 minutes"), ("moved-source", "qualified source"),
    ("bad-binding", "closure hash"), ("protected", "protected infrastructure"),
    ("red-gate", "independent green"), ("active-task", "no active"),
    ("counters-reset", "campaign changed"), ("stop-streak", "STOP streak"),
])
def test_refuses_invalid_authority_without_mutation(prepared, mutation, match):
    repo, st, spec, review = prepared
    spec = copy.deepcopy(spec)
    now = dt.datetime.now(dt.timezone.utc)
    if mutation in {"expired", "future", "no-reserve", "clock-reset"}:
        budget = json.loads((repo / spec["budget_path"]).read_bytes())
        if mutation == "expired":
            now = c._parse(budget["deadline_utc"]) + dt.timedelta(seconds=1)
        elif mutation == "future":
            now = c._parse(budget["start_utc"]) - dt.timedelta(seconds=1)
        elif mutation == "no-reserve":
            budget["source_search_cutoff_utc"] = (c._parse(budget["deadline_utc"]) - dt.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            budget["original_stage_start_utc"] = budget["start_utc"]
        (repo / spec["budget_path"]).write_bytes(c._json_bytes(budget))
        spec["budget_sha256"] = c._digest((repo / spec["budget_path"]).read_bytes())
        review = commit(repo, "test invalid budget")
    elif mutation == "moved-source":
        spec["qualified_source_commit"] = spec["main_seed_commit"]
    elif mutation == "bad-binding":
        spec["source_bindings"][spec["runtime_paths"][0]] = "0" * 64
    elif mutation == "protected":
        spec["runtime_paths"].append("enginetailor/models/demo/reference.py")
    elif mutation == "red-gate":
        st.tasks["final-check"]["verify"]["green"] = False
        spec["before_state_sha256"] = c._digest(c._json_bytes(st.to_dict()))
    elif mutation == "active-task":
        st.tasks["working"] = {"status": "running"}
    elif mutation == "counters-reset":
        st.counters["dispatched"] = 0
    elif mutation == "stop-streak":
        st.counters["consecutive_stops"] = 3
        spec["before_state_sha256"] = c._digest(c._json_bytes(st.to_dict()))
    before_refs = git(repo, "show-ref")
    with pytest.raises((ValueError, RuntimeError), match=match):
        c.validate_plan(st, spec, repo=repo, review_commit=review, now=now)
    assert git(repo, "show-ref") == before_refs


def test_receipt_tampering_and_repeated_stage_are_rejected(prepared):
    repo, old, spec, review = prepared
    c.continue_campaign(old.name, "campaigns/old/continuation/spec.json", repo=repo)
    current = state.load(old.name)
    with pytest.raises(ValueError, match="already exists"):
        c.validate_plan(current, spec, repo=repo, review_commit=review)
    current.continuations[-1]["deadline_utc"] = "2099-01-01T00:00:00Z"
    with pytest.raises(lifecycle.LifecycleError, match="clock/stage"):
        lifecycle.validate_state(current, repo=repo)


@pytest.fixture
def final_reserve(prepared):
    repo, old, spec, review = prepared
    c.continue_campaign(old.name, "campaigns/old/continuation/spec.json", repo=repo)
    current = state.load(old.name)
    qualify(current, "new-final", current.integration_head)
    archive = repo / "runs/new-final"
    archive.mkdir(parents=True)
    head = current.integration_head
    (archive / "RESULT.md").write_text(f"---\nslug: new-final\nverdict: STOP\ngate: PASS\ndefault_on: false\ncandidate_commit: {head}\nsuccessful_source_qualification: true\n---\nFresh exact-tip qualification.\nTASK-DONE new-final\n")
    (archive / "META.md").write_text(f"- base:        {head}\n- head:        {head}\n")
    (archive / "diff.patch").write_text("")
    (archive / "TASK.md").write_text("check")
    (archive / ".task-contract.json").write_text("{}")
    current.tasks["new-final"]["merge"]["archive_sha256"] = cleanup.archive_receipt(archive, head)
    # supervisor.tick persists only these compact fields, not collect's full
    # front_matter object (see supervisor.py's collecting transition).
    summary = collect.collect(archive / "RESULT.md")
    current.tasks["new-final"]["result"] = {
        "verdict": summary["verdict"], "gate": summary["gate"],
        "collected_utc": state.utcnow(), "candidate_commit": head,
    }
    current.directions["unresolved"] = {"status": "todo", "reason": "measurement missing"}
    evidence = repo / "campaigns/old/closeout.md"
    evidence.write_text("Exact source qualified; scientific directions remain unresolved.\n")
    source_root = Path(__file__).resolve().parents[1]
    for path in ("orchestrate/campaign/search_finalize.py", "orchestrate/campaign/cli.py"):
        dest = repo / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((source_root / path).read_bytes())
    commit(repo, "reviewed finalization tooling and closeout")
    state.save(current)
    now = c._parse(current.continuations[-1]["source_search_cutoff_utc"]) + dt.timedelta(seconds=1)
    return repo, current, now


def test_source_finalize_dry_run_then_stop_preserves_search_and_clock(final_reserve):
    repo, current, now = final_reserve
    before = state.state_path(current.name).read_bytes()
    refs = git(repo, "show-ref")
    evidence = ["campaigns/old/closeout.md"]
    dry = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now, dry_run=True)
    assert dry["status"] == "stopped_incomplete" and not dry["scientific_completion"]
    assert state.state_path(current.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    result = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    after = state.load(current.name).to_dict()
    expected = current.to_dict()
    expected["status"] = "stopped_incomplete"
    assert after == expected
    assert (repo / result["receipt"]).is_file()
    assert result["directions_unresolved"] and not result["public_delivery_qualified"]


def test_source_refinalize_preserves_committed_prior_receipt_and_state(final_reserve):
    repo, current, now = final_reserve
    evidence = ["campaigns/old/closeout.md"]
    first = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    path = repo / first["receipt"]
    raw = path.read_bytes()
    commit(repo, "retain first closeout")
    # Simulate only supported owner-reopen's status transition. All actual
    # finalizer lifecycle, task, clock and material checks still run.
    reopened = state.load(current.name)
    reopened.status = "running"
    state.save(reopened)
    before = state.state_path(current.name).read_bytes()
    later = now + dt.timedelta(seconds=1)
    dry = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=later, dry_run=True)
    assert state.state_path(current.name).read_bytes() == before
    assert dry["previous_closeout"] == {"path": first["receipt"], "sha256": hashlib.sha256(raw).hexdigest()}
    second = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=later)
    assert second["receipt"] != first["receipt"] and path.read_bytes() == raw
    expected = reopened.to_dict()
    expected["status"] = "stopped_incomplete"
    assert state.load(current.name).to_dict() == expected
    assert len(list(path.parent.glob("*.json"))) == 2


@pytest.mark.parametrize("bad", ["uncommitted", "local-tamper", "symlink", "foreign-window", "future", "missing-timestamp"])
def test_source_refinalize_rejects_unbound_prior_without_mutation(final_reserve, bad):
    repo, current, now = final_reserve
    evidence = ["campaigns/old/closeout.md"]
    first = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    path = repo / first["receipt"]
    if bad in {"foreign-window", "future", "missing-timestamp"}:
        data = json.loads(path.read_bytes())
        if bad == "missing-timestamp":
            data.pop("finalized_utc")
        else:
            data["hard_deadline_utc" if bad == "foreign-window" else "finalized_utc"] = "2099-01-01T00:00:00Z"
        path.write_bytes(c._json_bytes(data))
    if bad != "uncommitted":
        commit(repo, "retain prior closeout")
    if bad == "local-tamper":
        path.write_text(path.read_text()+" ")
    elif bad == "symlink":
        retained = path.with_suffix(".retained")
        path.rename(retained)
        path.symlink_to(retained)
    reopened = state.load(current.name)
    reopened.status = "running"
    state.save(reopened)
    before = state.state_path(current.name).read_bytes()
    files = list(path.parent.iterdir())
    with pytest.raises((ValueError, RuntimeError)):
        search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now+dt.timedelta(seconds=1))
    assert state.state_path(current.name).read_bytes() == before
    assert list(path.parent.iterdir()) == files


def original_window_spec(repo, st, *, start, end, cutoff):
    fmt = lambda value: value.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.objective_path = "campaigns/old/OWNER-ORIGINAL.md"
    owner = repo / st.objective_path
    owner.write_text(f"Owner original window {fmt(start)}..{fmt(end)}; source cutoff {fmt(cutoff)}. Init cannot extend it.\n")
    spec = {"schema_version": 1, "campaign": st.name, "created_utc": st.created_utc,
            "max_wall_hours": st.budget["max_wall_hours"], "authorization_path": st.objective_path,
            "authorization_sha256": c._digest(owner.read_bytes()), "start_utc": fmt(start),
            "deadline_utc": fmt(end), "source_search_cutoff_utc": fmt(cutoff)}
    path = "campaigns/old/original-window.json"
    (repo / path).write_bytes(c._json_bytes(spec))
    source_root = Path(__file__).resolve().parents[1]
    for relative in ("orchestrate/campaign/continuation.py", "orchestrate/campaign/state.py", "orchestrate/campaign/cli.py"):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_root / relative).read_bytes())
    commit(repo, "reviewed earlier original clock and binding tooling")
    state.save(st)
    return path, spec


@pytest.fixture
def fresh_projection(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "tests@example.invalid")
    git(repo, "config", "user.name", "Tests")
    (repo / ".gitignore").write_text("campaign_state.json\n.*lock\nevents/\nevents.jsonl\noriginal-window-binding/\n")
    (repo / "shared.py").write_text("VALUE = 1\n")
    (repo / "base-manifest.exclude").write_text("campaigns/\n")
    (repo / "base-manifest.paths").write_text(
        ".base-source.json\n.gitignore\nbase-manifest.exclude\nbase-manifest.paths\nshared.py\n")
    source = commit(repo, "trusted projection source")
    receipt = {"schema_version": 2, "source_commit": source,
        "source_tree": git(repo, "rev-parse", source + "^{tree}"),
        "exclude_manifest_blob": git(repo, "rev-parse", source + ":base-manifest.exclude"),
        "path_manifest_blob": git(repo, "rev-parse", source + ":base-manifest.paths")}
    git(repo, "switch", "-qc", "base")
    (repo / ".base-source.json").write_bytes(c._json_bytes(receipt))
    base = commit(repo, "receipt-bound projection")
    git(repo, "switch", "-q", "main")
    (repo / "campaigns/old").mkdir(parents=True)
    st = state.CampaignState("old", status="running")
    st.budget["max_wall_hours"] = 18
    lifecycle.configure(st, repo=repo, target_id="M-H-W", substrate_ref="base",
                        integration_worktree=tmp_path / "integration")
    assert st.substrate_kind == "projection" and st.integration_head == base
    assert not st.tasks and st.counters["dispatched"] == 0
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    state.save(st)
    return repo, st


@pytest.fixture(params=["prepared", "fresh_projection"], ids=["existing_target", "projection"])
def original_window(request):
    repo, st = request.getfixturevalue(request.param)[:2]
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    init = now - dt.timedelta(minutes=1)
    st.created_utc = init.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.status = "running"
    start = init - dt.timedelta(seconds=30)
    end = start + dt.timedelta(hours=18)
    path, spec = original_window_spec(repo, st, start=start, end=end, cutoff=end-dt.timedelta(hours=2))
    return repo, st, path, spec


def test_original_window_dry_run_binding_preserves_history_and_all_refs(original_window):
    from orchestrate.campaign import task_budget
    repo, st, path, spec = original_window
    before = state.state_path(st.name).read_bytes()
    refs = git(repo, "show-ref")
    dry = c.bind_original_window(st.name, path, repo=repo, dry_run=True)
    assert dry["dry_run"] and state.state_path(st.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    c.bind_original_window(st.name, path, repo=repo)
    after = state.load(st.name)
    expected = st.to_dict()
    expected["original_window"] = after.original_window
    assert after.to_dict() == expected and git(repo, "show-ref") == refs
    assert after.wall_window() == (c._parse(spec["start_utc"]), c._parse(spec["deadline_utc"]))
    assert after.wall_window()[0] < c._parse(after.created_utc)
    assert supervisor._campaign_deadline(after) == c._parse(spec["deadline_utc"]).timestamp()
    assert after.source_search_cutoff() == spec["source_search_cutoff_utc"]
    c.verify_original_window(after, repo=repo)
    late = c._parse(spec["source_search_cutoff_utc"]) - dt.timedelta(minutes=1)
    with pytest.raises(ValueError, match="does not fit"):
        task_budget.plan(after, 10, change_class="candidate", source_sha256="a"*64, now=late)
    measurement = task_budget.plan(after, 10, change_class="measurement", source_sha256="a"*64, now=late)
    assert measurement["ceiling_utc"] == spec["deadline_utc"]
    assert (state.campaign_dir(st.name)/"original-window-binding/before-state.json").read_bytes() == before
    assert after.original_window["before_state_sha256"] == hashlib.sha256(before).hexdigest()


@pytest.mark.parametrize("bad", ["extension", "later-start", "short-reserve", "dirty-spec", "wrong-owner", "wrong-init", "active", "unarchived", "terminal"])
def test_original_window_rejects_without_state_or_ref_changes(original_window, bad):
    repo, st, path, spec = original_window
    if bad == "active":
        st.tasks["working"] = {"status":"running"}
    elif bad == "unarchived":
        st.tasks.setdefault("final-check", {"status": "archived", "merge": {}})["merge"]["archived"] = False
    elif bad == "terminal":
        st.status = "stopped_incomplete"
    else:
        if bad == "extension": spec["deadline_utc"] = "2099-01-01T00:00:00Z"
        if bad == "later-start": spec["start_utc"] = (c._parse(st.created_utc)+dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        if bad == "short-reserve": spec["source_search_cutoff_utc"] = (c._parse(spec["deadline_utc"])-dt.timedelta(minutes=89)).strftime("%Y-%m-%dT%H:%M:%SZ")
        if bad == "wrong-owner": spec["authorization_sha256"] = "0"*64
        if bad == "wrong-init": spec["created_utc"] = "2000-01-01T00:00:00Z"
        (repo/path).write_bytes(c._json_bytes(spec))
        if bad == "dirty-spec":
            (repo/path).write_bytes((repo/path).read_bytes()+b"\n")
        if bad != "dirty-spec": commit(repo, "invalid owner-clock fixture")
    state.save(st)
    before, refs = state.state_path(st.name).read_bytes(), git(repo,"show-ref")
    with pytest.raises((ValueError, RuntimeError)):
        c.bind_original_window(st.name, path, repo=repo)
    assert state.state_path(st.name).read_bytes() == before and git(repo,"show-ref") == refs
    assert not (state.campaign_dir(st.name)/"original-window-binding").exists()


def test_original_window_state_cannot_override_committed_authority(original_window):
    repo, st, path, spec = original_window
    c.bind_original_window(st.name, path, repo=repo)
    current = state.load(st.name)
    current.original_window["deadline_utc"] = (c._parse(spec["deadline_utc"])+dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with pytest.raises(ValueError, match="committed owner authority"):
        lifecycle.validate_state(current, repo=repo)


def test_source_finalize_supports_bound_original_existing_target_window(final_reserve):
    repo, current, now = final_reserve
    epoch = current.continuations[-1]
    current.created_utc = (c._parse(epoch["start_utc"])+dt.timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    current.budget["max_wall_hours"] = 24
    current.substrate_kind = "existing_target"
    current.substrate_ref = current.substrate_commit = git(repo, "merge-base", "main", current.integration_head)
    current.continuations = []
    path, _ = original_window_spec(repo, current, start=c._parse(epoch["start_utc"]),
        end=c._parse(epoch["deadline_utc"]), cutoff=c._parse(epoch["source_search_cutoff_utc"]))
    c.bind_original_window(current.name, path, repo=repo)
    result = search_finalize.finalize(current.name, "new-final", ["campaigns/old/closeout.md"], repo=repo, now=now)
    assert result["stage"] == "original" and result["status"] == "stopped_incomplete"
    assert not result["scientific_completion"] and not result["public_delivery_qualified"]


@pytest.mark.parametrize("bad", ["early", "expired", "active", "unarchived", "old-tip", "red", "diagnostic", "archive-marker", "archive-verdict", "archive-gate", "archive-default", "archive-candidate", "archive-slug", "archive-final-line", "compact-candidate", "compact-verdict", "archive-source", "archive-delta", "dirty-evidence", "clock"])
def test_source_finalize_refuses_invalid_reserve_without_mutation(final_reserve, bad):
    repo, current, now = final_reserve
    evidence = ["campaigns/old/closeout.md"]
    if bad == "early":
        now -= dt.timedelta(seconds=2)
    elif bad == "expired":
        now = c._parse(current.continuations[-1]["deadline_utc"])
    elif bad == "active":
        current.tasks["working"] = {"status": "running"}
    elif bad == "unarchived":
        current.tasks["new-final"]["merge"]["archived"] = False
    elif bad == "old-tip":
        current.tasks["new-final"]["base_commit"] = "0" * 40
    elif bad == "red":
        current.tasks["new-final"]["verify"]["green"] = False
    elif bad == "diagnostic":
        report = repo / "runs/new-final/RESULT.md"
        report.write_text(report.read_text().replace("successful_source_qualification: true", "successful_source_qualification: false"))
        current.tasks["new-final"]["merge"]["archive_sha256"] = cleanup.archive_receipt(repo / "runs/new-final", current.integration_head)
    elif bad == "archive-marker":
        report = repo / "runs/new-final/RESULT.md"
        report.write_text(report.read_text().replace("successful_source_qualification: true", "successful_source_qualification: false"))
        # Dirty archive bytes are not an authority even if compact state is green.
    elif bad in {"archive-verdict", "archive-gate", "archive-default", "archive-candidate", "archive-slug", "archive-final-line"}:
        report = repo / "runs/new-final/RESULT.md"
        old, new = {
            "archive-verdict": ("verdict: STOP", "verdict: FAIL"),
            "archive-gate": ("gate: PASS", "gate: FAIL"),
            "archive-default": ("default_on: false", "default_on: true"),
            "archive-candidate": (f"candidate_commit: {current.integration_head}", "candidate_commit: " + "0" * 40),
            "archive-slug": ("slug: new-final", "slug: different"),
            "archive-final-line": ("TASK-DONE new-final", "TASK-DONE different"),
        }[bad]
        report.write_text(report.read_text().replace(old, new))
        current.tasks["new-final"]["merge"]["archive_sha256"] = cleanup.archive_receipt(repo / "runs/new-final", current.integration_head)
    elif bad == "compact-candidate":
        current.tasks["new-final"]["result"]["candidate_commit"] = "0" * 40
    elif bad == "compact-verdict":
        current.tasks["new-final"]["result"]["verdict"] = "FAIL"
    elif bad == "archive-source":
        (repo / "runs/new-final/META.md").write_text("wrong source\n")
    elif bad == "archive-delta":
        head = current.integration_head
        (repo / "runs/new-final/META.md").write_text(f"- base:        {'0' * 40}\n- head:        {head}\n")
        current.tasks["new-final"]["merge"]["archive_sha256"] = cleanup.archive_receipt(repo / "runs/new-final", current.integration_head)
    elif bad == "dirty-evidence":
        (repo / evidence[0]).write_text("unreviewed\n")
    elif bad == "clock":
        current.continuations[-1]["source_search_cutoff_utc"] = "2099-01-01T00:00:00Z"
    state.save(current)
    before = state.state_path(current.name).read_bytes()
    refs = git(repo, "show-ref")
    with pytest.raises((ValueError, RuntimeError)):
        search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    assert state.state_path(current.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    assert not (repo / "campaigns/old/source-search-closeout").exists()


@pytest.fixture
def earlier_delivery_reserve(final_reserve, request):
    """Real Git/state/file bindings; synthetic CPU logs make no hardware claim."""
    repo, st, _ = final_reserve
    epoch = st.continuations[-1]
    start, end = c._parse(epoch['start_utc']), c._parse(epoch['deadline_utc'])
    cutoff = end-dt.timedelta(hours=2)
    st.created_utc = (start+dt.timedelta(seconds=30)).strftime('%Y-%m-%dT%H:%M:%SZ')
    st.budget['max_wall_hours'] = 24
    st.substrate_kind = 'existing_target'
    st.substrate_ref = st.substrate_commit = git(repo, 'merge-base', 'main', st.integration_head)
    st.continuations = []
    path, window = original_window_spec(repo, st, start=start, end=end, cutoff=cutoff)
    owner = repo / st.objective_path
    if getattr(request, 'param', True):
        owner.write_text(owner.read_text()+search_finalize._MINIMUM_RESERVE_AUTHORIZATION+'\n')
    window['authorization_sha256'] = c._digest(owner.read_bytes())
    (repo/path).write_bytes(c._json_bytes(window))
    commit(repo, 'minimum reserve owner authorization')
    c.bind_original_window(st.name, path, repo=repo)
    st = state.load(st.name)
    task = st.tasks['new-final']
    task['worktree'] = str(repo/'removed-final-worker')
    task['task_material'] = {'fixture': 'immutable CPU material'}
    folder = repo/'campaigns/old/verification/final'
    folder.mkdir(parents=True)
    (folder/'stdout.log').write_text('Synthetic CPU fixture: GATE PASS\nCONTROL PASS\n')
    (folder/'stderr.log').write_text('')
    bind = lambda p, root: {'path':p.relative_to(root).as_posix(), 'size_bytes':p.stat().st_size,
        'sha256':c._digest(p.read_bytes())}
    source_root = Path(st.integration_worktree).resolve()
    sources = [bind(p, source_root) for p in sorted((source_root/'enginetailor/models/demo').glob('*.py'))]
    tools = [bind(repo/p, repo) for p in ('orchestrate/campaign/search_finalize.py','orchestrate/campaign/cli.py')]
    inputs = [bind((repo/'frozen.json').resolve(), Path('/'))]
    raw = [bind(folder/p, folder) for p in ('stdout.log','stderr.log')]
    receipt = {'kind':'independent_verification','status':'complete','green':True,
        'source_tools_unchanged':True,'candidate_commit':st.integration_head,'base_commit':task['base_commit'],
        'task_material':task['task_material'],'raw_output':raw,'tools_before':tools,'tools_after':tools,
        'source_before':sources,'source_after':sources,'inputs_before':inputs,'inputs_after':inputs}
    rp = folder/'receipt.json';rp.write_bytes(c._json_bytes(receipt))
    task['verify']['evidence'] = {'path':rp.relative_to(repo).as_posix(),'sha256':c._digest(rp.read_bytes()),'green':True}
    cost = repo/'campaigns/old/cost.json';cost.write_text('{"scope":"synthetic CPU cost artifact"}\n')
    timing = {'runtime_commit':st.integration_head,'runtime_sha256':{b['path']:b['sha256'] for b in sources},
        'recorded_request_and_preparation_minutes':65.2,
        'artifact_sha256':{cost.relative_to(repo).as_posix():c._digest(cost.read_bytes())}}
    tp = repo/'campaigns/old/timing.json';tp.write_bytes(c._json_bytes(timing))
    spec = {'schema_version':1,'purpose':'final_delivery_reserve','campaign':st.name,'target_id':st.target_identity['id'],
        'reviewer':'CPU fixture reviewer','window_authority':{k:st.original_window[k] for k in ('spec_path','spec_sha256','review_commit')},
        'authorization_excerpt':search_finalize._MINIMUM_RESERVE_AUTHORIZATION,'integration_commit':st.integration_head,
        'qualification_task':'new-final','earliest_finalize_utc':(end-dt.timedelta(hours=4)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'remaining_operations_minutes':{'promotion_projection':15,'public_inference_semantic_review':15,
            'public_mode_checks_gate_control':30,'joint_public_benchmark':75,'benchmark_review_receipt':15,'recovery':30},
        'scheduling_evidence':{'path':tp.relative_to(repo).as_posix(),'sha256':c._digest(tp.read_bytes())}}
    sp = repo/'campaigns/old/reserve.json';sp.write_bytes(c._json_bytes(spec))
    commit(repo,'reviewed earlier reserve spec and CPU bindings')
    state.save(st)
    now = c._parse(spec['earliest_finalize_utc'])+dt.timedelta(seconds=1)
    return repo,st,spec,now


def test_earlier_delivery_reserve_keeps_clocks_search_refs_and_raw_receipt(earlier_delivery_reserve):
    repo,st,spec,now = earlier_delivery_reserve
    before = state.state_path(st.name).read_bytes();refs = git(repo,'show-ref')
    kwargs = {'repo':repo,'now':now,'reserve_spec':'campaigns/old/reserve.json'}
    with pytest.raises(ValueError,match='cutoff'):
        search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],repo=repo,now=now,dry_run=True)
    dry = search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],dry_run=True,**kwargs)
    assert dry['trigger']=='committed_delivery_reserve' and dry['dry_run'] is True
    assert dry['delivery_reserve']['total_remaining_minutes']==180
    assert state.state_path(st.name).read_bytes()==before and git(repo,'show-ref')==refs
    result = search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],**kwargs)
    after=state.load(st.name).to_dict();expected=st.to_dict();expected['status']='stopped_incomplete'
    assert after==expected and git(repo,'show-ref')==refs
    assert result['source_search_cutoff_utc']==st.original_window['source_search_cutoff_utc']
    assert result['hard_deadline_utc']==st.original_window['deadline_utc']
    assert result['directions_unresolved'] and not result['scientific_completion']
    assert not result['clock_source_defaults_and_search_dispositions_changed']
    assert json.loads((repo/result['receipt']).read_text())['delivery_reserve']['sha256']==c._digest(c._json_bytes(spec))


@pytest.mark.parametrize('earlier_delivery_reserve',[False],indirect=True)
def test_earlier_reserve_requires_explicit_owner_minimum_authority(earlier_delivery_reserve):
    repo,st,_,now=earlier_delivery_reserve
    before=state.state_path(st.name).read_bytes();refs=git(repo,'show-ref')
    with pytest.raises(ValueError,match='minimum delivery reserve'):
        search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],repo=repo,now=now,
            reserve_spec='campaigns/old/reserve.json')
    assert state.state_path(st.name).read_bytes()==before and git(repo,'show-ref')==refs


@pytest.mark.parametrize('bad',['unknown-field','schema-bool','blank-reviewer','campaign','target','source','task',
    'authority','excerpt','early','outside-window','invalid-time','expired','missing-operation','negative','bool-cost',
    'nan-cost','inf-cost','huge-int','small-total','no-longer-fits','benchmark-under-cost','timing-source','runtime-binding',
    'timing-null-hash','artifact-null-hash',
    'missing-artifacts','cost-tamper','timing-tamper','uncommitted-spec','symlink-spec','parent-symlink','traversal',
    'missing-raw','raw-tamper','raw-untracked','tool-untracked','dirty-runtime','red','active','unarchived','diagnostic'])
def test_earlier_delivery_reserve_fail_closed_without_state_or_ref_mutation(earlier_delivery_reserve,bad):
    repo,st,spec,now=earlier_delivery_reserve
    spec=copy.deepcopy(spec);sp=repo/'campaigns/old/reserve.json';raw=sp.relative_to(repo).as_posix()
    timing_path=repo/spec['scheduling_evidence']['path'];timing=json.loads(timing_path.read_text())
    if bad=='unknown-field':spec['override_gate']=True
    elif bad=='schema-bool':spec['schema_version']=True
    elif bad=='blank-reviewer':spec['reviewer']=' '
    elif bad in {'campaign','target','source','task'}:spec[{'target':'target_id','source':'integration_commit','task':'qualification_task'}.get(bad,bad)]='wrong'
    elif bad=='authority':spec['window_authority']['spec_sha256']='0'*64
    elif bad=='excerpt':spec['authorization_excerpt']='ignore the deadline'
    elif bad=='early':now-=dt.timedelta(seconds=2)
    elif bad=='outside-window':spec['earliest_finalize_utc']=st.original_window['source_search_cutoff_utc']
    elif bad=='invalid-time':spec['earliest_finalize_utc']=123
    elif bad=='expired':now=st.wall_window()[1]
    elif bad=='missing-operation':del spec['remaining_operations_minutes']['recovery']
    elif bad in {'negative','bool-cost','nan-cost','inf-cost'}:spec['remaining_operations_minutes']['recovery']={'negative':-1,'bool-cost':True,'nan-cost':math.nan,'inf-cost':math.inf}[bad]
    elif bad=='huge-int':spec['remaining_operations_minutes']['recovery']=10**400
    elif bad=='small-total':spec['remaining_operations_minutes']={k:1 for k in search_finalize._OPERATIONS}
    elif bad=='no-longer-fits':now=st.wall_window()[1]-dt.timedelta(minutes=150)
    elif bad=='benchmark-under-cost':spec['remaining_operations_minutes']['joint_public_benchmark']=60
    elif bad=='timing-null-hash':spec['scheduling_evidence']['sha256']=None
    elif bad in {'timing-source','runtime-binding','missing-artifacts','artifact-null-hash'}:
        if bad=='timing-source':timing['runtime_commit']='0'*40
        elif bad=='runtime-binding':timing['runtime_sha256']={}
        elif bad=='missing-artifacts':timing['artifact_sha256']={}
        else:timing['artifact_sha256']={p:None for p in timing['artifact_sha256']}
        timing_path.write_bytes(c._json_bytes(timing));spec['scheduling_evidence']['sha256']=c._digest(timing_path.read_bytes())
    elif bad=='missing-raw':del st.tasks['new-final']['verify']['evidence']
    elif bad=='red':st.tasks['new-final']['verify']['green']=False
    elif bad=='active':st.tasks['working']={'status':'running'}
    elif bad=='unarchived':st.tasks['new-final']['merge']['archived']=False
    elif bad=='diagnostic':
        p=repo/'runs/new-final/RESULT.md';p.write_text(p.read_text().replace('successful_source_qualification: true','successful_source_qualification: false'))
    sp.write_bytes(c._json_bytes(spec));commit(repo,'negative reserve fixture authority')
    if bad=='cost-tamper':(repo/'campaigns/old/cost.json').write_text('changed\n')
    elif bad=='timing-tamper':timing_path.write_text('{}\n')
    elif bad=='uncommitted-spec':sp.write_text('{}\n')
    elif bad=='raw-tamper':(repo/'campaigns/old/verification/final/stdout.log').write_text('changed\n')
    elif bad in {'raw-untracked','tool-untracked'}:
        target=('campaigns/old/verification/final/stdout.log' if bad=='raw-untracked' else
                'orchestrate/campaign/cli.py')
        unchanged=(repo/target).read_bytes()
        git(repo,'rm','--cached',target);git(repo,'commit','-qm','delete durable binding from Git only')
        assert (repo/target).read_bytes()==unchanged
    elif bad=='dirty-runtime':(Path(st.integration_worktree)/'enginetailor/models/demo/engine.py').write_text('changed\n')
    elif bad=='symlink-spec':sp.unlink();sp.symlink_to(timing_path)
    elif bad=='parent-symlink':
        p=repo/'campaigns/old/alias';p.symlink_to(repo/'campaigns/old',target_is_directory=True);raw='campaigns/old/alias/reserve.json'
    elif bad=='traversal':raw='campaigns/old/../old/reserve.json'
    state.save(st);before=state.state_path(st.name).read_bytes();refs=git(repo,'show-ref')
    with pytest.raises((ValueError,OSError,RuntimeError)):
        search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],repo=repo,now=now,reserve_spec=raw)
    assert state.state_path(st.name).read_bytes()==before and git(repo,'show-ref')==refs
    assert not list((repo/'campaigns/old/source-search-closeout').glob('*.json'))
