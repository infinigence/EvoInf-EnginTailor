"""One entry point for a governed EngineTailor campaign.

The target file supplies the fixed inputs; the existing campaign CLI, manager,
supervisor, and verifier remain the owners of planning and acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from orchestrate.campaign.agent_profile import EFFORTS, MODEL_RE, load_profile


REPO = Path(__file__).resolve().parents[1]
TERMINAL = {"complete", "complete_with_skips", "stopped_incomplete", "escalated", "done"}
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
DESKTOP_CODEX = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex")


class ReproductionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Target:
    name: str
    target_id: str
    objective: Path
    environment_lock: Path
    repo_id: str
    revision: str
    device_name: str
    memory_bytes: int
    workload: dict[str, int]
    accelerator: str
    gpu_index: int
    lock: str
    budget: dict[str, int | float]
    config_sha256: str
    experiment: dict | None = None
    checkpoint_manifest: str = ""
    bootstrap_receipt: Path | None = None
    config_path: Path | None = None


def _inside_repo(raw: str) -> Path:
    root = REPO.resolve()
    path = (root / raw).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ReproductionError(f"path must stay inside repository: {raw}")
    return path


def load_target(path: Path) -> Target:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReproductionError(f"cannot read target config {path}: {exc}") from exc
    if isinstance(data, dict) and data.get("schema_version") == 2:
        from orchestrate.experiment_target import load
        return replace(load(data, root=REPO, target_type=Target, error=ReproductionError), config_path=path.resolve())
    if not isinstance(data, dict) or set(data) != {
        "schema_version", "name", "target_id", "objective", "environment_lock",
        "model", "hardware", "workload", "accelerator", "budget"
    } or data["schema_version"] != 1:
        raise ReproductionError("target config must use the exact schema_version=1 fields")
    name, target_id = data["name"], data["target_id"]
    if not all(isinstance(x, str) and NAME_RE.fullmatch(x) and ".." not in x for x in (name, target_id)):
        raise ReproductionError("name and target_id must be safe nonempty slugs")
    model, hardware, workload, accelerator, budget = (
        data["model"], data["hardware"], data["workload"],
        data["accelerator"], data["budget"]
    )
    if not isinstance(model, dict) or set(model) != {"repo_id", "revision"}:
        raise ReproductionError("model must contain repo_id and pinned revision")
    if not isinstance(model["repo_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["repo_id"]):
        raise ReproductionError("model.repo_id must be an owner/repository identifier")
    if not isinstance(model["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
        raise ReproductionError("model.revision must be a full 40-hex commit")
    if not isinstance(hardware, dict) or set(hardware) != {"device_name", "memory_bytes"}:
        raise ReproductionError("hardware must contain device_name and memory_bytes")
    if not isinstance(hardware["device_name"], str) or not hardware["device_name"]:
        raise ReproductionError("hardware.device_name must be nonempty")
    if type(hardware["memory_bytes"]) is not int or hardware["memory_bytes"] < 1:
        raise ReproductionError("hardware.memory_bytes must be positive")
    if not isinstance(workload, dict) or set(workload) != {
        "batch", "prompt_tokens", "steps", "max_context"
    }:
        raise ReproductionError("workload must pin batch, prompt_tokens, steps, and max_context")
    if any(type(value) is not int or value < 1 for value in workload.values()):
        raise ReproductionError("workload values must be positive integers")
    if workload["batch"] != 1 or workload["max_context"] < workload["prompt_tokens"] + workload["steps"]:
        raise ReproductionError("Qwen Metal workload requires batch one and sufficient context")
    if not isinstance(accelerator, dict) or set(accelerator) != {"kind", "index", "lock"}:
        raise ReproductionError("accelerator must contain kind, index, and lock")
    if accelerator["kind"] != "metal":
        raise ReproductionError("this public reproduction target currently requires Metal")
    if type(accelerator["index"]) is not int or accelerator["index"] < 0:
        raise ReproductionError("accelerator.index must be a nonnegative integer")
    lock = accelerator["lock"]
    if not isinstance(lock, str) or not Path(lock).expanduser().is_absolute() or "\n" in lock:
        raise ReproductionError("accelerator.lock must be an absolute path")
    lock = str(Path(lock).expanduser())
    required_budget = {"max_tasks", "max_wall_hours", "max_parallel_workers"}
    if not isinstance(budget, dict) or set(budget) not in (required_budget, required_budget | {"worker_timeout_hours"}):
        raise ReproductionError("budget must contain max_tasks, max_wall_hours, max_parallel_workers")
    if "worker_timeout_hours" in budget:
        import math
        timeout = budget["worker_timeout_hours"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ReproductionError("worker_timeout_hours must be finite and positive")
    if any(type(budget[k]) is not int or budget[k] < 1 for k in ("max_tasks", "max_parallel_workers")):
        raise ReproductionError("task and worker budgets must be positive integers")
    if type(budget["max_wall_hours"]) not in (int, float) or budget["max_wall_hours"] <= 0:
        raise ReproductionError("max_wall_hours must be positive")
    if budget["max_parallel_workers"] > budget["max_tasks"]:
        raise ReproductionError("max_parallel_workers cannot exceed max_tasks")
    if not isinstance(data["objective"], str):
        raise ReproductionError("objective must be a repository-relative path")
    objective = _inside_repo(data["objective"])
    if not objective.is_file():
        raise ReproductionError(f"objective not found: {objective}")
    if not isinstance(data["environment_lock"], str):
        raise ReproductionError("environment_lock must be a repository-relative path")
    environment_lock = _inside_repo(data["environment_lock"])
    if not environment_lock.is_file():
        raise ReproductionError(f"environment lock not found: {environment_lock}")
    config_sha256 = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return Target(name, target_id, objective, environment_lock, model["repo_id"], model["revision"],
                  hardware["device_name"], hardware["memory_bytes"],
                  workload, accelerator["kind"], accelerator["index"], lock,
                  budget, config_sha256)


def _run(argv: list[str], *, env: dict[str, str] | None = None, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(argv), flush=True)
    result = subprocess.run(argv, cwd=REPO, env=env, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        raise ReproductionError(f"command failed ({result.returncode}): {argv[0]} {detail}")
    return result


def _venv_python() -> Path:
    raw = os.environ.get("ENGINETAILOR_VENV", "")
    if not raw:
        raise ReproductionError("set ENGINETAILOR_VENV to the prepared, pinned Python environment")
    python = Path(raw).expanduser().resolve() / "bin/python"
    if not python.is_file():
        raise ReproductionError(f"ENGINETAILOR_VENV has no bin/python: {raw}")
    return python


def hardware_mismatch(target: Target, observed_name: object, observed_memory: object) -> ReproductionError:
    """One actionable line naming every file in the target directory that pins this device."""
    expected = {"device_name": target.device_name, "memory_bytes": target.memory_bytes}
    pins = []
    for path in sorted(target.objective.parent.glob("*.json")):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("hardware") == expected:
                pins.append(str(path.relative_to(REPO)))
        except (OSError, ValueError, AttributeError):
            continue
    where = ", ".join(pins) or "your launch configuration"
    observed = json.dumps({"device_name": observed_name, "memory_bytes": observed_memory})
    return ReproductionError(
        f"hardware mismatch: the target pins {json.dumps(expected)} but this machine reports {observed}. "
        f"To run here, set \"hardware\": {observed} in {where}, then commit."
    )


def _source_blockers() -> list[str]:
    """Source-state conditions a real launch refuses, each with its fix."""
    blockers = []
    branch = _run(["git", "branch", "--show-current"], capture=True).stdout.strip()
    if branch != "main":
        blockers.append(f"campaign launch must run from the main checkout, found {branch or 'a detached HEAD'}; "
                        "merge your change into main and run from there")
    if _run(["git", "status", "--porcelain", "--untracked-files=normal", "--", ".",
             ":(exclude)campaigns", ":(exclude)runs"], capture=True).stdout.strip():
        blockers.append("commit reviewed source before starting a reproducible campaign; "
                        "`git status` lists the uncommitted files")
    return blockers


def _launch_warnings(agent: str = "codex") -> list[str]:
    """What --check cannot fail on but the real launch will refuse."""
    warnings = _source_blockers()
    if agent == "codex":
        try:
            _codex_binary()
        except ReproductionError as exc:
            warnings.append(f"{exc}; install the Codex CLI (https://github.com/openai/codex) and sign in")
    elif shutil.which(agent) is None:
        warnings.append(f"{agent} CLI not found on PATH; install and sign in before launching with --agent {agent}")
    return warnings


def preflight(target: Target, *, require_main: bool) -> Path:
    python = _venv_python()
    for command in ("git", "tmux"):
        if shutil.which(command) is None:
            raise ReproductionError(f"required command missing: {command}")
    philosophy = REPO / "docs" / "PHILOSOPHY.md"
    if not philosophy.is_file():
        philosophy = REPO / "PHILOSOPHY.md"  # older release checkouts
    if not (REPO / "AGENTS.md").is_file() or not philosophy.is_file():
        raise ReproductionError("repository agent contract is missing")
    if require_main and (blockers := _source_blockers()):
        raise ReproductionError(blockers[0])
    if target.experiment:
        from orchestrate.experiment_target import adapter, check_packages, environment
        environment(target)
        check_packages(target, python, _run)
        _run([str(python), "-c", "import sys; assert sys.version.split()[0].startswith(sys.argv[1]+'.') or sys.version.split()[0]==sys.argv[1]", target.experiment["python"]], capture=True)
        adapter(target).preflight(target, python, _run)
        _run([str(python), "-c", "from orchestrate.semantic_compare import configure_target,read_suite; "
              "from pathlib import Path; import sys; configure_target(sys.argv[1],Path(sys.argv[2])); read_suite()",
              adapter(target).semantic_runtime(target), str(REPO / target.experiment["semantic"]["suite"])], capture=True)
    else:
        from orchestrate.experiment_adapters.mlx_qwen3 import preflight as mlx_preflight
        mlx_preflight(target, python, _run)
    print(f"preflight PASS: {target.name} on {target.accelerator}, venv={python.parent.parent}")
    return python


def resolve_model(target: Target, python: Path, *, offline: bool) -> Path:
    if target.experiment:
        from orchestrate.experiment_target import adapter
        return adapter(target).resolve_model(target, python, offline, _run)
    explicit = os.environ.get("ENGINETAILOR_MODEL_DIR")
    local = Path.home() / "Downloads/huggingface/hub" / ("models--" + target.repo_id.replace("/", "--")) / "snapshots" / target.revision
    if explicit or local.is_dir():
        env = dict(os.environ, ENGINETAILOR_MODEL_DIR=explicit or str(local))
        script = ("from enginetailor.models.mlx.snapshot import resolve_snapshot; "
                  f"print(resolve_snapshot({target.repo_id!r}, {target.revision!r}).path)")
        result = _run([str(python), "-c", script], env=env, capture=True)
        return Path(result.stdout.strip().splitlines()[-1]).resolve()
    script = (
        "from huggingface_hub import snapshot_download; "
        "print(snapshot_download(repo_id=" + repr(target.repo_id) + ", revision=" + repr(target.revision) +
        ", local_files_only=" + repr(offline) + "))"
    )
    result = _run([str(python), "-c", script], capture=True)
    path = Path(result.stdout.strip().splitlines()[-1]).resolve()
    if not (path / "config.json").is_file():
        raise ReproductionError(f"model snapshot lacks config.json: {path}")
    print(f"model snapshot: {path}")
    return path


def _state_path(target: Target) -> Path:
    return REPO / "campaigns" / target.name / "campaign_state.json"


def _receipt_path(target: Target) -> Path:
    return _state_path(target).parent / "reproduction-source.json"


def _receipt(target: Target) -> dict[str, str]:
    result = {
        "config_sha256": target.config_sha256,
        "objective_sha256": hashlib.sha256(target.objective.read_bytes()).hexdigest(),
        "environment_sha256": hashlib.sha256(target.environment_lock.read_bytes()).hexdigest(),
        "model_repo": target.repo_id,
        "model_revision": target.revision,
    }
    if target.experiment:
        from orchestrate.experiment_target import adapter
        for key, path in {"suite": REPO / target.experiment["semantic"]["suite"],
                          "intake": REPO / target.experiment["intake"],
                          "adapter": Path(adapter(target).__file__)}.items():
            result[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if target.bootstrap_receipt is not None:
        result["bootstrap_receipt_sha256"] = hashlib.sha256(target.bootstrap_receipt.read_bytes()).hexdigest()
    return result


def _write_receipt(target: Target) -> None:
    path = _receipt_path(target)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(_receipt(target), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _load_state(target: Target) -> dict:
    try:
        data = json.loads(_state_path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReproductionError(f"cannot read campaign state: {exc}") from exc
    identity = data.get("target_identity", {})
    if data.get("name") != target.name or identity.get("id") != target.target_id:
        raise ReproductionError("existing campaign state has a different target identity")
    return data


def _verify_state_contract(target: Target, state: dict) -> None:
    copied = _state_path(target).parent / "OBJECTIVE.md"
    if not copied.is_file() or copied.read_bytes() != target.objective.read_bytes():
        raise ReproductionError("campaign objective copy differs from the reviewed objective")
    if any(state.get("budget", {}).get(key) != value for key, value in target.budget.items()):
        raise ReproductionError("campaign budget differs from the reviewed target config")


def _bootstrap_source(target: Target, state: dict, *, adopting: bool = False) -> str:
    """Admit an explicitly reviewed initial implementation without relabeling base.

    The review and its evidence must already be committed on trusted main. This
    is a source-bound bringup attestation, never an optimization acceptance gate.
    A worker cannot switch its frozen reference by supplying an arbitrary SHA.
    """
    if target.bootstrap_receipt is None:
        return state.get("substrate_commit", "")
    if not target.experiment or target.experiment["source"]["kind"] != "base":
        raise ReproductionError("bootstrap receipt requires an experiment descended from base")

    def trusted_bytes(path: Path) -> bytes:
        path = path.resolve()
        if not path.is_relative_to(REPO.resolve()) or not path.is_file():
            raise ReproductionError("bootstrap review and evidence must be repository files")
        rel = path.relative_to(REPO.resolve()).as_posix()
        blob = subprocess.run(["git", "show", f"main:{rel}"], cwd=REPO, capture_output=True)
        if blob.returncode or blob.stdout != path.read_bytes():
            raise ReproductionError(f"bootstrap review/evidence differs from committed main: {rel}")
        return blob.stdout

    try:
        review = json.loads(trusted_bytes(target.bootstrap_receipt))
    except (OSError, ValueError) as exc:
        raise ReproductionError(f"cannot read bootstrap receipt: {exc}") from exc
    fields = {"schema_version", "status", "kind", "campaign", "target_id",
              "substrate_commit", "baseline_commit", "config_sha256", "reviewer", "evidence"}
    if (not isinstance(review, dict) or set(review) != fields
            or review["schema_version"] != 1 or review["status"] != "reviewed"
            or review["kind"] != "unoptimized_reference_bootstrap"
            or review["campaign"] != target.name or review["target_id"] != target.target_id
            or review["config_sha256"] != target.config_sha256
            or not isinstance(review["reviewer"], str) or not review["reviewer"].strip()
            or any(not isinstance(review[k], str) or not re.fullmatch(r"[0-9a-f]{40}", review[k])
                   for k in ("substrate_commit", "baseline_commit"))):
        raise ReproductionError("invalid or mismatched reviewed bootstrap receipt")
    if review["substrate_commit"] != state.get("substrate_commit") or state.get("substrate_kind") != "projection":
        raise ReproductionError("bootstrap must preserve the campaign's original projected base")
    evidence = review["evidence"]
    if not isinstance(evidence, list) or not evidence:
        raise ReproductionError("bootstrap review requires hashed evidence")
    for item in evidence:
        if (not isinstance(item, dict) or set(item) != {"path", "sha256"}
                or not isinstance(item["path"], str)
                or not isinstance(item["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            raise ReproductionError("invalid bootstrap evidence binding")
        raw = trusted_bytes(_inside_repo(item["path"]))
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ReproductionError(f"bootstrap evidence hash mismatch: {item['path']}")
    baseline = review["baseline_commit"]
    branch = state.get("integration_branch")
    if branch != "campaign/" + target.name:
        raise ReproductionError("bootstrap campaign integration branch mismatch")
    _run(["git", "merge-base", "--is-ancestor", review["substrate_commit"], baseline], capture=True)
    _run(["git", "merge-base", "--is-ancestor", baseline, branch], capture=True)
    if adopting:
        tip = _run(["git", "rev-parse", "--verify", branch + "^{commit}"], capture=True).stdout.strip()
        if (state.get("tasks") or state.get("counters", {}).get("dispatched", 0)
                or tip != baseline or state.get("integration_head") not in {baseline, review["substrate_commit"]}):
            raise ReproductionError("bootstrap adoption requires the initial exact integration tip before dispatch")
    return baseline


def _adopt_bootstrap(target: Target) -> None:
    """Reconcile the reviewed bringup tip through the campaign state owner."""
    from orchestrate.campaign import events, state
    with state.campaign_lock(target.name):
        current = state.load(target.name)
        _verify_state_contract(target, current.to_dict())
        baseline = _bootstrap_source(target, current.to_dict(), adopting=True)
        current.integration_head = baseline
        state.save(current)
        events.append(target.name, events.make_event(
            type="bootstrap_reviewed", slug="-", verdict="UNKNOWN",
            summary=f"Reviewed initial implementation {baseline}; original substrate ancestry retained. No optimization acceptance implied.",
            artifacts=[str(target.bootstrap_receipt.relative_to(REPO.resolve()))]))
        _write_receipt(target)


def _verify_resume(target: Target) -> None:
    state = _load_state(target)
    try:
        receipt = json.loads(_receipt_path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReproductionError(f"cannot safely resume without reproduction receipt: {exc}") from exc
    if receipt != _receipt(target):
        raise ReproductionError("target config or objective changed since campaign initialization")
    _verify_state_contract(target, state)
    _bootstrap_source(target, state)


def continuation_source(target: Target, name: str) -> str:
    """Continue from a qualified promoted main commit, never an orphan target ref."""
    parent = replace(target, name=name)
    data = _load_state(parent)
    if data.get("status") not in TERMINAL:
        raise ReproductionError("continuation requires a terminal parent campaign")
    if any(t.get("status") not in {"archived", "done", "failed", "stopped", "verified"}
           for t in data.get("tasks", {}).values()):
        raise ReproductionError("parent campaign still has active tasks")
    try:
        recorded = json.loads(_receipt_path(parent).read_text())
    except (OSError, ValueError) as exc:
        raise ReproductionError("continuation requires the parent's reproduction receipt") from exc
    if recorded != _receipt(target):
        raise ReproductionError("continuation model, config, environment, suite or adapter changed")
    promotion = data.get("promotion", {})
    commit = promotion.get("main_commit", "")
    if promotion.get("status") != "promoted" or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ReproductionError("parent target source must be independently qualified and promoted first")
    _run(["git", "merge-base", "--is-ancestor", commit, "main"], capture=True)
    return commit


def _report(target: Target, state: dict) -> None:
    print(json.dumps({
        "campaign": target.name,
        "status": state.get("status"),
        "tasks": state.get("counters", {}),
        "state": str(_state_path(target)),
        "events": str(_state_path(target).parent / "events.jsonl"),
        "reproduction_source": str(_receipt_path(target)),
    }, indent=2))


def _session_exists(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def _codex_binary() -> Path:
    explicit = os.environ.get("ENGINETAILOR_CODEX_BIN")
    selected = explicit or (str(DESKTOP_CODEX) if DESKTOP_CODEX.is_file() else shutil.which("codex"))
    if not selected:
        raise ReproductionError("Codex CLI not found; set --codex-bin")
    path = Path(selected).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ReproductionError(f"Codex CLI is not executable: {path}")
    return path


def _wait_for_manager(target: Target, *, created_after_ms: int, agent: str = "codex",
                      environ: dict[str, str] | None = None) -> None:
    """Require backend-specific model activity and a live control plane."""
    from orchestrate.codex_goal_state import goal_was_created

    loop = f"enginetailor-loop-{target.name.replace('.', '_')}"
    manager = f"enginetailor-mgr-{target.name.replace('.', '_')}"
    supervisor = f"enginetailor-sup-{target.name.replace('.', '_')}"
    goal_file = _state_path(target).parent / ".manager-goal.txt"
    env = os.environ if environ is None else environ
    codex_home = Path(env.get("CODEX_HOME", Path.home() / ".codex"))
    database = codex_home / "goals_1.sqlite"
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if not _session_exists(loop):
            raise ReproductionError(f"campaign loop exited before manager goal was observed: {loop}")
        if all(_session_exists(name) for name in (manager, supervisor)) and goal_file.is_file():
            if agent in {"claude", "agy"}:
                from orchestrate.campaign.manager_health import inspect
                if (_state_path(target).parent / "manager-launch.json").is_file():
                    report = inspect(_state_path(target).parent, database, backend=agent)
                    if report["action"] == "none" and report["reason"] == "manager_active":
                        print(f"active {agent} manager transcript observed: {manager}")
                        return
                    if report["action"] == "owner_required":
                        raise ReproductionError(f"manager health requires owner review: {report['reason']}")
                time.sleep(2)
                continue
            pane = subprocess.run(["tmux", "capture-pane", "-pt", manager], text=True,
                                  capture_output=True).stdout
            if "invalid_request_error" in pane or "Goal stalled" in pane:
                raise ReproductionError(f"manager inference failed; inspect tmux session {manager}")
            objective = goal_file.read_text(encoding="utf-8").rstrip("\n")
            if goal_was_created(database=database, objective=objective,
                                created_after_ms=created_after_ms, require_activity=True):
                print(f"active manager goal with model activity observed: {manager}")
                return
        time.sleep(2)
    raise ReproductionError(
        f"manager goal was not observed within 180 seconds; inspect tmux session {loop}"
    )


def run_campaign(target: Target, *, offline: bool, detach: bool, interval: int,
                 model: str | None = None, effort: str | None = None, agent: str | None = None,
                 agent_profile: Path | None = None,
                 intake: Path | None = None, semantic_review: bool = False,
                 continue_from: str | None = None) -> int:
    profile = load_profile(agent_profile)
    manager = profile.agent("manager") if profile else None
    if manager and any(value is not None and value != expected for value, expected in (
            (agent, manager.backend), (model, manager.model), (effort, manager.effort))):
        raise ReproductionError("agent overrides differ from the selected profile role")
    agent = manager.backend if manager else agent or os.environ.get("ENGINETAILOR_MANAGER", "codex")
    if agent not in {"codex", "claude", "agy"}:
        raise ReproductionError("manager backend must be codex, claude, or agy")
    defaults = {"codex": "gpt-6.1-sol", "claude": "claude-opus-5-5[1m]", "agy": "gemini-4-neon-high"}
    model = manager.model if manager else model or os.environ.get("ENGINETAILOR_MANAGER_MODEL") or defaults[agent]
    default_effort = "" if agent == "agy" else "xhigh"
    effort = manager.effort if manager else effort or os.environ.get("ENGINETAILOR_MANAGER_EFFORT", default_effort)
    if not MODEL_RE.fullmatch(model):
        raise ReproductionError("invalid agent model identifier")
    if effort not in EFFORTS[agent]:
        raise ReproductionError("unsupported effort for the selected backend")
    continued_source = continuation_source(target, continue_from) if continue_from else None
    if target.experiment:
        semantic_review = True
        configured_intake = (REPO / target.experiment["intake"]).resolve()
        if intake is not None and intake.resolve() != configured_intake:
            raise ReproductionError("intake override differs from reviewed experiment config")
        intake = configured_intake
    existing = _state_path(target).exists()
    adopting_bootstrap = existing and target.bootstrap_receipt is not None and not _receipt_path(target).exists()
    if target.bootstrap_receipt is not None and (not existing or continued_source):
        raise ReproductionError("bootstrap launch requires its initialized base campaign; it cannot seed a new or continued experiment")
    if existing:
        state = _load_state(target)
        if adopting_bootstrap:
            _verify_state_contract(target, state)
            _bootstrap_source(target, state, adopting=True)
        else:
            _verify_resume(target)  # Reject changed target facts before model work.
        if continued_source and state.get("substrate_commit") != continued_source:
            raise ReproductionError("resumed campaign differs from the requested continuation source")
        if state.get("status") in TERMINAL:
            _report(target, state)
            return 0 if state["status"] in {"complete", "complete_with_skips", "done"} else 1
    python = preflight(target, require_main=True)
    if agent == "codex":
        agent_binary = _codex_binary()
    else:
        selected = shutil.which(agent)
        if not selected:
            raise ReproductionError(f"{agent} CLI not found")
        agent_binary = Path(selected)
    agent_version = _run([str(agent_binary), "--version"], capture=True).stdout.strip()
    model_path = resolve_model(target, python, offline=offline)
    if target.lock:
        Path(target.lock).parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if agent_profile is not None:
        env["ENGINETAILOR_AGENT_PROFILE"] = str(agent_profile)
    worker = profile.agent("worker") if profile else None
    worker_backend = worker.backend if worker else env.get("ENGINETAILOR_CAMPAIGN_WORKER", agent)
    if worker_backend not in defaults:
        raise ReproductionError("worker backend must be codex, claude, or agy")
    env.update({
        "ENGINETAILOR_MANAGER": agent,
        "ENGINETAILOR_CAMPAIGN_WORKER": worker_backend,
        "ENGINETAILOR_MODEL_DIR": str(model_path),
        "ENGINETAILOR_CAMPAIGN_GPUS": str(target.gpu_index),
        "ENGINETAILOR_ACCELERATOR_LOCK": target.lock,
        "ENGINETAILOR_VENV": str(python.parent.parent),
        "ENGINETAILOR_PYTHON": str(python),
        "ENGINETAILOR_MANAGER_MODEL": model,
        "ENGINETAILOR_MANAGER_EFFORT": effort,
        "ENGINETAILOR_CAMPAIGN_WORKER_MODEL": worker.model if worker else env.get("ENGINETAILOR_CAMPAIGN_WORKER_MODEL", model if worker_backend == agent else defaults[worker_backend]),
        "ENGINETAILOR_CAMPAIGN_WORKER_EFFORT": worker.effort if worker else env.get("ENGINETAILOR_CAMPAIGN_WORKER_EFFORT", effort),
        "ENGINETAILOR_CAMPAIGN_SUPERVISOR_PYTHON": str(python),
        "ENGINETAILOR_REQUIRE_VENDOR_CLOSURE": "0",  # explicit Metal target
        "ENGINETAILOR_CODEX_FAST": "0",
        "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED": "1" if semantic_review else "0",
        "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT": "fusion",
        "HF_HUB_OFFLINE": "1" if offline else "0",
        "TRANSFORMERS_OFFLINE": "1" if offline else "0",
    })
    if agent == "codex":
        env["ENGINETAILOR_CODEX_BIN"] = str(agent_binary)
    if manager:
        env.pop("CODEX_HOME", None)
        env.pop("CLAUDE_CONFIG_DIR", None)
        if manager.config_dir and agent in {"codex", "claude"}:
            env["CODEX_HOME" if agent == "codex" else "CLAUDE_CONFIG_DIR"] = str(manager.config_dir)
    if target.experiment:
        from orchestrate.experiment_target import environment
        env.update(environment(target))
        if env["ENGINETAILOR_GPU_ALLOCATOR"] == "broker":
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU shield, never physical placement.
    _run([str(python), "-m", "enginetailor.smoke"], env=env)
    if adopting_bootstrap:
        _adopt_bootstrap(target)
    if not existing:
        _run(["bash", "scripts/make_base.sh"], env=env)
        source = target.experiment["source"] if target.experiment else {"kind": "existing", "ref": "main"}
        target_source = continued_source or _run(["git", "rev-parse", "--verify", source["ref"] + "^{commit}"], capture=True).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", target_source):
            raise ReproductionError("cannot pin the campaign source commit")
        init = [str(python), "-m", "orchestrate.campaign.cli", "init",
              "--name", target.name, "--target-id", target.target_id,
              "--objective", str(target.objective.relative_to(REPO)),
              "--existing-target-ref" if continued_source or source["kind"] == "existing" else "--substrate-ref", target_source,
              "--max-tasks", str(target.budget["max_tasks"]),
              "--max-wall-hours", str(target.budget["max_wall_hours"]),
              "--max-parallel-workers", str(target.budget["max_parallel_workers"])]
        if intake is not None:
            init += ["--optimization-intake", str(intake)]
        if "worker_timeout_hours" in target.budget:
            init += ["--worker-timeout-hours", str(target.budget["worker_timeout_hours"])]
        _run(init, env=env)
        _write_receipt(target)
    state = _load_state(target)
    env["ENGINETAILOR_SEMANTIC_BASELINE"] = _bootstrap_source(target, state)
    launch = {"agent": agent, "model": model, "effort": effort, "semantic_review": semantic_review,
              "semantic_baseline": env["ENGINETAILOR_SEMANTIC_BASELINE"],
              "candidate_variant": env["ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT"], "offline": offline,
              "snapshot": str(model_path), "budget": target.budget}
    if profile:
        launch["agents"] = {role: profile.agent(role).metadata() for role in ("manager", "worker")}
    if target.bootstrap_receipt is not None:
        launch["bootstrap_receipt_sha256"] = hashlib.sha256(target.bootstrap_receipt.read_bytes()).hexdigest()
    launch_path = _state_path(target).parent / "launch.json"
    if launch_path.exists() and json.loads(launch_path.read_text()) != launch:
        raise ReproductionError("launch settings changed; use a new --name for a different experiment")
    if not launch_path.exists():
        launch_path.parent.mkdir(parents=True, exist_ok=True)
        launch_path.write_text(json.dumps(launch, indent=2) + "\n")
    with (launch_path.parent / "agent-runtime.jsonl").open("a") as runtime_log:
        runtime_log.write(json.dumps({"started_at_unix": time.time(), "backend": agent,
                                      "agent_binary": str(agent_binary), "agent_version": agent_version,
                                      "model": model, "effort": effort}) + "\n")
    if semantic_review:
        reference = _state_path(target).parent / "original-output"
        if not reference.exists():
            prepare_env = dict(env)
            prepare_env.pop("ENGINETAILOR_SEMANTIC_REFERENCE", None)
            command = [str(python), "-m", "orchestrate.semantic_compare", "--prepare-reference",
                  "--candidate-worktree", str(REPO),
                  "--baseline", env["ENGINETAILOR_SEMANTIC_BASELINE"],
                  "--baseline-variant", target.experiment["semantic"]["baseline_variant"] if target.experiment else "public",
                  "--snapshot", str(model_path), "--output", str(reference)]
            if target.experiment:
                from orchestrate.experiment_target import device_run
                device_run(target, command, run=_run, env=prepare_env, locks_internally=True)
            else:
                _run(command, env=prepare_env)
        try:
            reference_receipt = json.loads((reference / "receipt.json").read_text())
        except (OSError, ValueError) as exc:
            raise ReproductionError(f"original output corpus is incomplete: {reference}") from exc
        if reference_receipt.get("status") != "completed":
            raise ReproductionError(f"original output corpus was not completed: {reference}")
        if target.bootstrap_receipt is not None:
            # An old/incomplete directory must not silently replace this reviewed
            # initial implementation's frozen originals on a resumed launch.
            try:
                request = json.loads((reference / "request.json").read_text())
                artifacts = reference_receipt["artifacts"]
                if (request["original_commit"] != env["ENGINETAILOR_SEMANTIC_BASELINE"]
                        or request["baseline_variant"] != target.experiment["semantic"]["baseline_variant"]
                        or request["suite_sha256"] != hashlib.sha256((REPO / target.experiment["semantic"]["suite"]).read_bytes()).hexdigest()
                        or not {"request.json", "original.json", "suite.json", "inputs.json"}.issubset(artifacts)):
                    raise ValueError("original source or suite differs from reviewed bootstrap")
                for filename, digest in artifacts.items():
                    artifact = (reference / filename).resolve()
                    if not artifact.is_relative_to(reference.resolve()) or hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
                        raise ValueError("original artifact hash mismatch")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ReproductionError(f"invalid bootstrap original corpus: {exc}") from exc
        env["ENGINETAILOR_SEMANTIC_REFERENCE"] = str(reference)
    loop = f"enginetailor-loop-{target.name.replace('.', '_')}"
    prior_loop = _session_exists(loop)
    started_after_ms = 0 if prior_loop else time.time_ns() // 1_000_000 - 2000
    _run(["bash", "orchestrate/campaign/loop_start.sh", target.name], env=env)
    _wait_for_manager(target, created_after_ms=started_after_ms, agent=agent, environ=env)
    print(f"campaign started: {target.name}; manager and supervisor are live")
    if detach:
        _report(target, _load_state(target))
        return 0
    previous = None
    while True:
        state = _load_state(target)
        marker = (state.get("status"), tuple(sorted(state.get("counters", {}).items())))
        if marker != previous:
            _report(target, state)
            previous = marker
        if state.get("status") in TERMINAL:
            return 0 if state["status"] in {"complete", "complete_with_skips", "done"} else 1
        if not _session_exists(loop):
            raise ReproductionError(f"campaign loop is absent while state is {state.get('status')}: {loop}")
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "status"))
    parser.add_argument("config", type=Path, help="reviewed, pinned target JSON")
    parser.add_argument("--offline", action="store_true", help="use only a cached model snapshot")
    parser.add_argument("--detach", action="store_true", help="return after launching the campaign")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--agent", choices=("codex", "claude", "agy"), help="campaign manager backend")
    parser.add_argument("--agent-profile", type=Path, help="private schema-1 role profile outside the repository")
    parser.add_argument("--codex-bin", type=Path, help="exact Codex executable; defaults to desktop-bundled CLI when installed")
    parser.add_argument("--model", help="agent model for the manager")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"))
    parser.add_argument("--name", help="distinct campaign name; use for independent ablations")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--worker-timeout-hours", type=float, help="Supervisor hard wall limit per worker")
    parser.add_argument("--continue-from", help="terminal parent campaign with qualified promoted source")
    parser.add_argument("--bootstrap-receipt", type=Path,
                        help="committed reviewed initial implementation receipt for an already initialized base campaign")
    parser.add_argument("--snapshot", type=Path, help="existing pinned checkpoint; no weight download")
    parser.add_argument("--intake", type=Path, help="reviewed generic optimization intake")
    parser.add_argument("--semantic-review", action="store_true", help="require original/candidate output review each task")
    args = parser.parse_args(argv)
    try:
        target = load_target(args.config)
        if args.bootstrap_receipt:
            target = replace(target, bootstrap_receipt=args.bootstrap_receipt.expanduser().resolve())
        if args.model is not None and not MODEL_RE.fullmatch(args.model):
            raise ReproductionError("invalid agent model identifier")
        if args.name:
            if not NAME_RE.fullmatch(args.name) or ".." in args.name:
                raise ReproductionError("invalid campaign name")
            target = replace(target, name=args.name)
        budget = dict(target.budget)
        if args.continue_from and (not NAME_RE.fullmatch(args.continue_from) or args.continue_from == target.name):
            raise ReproductionError("continuation needs a different valid parent campaign name")
        if args.worker_timeout_hours is not None:
            import math
            if not math.isfinite(args.worker_timeout_hours) or args.worker_timeout_hours <= 0:
                raise ReproductionError("worker-timeout-hours must be finite and positive")
            budget["worker_timeout_hours"] = args.worker_timeout_hours
        if args.max_tasks is not None:
            if args.max_tasks < budget["max_parallel_workers"]:
                raise ReproductionError("max-tasks must cover at least one worker wave")
            budget["max_tasks"] = args.max_tasks
        if args.max_hours is not None:
            import math
            if not math.isfinite(args.max_hours) or args.max_hours <= 0:
                raise ReproductionError("max-hours must be finite and positive")
            budget["max_wall_hours"] = args.max_hours
        target = replace(target, budget=budget)
        if args.snapshot:
            os.environ["ENGINETAILOR_MODEL_DIR"] = str(args.snapshot.expanduser().resolve())
        if args.codex_bin:
            os.environ["ENGINETAILOR_CODEX_BIN"] = str(args.codex_bin.expanduser().absolute())
        if args.action == "status":
            _report(target, _load_state(target))
            return 0
        if args.action == "check":
            python = preflight(target, require_main=False)
            resolve_model(target, python, offline=True)
            check_agent = args.agent or os.environ.get("ENGINETAILOR_MANAGER", "codex")
            if args.agent_profile:
                profile = load_profile(args.agent_profile.expanduser().resolve())
                if profile:
                    check_agent = profile.agent("manager").backend
            for warning in _launch_warnings(check_agent):
                print(f"warning: the real launch will refuse: {warning}")
            print(f"check PASS. Locked interpreter for this target: {python}")
            return 0
        if args.poll_seconds < 1:
            raise ReproductionError("--poll-seconds must be positive")
        launch_args = dict(offline=args.offline, detach=args.detach,
                           interval=args.poll_seconds, model=args.model, effort=args.effort,
                           intake=args.intake, semantic_review=args.semantic_review)
        if args.continue_from:
            launch_args["continue_from"] = args.continue_from
        if args.agent is not None:
            launch_args["agent"] = args.agent
        if args.agent_profile is not None:
            launch_args["agent_profile"] = args.agent_profile.expanduser().resolve()
        return run_campaign(target, **launch_args)
    except (ReproductionError, ValueError, ImportError, KeyboardInterrupt) as exc:
        print(f"reproduction: {exc or 'interrupted; campaign remains running'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # `python -m` runs this file as __main__, a second copy of the module.
    # Adapters raise orchestrate.reproduce_campaign.ReproductionError, so main
    # must come from that copy for its except clause to catch them.
    from orchestrate.reproduce_campaign import main as canonical_main
    raise SystemExit(canonical_main())
