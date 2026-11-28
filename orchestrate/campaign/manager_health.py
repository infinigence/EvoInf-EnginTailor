"""Observe manager liveness and bound owner preparation; never dispatch or resume Goals."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid

from .state import CampaignState, TERMINAL_STATES, campaign_dir, validate_name
from .agent_profile import ENV_KEYS, load_profile

TERMINAL = {"complete", "complete_with_skips", "stopped_incomplete", "escalated", "done"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def process_identity(pid: int) -> str | None:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "lstart=", "-o", "comm="],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() or None


def group_has_live_processes(group: int) -> bool:
    result = subprocess.run(["ps", "-axo", "pgid=,stat="], capture_output=True, text=True, check=True)
    return any(int(fields[0]) == group and not fields[1].startswith("Z")
               for row in result.stdout.splitlines() if len(fields := row.split()) == 2)


def exact_goal(database: Path, objective: str, created_after_ms: int,
               thread_id: str | None = None) -> dict | None:
    if not database.is_file():
        return None
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=1) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT thread_id, status, created_at_ms, updated_at_ms, tokens_used "
            "FROM thread_goals WHERE objective = ? AND created_at_ms >= ? "
            "ORDER BY created_at_ms DESC", (objective, created_after_ms),
        ).fetchall()
    if thread_id is not None:
        rows = [row for row in rows if row["thread_id"] == thread_id]
    if len(rows) != 1:
        raise ValueError("manager Goal binding is absent or ambiguous")
    return dict(rows[0])


def claude_transcript(config_dir: Path, cwd: Path, session_id: str) -> Path:
    if str(uuid.UUID(session_id)) != session_id:
        raise ValueError("invalid Claude session UUID")
    project = re.sub(r"[^A-Za-z0-9]", "-", str(cwd.resolve()))
    return config_dir / "projects" / project / (session_id + ".jsonl")


def claude_activity(binding: dict) -> dict:
    """Read activity metadata only; never copy transcript content into receipts."""
    path = claude_transcript(Path(binding["config_dir"]), Path(binding["cwd"]), binding["session_id"])
    assistants = []
    updated = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                # An append can be observed before its final newline is written.
                if not line.endswith("\n"):
                    break
                raise ValueError("invalid Claude transcript record") from None
            if not isinstance(record, dict) or record.get("sessionId", binding["session_id"]) != binding["session_id"]:
                raise ValueError("Claude transcript session mismatch")
            timestamp = record.get("timestamp")
            if not isinstance(timestamp, str):
                continue
            try:
                stamp = dt.datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    raise ValueError("missing timezone")
                milliseconds = int(stamp.timestamp() * 1000)
            except ValueError:
                raise ValueError("invalid Claude transcript timestamp") from None
            if milliseconds < binding["created_after_ms"]:
                continue
            updated = max(updated, milliseconds)
            if record.get("type") == "assistant":
                message = record.get("message", {})
                assistants.append(isinstance(message, dict) and message.get("model") == "<synthetic>")
    if not assistants:
        raise ValueError("Claude assistant activity has not been observed")
    return {"status": "active", "session_id": binding["session_id"],
            "updated_at_ms": updated, "assistant_records": len(assistants),
            "api_failing": len(assistants) >= 3 and all(assistants[-3:])}


def _find_agy_session(config_dir: Path, created_after_ms: int) -> str:
    conv_dir = config_dir / "conversations"
    if not conv_dir.is_dir():
        raise ValueError("Antigravity conversations directory not found")
    candidates: list[tuple[int, str]] = []
    for db_path in conv_dir.glob("*.db"):
        try:
            mtime_ms = int(db_path.stat().st_mtime * 1000)
        except OSError:
            continue
        if mtime_ms >= created_after_ms:
            candidates.append((mtime_ms, db_path.stem))
    if not candidates:
        raise ValueError("Antigravity conversation has not been observed")
    candidates.sort(reverse=True)
    return candidates[0][1]


def agy_activity(binding: dict) -> dict:
    """Read activity metadata from Antigravity's conversation store."""
    session_id = binding["session_id"]
    if str(uuid.UUID(session_id)) != session_id:
        raise ValueError("invalid Antigravity conversation UUID")
    config_dir = Path(binding["config_dir"])
    db_path = config_dir / "conversations" / f"{session_id}.db"
    if not db_path.is_file():
        raise ValueError("Antigravity conversation store is missing")
    updated = int(db_path.stat().st_mtime * 1000)
    if updated < binding["created_after_ms"]:
        raise ValueError("Antigravity conversation activity has not been observed")
    return {"status": "active", "session_id": session_id,
            "updated_at_ms": updated, "api_failing": False}


def manager_process(session: str) -> dict:
    pane = subprocess.run(
        ["tmux", "list-panes", "-t", session, "-F", "#{pane_pid}\t#{pane_current_command}\t#{pane_dead}"],
        capture_output=True, text=True, check=False,
    )
    if pane.returncode:
        return {"session_present": False}
    lines = pane.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError("manager session must contain exactly one pane")
    pid, command, dead = lines[0].split("\t")
    listing = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True, check=True)
    parents = {int(row.split()[0]): int(row.split()[1]) for row in listing.stdout.splitlines()}
    descendants = {int(pid)}
    while True:
        expanded = descendants | {child for child, parent in parents.items() if parent in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    return {"session_present": True, "pane_pid": int(pid), "command": command,
            "pane_dead": dead == "1", "process_identity": process_identity(int(pid)),
            "descendants": [{"pid": child, "identity": process_identity(child)}
                            for child in sorted(descendants - {int(pid)})]}


def preparation_state(directory: Path, now: dt.datetime) -> list[dict]:
    jobs = []
    for path in sorted((directory / "manager-preparation").glob("*/job.json")):
        job = read_json(path)
        result_path = path.with_name("result.json")
        ack_path = path.with_name("handoff.json")
        live = process_identity(job["pid"]) == job["process_identity"]
        phase = "running"
        if result_path.exists():
            result = read_json(result_path)
            phase = "awaiting_owner_handoff"
            if ack_path.exists():
                ack = read_json(ack_path)
                evidence = Path(ack["evidence_path"])
                if (ack["result_sha256"] == digest(result_path) and evidence.is_file()
                        and ack["evidence_sha256"] == digest(evidence)):
                    phase = "handed_off"
            job["exit_code"] = result["exit_code"]
        elif now >= dt.datetime.fromisoformat(job["deadline_utc"].replace("Z", "+00:00")):
            phase = "deadline_exceeded"
        elif not live:
            phase = "exited_without_receipt"
        jobs.append({"job_id": job["job_id"], "owner": job["owner"], "phase": phase,
                     "pid": job["pid"], "process_alive": live,
                     "deadline_utc": job["deadline_utc"], "result_path": str(result_path)})
    return jobs


def decision(*, status: str, window_open: bool, process: dict, goal: dict | None,
             jobs: list[dict], active_tasks: list[str], idle_seconds: float) -> tuple[str, str]:
    if status in TERMINAL or not window_open:
        return "none", "terminal_or_deadline"
    if any(job["phase"] in {"awaiting_owner_handoff", "deadline_exceeded", "exited_without_receipt"}
           for job in jobs):
        return "owner_required", "preparation_needs_handoff"
    if goal is not None and goal.get("api_failing"):
        return "owner_required", "agent_api_failing"
    if goal is not None and goal["status"] != "active":
        if goal["status"] == "blocked" and any(job["phase"] == "running" for job in jobs):
            return "none", "blocked_goal_waiting_for_bounded_preparation"
        return "owner_required", "goal_" + goal["status"]
    if not process["session_present"]:
        if process.get("bound_process_alive"):
            return "owner_required", "manager_process_outside_session"
        return "start", "manager_session_missing"
    if goal is None:
        return "owner_required", "manager_goal_unbound"
    if process.get("pane_dead") or process.get("command") in {"bash", "zsh", "sh", "fish"}:
        if not process.get("descendants"):
            return "restart", "manager_empty_shell"
        return "owner_required", "manager_tui_missing"
    if any(job["phase"] == "running" for job in jobs):
        return "none", "bounded_preparation_running"
    if idle_seconds >= 600:
        if active_tasks:
            return "none", "waiting_for_registered_tasks"
        return "owner_required", "manager_activity_stale"
    return "none", "manager_active"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(directory: Path, database: Path, now: dt.datetime | None = None,
            *, backend: str | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    raw_state = read_json(directory / "campaign_state.json")
    state = CampaignState.from_dict(raw_state)
    process = manager_process("enginetailor-mgr-" + state.name.replace(".", "_"))
    binding_path = directory / "manager-launch.json"
    goal = None
    error = None
    if binding_path.exists():
        binding = read_json(binding_path)
        try:
            bound_backend = binding.get("backend", "codex")
            if backend is not None and backend != bound_backend:
                raise ValueError("manager launch backend differs from selected backend")
            if bound_backend == "claude":
                goal = claude_activity(binding)
            elif bound_backend == "agy":
                goal = agy_activity(binding)
            elif bound_backend == "codex":
                goal = exact_goal(database, binding["objective"], binding["created_after_ms"],
                                  binding["thread_id"])
            else:
                raise ValueError("unsupported bound manager backend")
            if goal is None:
                raise ValueError("bound Goal store is missing")
            process["bound_process_alive"] = any(
                item.get("identity") and process_identity(item["pid"]) == item["identity"]
                for item in binding.get("processes", []))
        except (OSError, sqlite3.Error, ValueError) as exc:
            error = str(exc)
    jobs = preparation_state(directory, now)
    active_tasks = [slug for slug, task in state.tasks.items()
                    if task.get("status") not in TERMINAL_STATES]
    idle = (now.timestamp() - goal["updated_at_ms"] / 1000) if goal else 0
    action, reason = decision(status=state.status, window_open=now < state.wall_window()[1],
                              process=process, goal=goal, jobs=jobs, active_tasks=active_tasks,
                              idle_seconds=idle)
    if error and reason != "terminal_or_deadline":
        action = "owner_required"
        reason = "transcript_unreadable" if binding.get("backend") in {"claude", "agy"} else "goal_store_unreadable"
        if backend is not None and backend != binding.get("backend", "codex"):
            reason = "manager_backend_mismatch"
    return {"schema_version": 1, "observed_utc": now.isoformat(), "campaign": state.name,
            "action": action, "reason": reason, "goal": goal, "process": process,
            "preparation": jobs, "active_tasks": active_tasks, "error": error,
            "deadline_utc": state.wall_window()[1].isoformat(),
            "owner_action": ("Review the cited manager/preparation evidence. Preserve the campaign clock and task "
                             "counts. Resolve approvals or protected-tool changes with owner authority; "
                             "resume a blocked Codex Goal explicitly, or confirm the old manager is gone "
                             "before manager_start.sh --replace. Reconcile existing tasks before dispatch.")
                            if action == "owner_required" else None}


def record_health(directory: Path, report: dict) -> bool:
    path = directory / "manager-health.json"
    previous = read_json(path) if path.exists() else {}
    write_json(path, report)
    transition_keys = ("action", "reason", "preparation", "active_tasks")
    changed = any(previous.get(key) != report.get(key) for key in transition_keys)
    if changed:
        with (directory / "manager-health-events.jsonl").open("a") as handle:
            handle.write(json.dumps(report, sort_keys=True) + "\n")
    return changed


def run_preparation(args, directory: Path) -> int:
    """The wrapper owns its child group; a deadline never kills unrelated work."""
    state = CampaignState.from_dict(read_json(directory / "campaign_state.json"))
    deadline = dt.datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    now = dt.datetime.now(dt.timezone.utc)
    if deadline.tzinfo is None or not now < deadline <= state.wall_window()[1] or state.status in TERMINAL:
        raise ValueError("preparation deadline must be inside the open campaign window")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("preparation command is required")
    job_dir = directory / "manager-preparation" / validate_name(args.job_id, "job id")
    job_dir.mkdir(parents=True, exist_ok=False)
    identity = process_identity(os.getpid())
    if identity is None:
        raise ValueError("cannot bind preparation wrapper PID")
    write_json(job_dir / "job.json", {"schema_version": 1, "job_id": args.job_id,
               "owner": args.owner, "pid": os.getpid(), "process_identity": identity,
               "deadline_utc": deadline.isoformat(), "started_utc": now.isoformat(),
               "command": command, "handoff_required": True})
    child = None
    exit_code = 1
    timed_out = False
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    previous_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with (job_dir / "process.log").open("w") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write_json(job_dir / "child.json", {"pid": child.pid,
                       "process_identity": process_identity(child.pid)})
            try:
                exit_code = child.wait(timeout=max(0, deadline.timestamp() - time.time()))
            except subprocess.TimeoutExpired:
                timed_out, exit_code = True, 124
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if child is not None:
            # Reap all descendants in the owned group even if the command exits
            # after leaving a service behind. Never reuse a process's bare PID.
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            if group_has_live_processes(child.pid):
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            child.wait()
        write_json(job_dir / "result.json", {"schema_version": 1, "job_id": args.job_id,
                   "exit_code": exit_code, "timed_out": timed_out,
                   "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "job_sha256": digest(job_dir / "job.json")})
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command_name", choices=("check", "bind-launch", "run-preparation", "acknowledge-preparation"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--created-after-ms", type=int)
    parser.add_argument("--backend", choices=("codex", "claude", "agy"), default=os.environ.get("ENGINETAILOR_MANAGER", "codex"))
    parser.add_argument("--session-id")
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--job-id")
    parser.add_argument("--owner")
    parser.add_argument("--deadline-utc")
    parser.add_argument("--evidence", type=Path)
    args, command = parser.parse_known_args()
    if command and args.command_name != "run-preparation":
        parser.error("unexpected arguments: " + " ".join(command))
    args.command = command
    directory = campaign_dir(args.name)
    database = args.database or Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "goals_1.sqlite"
    try:
        if args.command_name == "bind-launch":
            objective = (directory / ".manager-goal.txt").read_text().rstrip("\n")
            if args.created_after_ms is None:
                raise ValueError("--created-after-ms is required")
            binding = {"schema_version": 1, "backend": args.backend,
                       "objective": objective, "created_after_ms": args.created_after_ms}
            if args.backend == "codex":
                default_dir = Path.home() / ".codex"
                config_dir = (args.config_dir or Path(os.environ.get("CODEX_HOME") or default_dir)).expanduser().resolve()
            elif args.backend == "claude":
                default_dir = Path.home() / ".claude"
                config_dir = (args.config_dir or Path(os.environ.get("CLAUDE_CONFIG_DIR") or default_dir)).expanduser().resolve()
            else:
                default_dir = Path.home() / ".gemini" / "antigravity-cli"
                config_dir = (args.config_dir or default_dir).expanduser().resolve()
            profile = load_profile()
            binding["agent"] = (profile.agent("manager").metadata() if profile else {
                "backend": args.backend, "model": args.model, "effort": args.effort,
                "config_dir": str(config_dir),
                "env_keys": sorted(ENV_KEYS.intersection(os.environ))})
            if binding["agent"]["backend"] != args.backend:
                raise ValueError("manager profile differs from launch backend")
            if args.backend == "claude":
                if not args.session_id:
                    raise ValueError("Claude launch requires --session-id")
                binding.update(session_id=args.session_id,
                               config_dir=str(config_dir),
                               cwd=str(directory.parents[1].resolve()))
                claude_activity(binding)
            elif args.backend == "agy":
                session_id = args.session_id or _find_agy_session(config_dir, args.created_after_ms)
                binding.update(session_id=session_id,
                               config_dir=str(config_dir),
                               cwd=str(directory.parents[1].resolve()))
                agy_activity(binding)
            else:
                goal = exact_goal(database, objective, args.created_after_ms)
                if goal is None:
                    raise ValueError("durable manager Goal was not observed")
                binding["thread_id"] = goal["thread_id"]
            process = manager_process("enginetailor-mgr-" + args.name.replace(".", "_"))
            if not process["session_present"] or not process.get("process_identity"):
                raise ValueError("manager process exited before launch binding")
            binding["processes"] = [{"pid": process["pane_pid"], "identity": process["process_identity"]}] + process.get("descendants", [])
            write_json(directory / "manager-launch.json", binding)
        elif args.command_name == "run-preparation":
            if not all((args.job_id, args.owner, args.deadline_utc)):
                raise ValueError("--job-id, --owner and --deadline-utc are required")
            return run_preparation(args, directory)
        elif args.command_name == "acknowledge-preparation":
            if not args.job_id or args.evidence is None or not args.evidence.is_file():
                raise ValueError("--job-id and an existing --evidence review are required")
            job_dir = directory / "manager-preparation" / validate_name(args.job_id, "job id")
            write_json(job_dir / "handoff.json", {"result_sha256": digest(job_dir / "result.json"),
                       "evidence_path": str(args.evidence.resolve()), "evidence_sha256": digest(args.evidence),
                       "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        else:
            report = inspect(directory, database, backend=args.backend)
            changed = record_health(directory, report)
            if (changed and report["reason"] == "preparation_needs_handoff"
                    and report["goal"] and report["goal"]["status"] == "active"
                    and report["process"]["session_present"]):
                from .notify import notify
                with contextlib.redirect_stdout(sys.stderr):
                    notify(args.name, f"Preparation changed: read campaigns/{args.name}/manager-health.json; "
                           "review its result and acknowledge-preparation with evidence, then continue the "
                           "next legal action. Protected-tool changes still require owner authority.")
            print(report["action"])
            return 0
    except (OSError, ValueError, sqlite3.Error, KeyError) as exc:
        print(f"manager health error: {exc}", file=sys.stderr)
        if args.command_name == "check":
            record_health(directory, {"schema_version": 1, "campaign": args.name,
                          "observed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                          "action": "owner_required", "reason": "health_inspection_failed",
                          "error": str(exc)})
            print("owner_required")
            return 0
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
