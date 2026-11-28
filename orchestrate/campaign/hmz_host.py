"""Host one bounded Humanize flow: any builtin or a frozen package flow, with pool-bound roles.

One host serves every flow. The caller (``hmz_executor``) writes a plan naming the
flow, each role's agent and the optional cost cap, freezes it in the protected
manifest, and owns the absolute deadline and closure marker. A receipt records
observed execution and cleanup, never target qualification or gate success.
"""
from __future__ import annotations

from datetime import timedelta
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
import time
from typing import Any

from orchestrate.campaign.hmz_runtime import bounded_agent, error_detail, write_receipt

ACTIVITY_SECONDS = 600
CLEANUP_SECONDS = 8
EMPTY_SESSIONS = 2
LOCK_RUN = Path(__file__).resolve().parents[1] / "lock_run.py"


def load_plan(path: Path) -> dict[str, Any]:
    plan = json.loads(path.read_text())
    agents = plan.get("agents")
    if (not isinstance(plan, dict) or not isinstance(plan.get("flow"), str) or not plan["flow"]
            or not isinstance(agents, dict) or not agents
            or any(not isinstance(role, str) or not isinstance(value, dict)
                   or not isinstance(value.get("spec"), str) for role, value in agents.items())):
        raise ValueError("host plan must name a flow and at least one role spec")
    cost = plan.get("max_cost")
    if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0):
        raise ValueError("max_cost must be a positive finite number")
    return plan


class _Manifest:
    def __init__(self, path: Path | None):
        self.files: dict[Path, str] = {}
        if path is None:
            return
        path = path.resolve()
        raw = path.read_bytes()
        entries = json.loads(raw)
        if not isinstance(entries, dict) or not entries:
            raise ValueError("manifest must map absolute file paths to SHA256 digests")
        for name, digest in entries.items():
            if (not isinstance(name, str) or not Path(name).is_absolute()
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("manifest must map absolute file paths to SHA256 digests")
            self.files[Path(name)] = digest
        self.files[path] = hashlib.sha256(raw).hexdigest()
        self.check()

    def check(self) -> None:
        for path, expected in self.files.items():
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ValueError(f"protected input unavailable: {path}") from exc
            if actual != expected:
                raise ValueError(f"protected input changed: {path}")


class _Descendants:
    """Retain process identities so reparented children can still be stopped."""
    def __init__(self):
        import psutil
        self.psutil = psutil
        self.root = psutil.Process()
        self.baseline = set(self.root.children(recursive=True))
        self.children: set[Any] = set()

    def capture(self) -> None:
        for parent in (self.root, *tuple(self.children)):
            try:
                self.children.update(set(parent.children(recursive=True)) - self.baseline)
            except self.psutil.NoSuchProcess:
                pass
        self.children = {child for child in self.children if child.is_running()}

    def close(self) -> list[int]:
        self.capture()
        for child in self.children:
            try:
                child.terminate()
            except self.psutil.NoSuchProcess:
                pass
        _, alive = self.psutil.wait_procs(self.children, timeout=2)
        for child in alive:
            try:
                child.kill()
            except self.psutil.NoSuchProcess:
                pass
        _, alive = self.psutil.wait_procs(alive, timeout=2)
        return [child.pid for child in alive]


def turn_contract(task: str, stop_file: Path, turn_timeout: float, *, roles: int,
                  accelerator_lock: str | None = None) -> str:
    device = ("Run every timed command, benchmark or gate under the shared accelerator lock: "
              f"python {LOCK_RUN} --lock {accelerator_lock} -- <command>. "
              if accelerator_lock else "")
    handover = " so the flow can hand the next turn to its next agent" if roles > 1 else ""
    return task.rstrip() + (
        "\n\nNative turn contract:\n"
        "Perform exactly one bounded action or one hypothesis from the campaign task, "
        f"record its evidence and the next handoff, then end your response{handover}. "
        "You may start subagents inside this turn for independent reading, analysis or review; "
        "they inherit this turn's permissions and must finish before the turn ends. "
        "Do not run an inner campaign loop, and leave no background agent or process running: "
        "whatever is still running when the turn ends is stopped and its result is lost. "
        "Run every registered benchmark, gate or semantic collection in the foreground. "
        f"{device}"
        "Read the current campaign state at the start of every turn. "
        "The TASK-DONE line ends the execution only when the report passes its handoff check: write it last, "
        "then run the task's worker_handoff command and fix every HANDOFF BLOCKED reason in the same turn. "
        f"The host records its own check in {stop_file.parent / 'handoff-check.json'}; when that file says "
        "ready false, fix the reported problem before anything else. "
        f"This turn has at most {turn_timeout:g} seconds. "
        "If the campaign is terminal, record RESULT.md and HANDOFF.md in the workspace "
        "and return. Only the trusted service or root may create the caller-owned "
        f"closure marker at {stop_file}; do not create or modify it. "
        "An early frontier-closure proposal belongs in the handoff for root review. "
        "Never restart a closed campaign or extend its absolute deadline.\n"
    )


def _identity(spec: str) -> tuple[str, str, str]:
    backend, _, model_effort = spec.partition("/")
    model, separator, effort = model_effort.rpartition(":") if ":" in model_effort else (model_effort, "", "")
    return backend, model, effort


def _validate_resume(path: str, workspace: Path, task: str, plan: dict[str, Any]) -> None:
    from hmz.runtime.epic import read
    epic = Path(path)
    previous = read(epic) if epic.is_dir() else None
    if previous is None:
        raise ValueError("the exact previous Humanize epic is unavailable")
    expected = {(role, *_identity(value["spec"])) for role, value in plan["agents"].items()}
    actual = {(a.agent, a.backend, a.model, a.effort) for a in previous.agents}
    if (previous.flow != plan["flow"] or Path(previous.workspace).resolve() != workspace
            or previous.task != task or actual != expected or not previous.resumable
            or any(getattr(agent, "provider", "") for agent in previous.agents)):
        raise ValueError("resume epic does not match the pinned flow, task and agents")


def run_flow(*, workspace: Path, task: str, deadline: float, receipt_path: Path, plan: dict[str, Any],
             resume_epic: str | None = None, stop_file: Path | None = None,
             manifest_path: Path | None = None, turn_timeout: float = 7200) -> dict[str, Any]:
    """Run in a dedicated process; retain the lock until agent descendants are gone."""
    from orchestrate.round_progress import read_records, summarize
    workspace = workspace.resolve()
    receipt_path = receipt_path.resolve()
    stop_file = (stop_file or receipt_path.parent / "campaign.closed").resolve()
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    agents = {role: value["spec"] for role, value in plan["agents"].items()}
    members = {role: value.get("member") for role, value in plan["agents"].items()}
    receipt: dict[str, Any] = {
        "schema": 2, "flow": plan["flow"], "pid": os.getpid(),
        "workspace": str(workspace), "deadline": deadline, "resume_epic": resume_epic,
        "epic": None, "epic_status": None, "status": "starting", "started_at": time.time(),
        "stop_file": str(stop_file), "turn_timeout": turn_timeout, "max_cost": plan.get("max_cost"),
        "roles": {role: {"spec": spec, "member": members[role], "session_count": 0, "event_count": 0,
                          "tool_count": 0, "result_count": 0, "failed_count": 0,
                          "observed": False, "consecutive_empty_sessions": 0} for role, spec in agents.items()},
    }
    with (receipt_path.parent / "execution.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_receipt(receipt_path, receipt)
        run = descendants = None
        handlers = {}
        observer_lock = threading.Lock()
        active: dict[str, Any] = {}
        stop_reason = None
        failure = None

        def request_stop(reason: str) -> None:
            nonlocal stop_reason
            if stop_reason is None:
                stop_reason = reason
                if run is not None:
                    run.stop()

        def opened(role, agent, session, where):
            nonlocal failure
            with observer_lock:
                if role not in agents:
                    failure = RuntimeError(f"unexpected flow role: {role}")
                    return
                active.clear()
                active.update(role=role, session=session, started=time.monotonic(),
                              events=0, tools=0, ended=False)
                receipt["roles"][role]["session_count"] += 1
                receipt["active_role"] = role
            if stop_file.exists():
                request_stop("campaign_closed")

        def observe(agent, session, event):
            nonlocal failure
            with observer_lock:
                if active.get("session") is not session:
                    return
                role = receipt["roles"][active["role"]]
                role["event_count"] += 1
                if event.kind in {"text", "reasoning", "thinking", "tool", "result", "failed"}:
                    role["observed"] = True
                    active["events"] += 1
                if event.kind == "tool":
                    role["tool_count"] += 1
                    active["tools"] += 1
                if event.kind in {"result", "failed"} and not active["ended"]:
                    role[event.kind + "_count"] += 1
                    active["ended"] = True
                    role["consecutive_empty_sessions"] = role["consecutive_empty_sessions"] + 1 if not active["tools"] else 0
                    if role["consecutive_empty_sessions"] >= EMPTY_SESSIONS:
                        receipt["stop_reason"] = "role_unhealthy:" + active["role"]
                        failure = RuntimeError(receipt["stop_reason"])

        try:
            if not workspace.is_dir() or not task.strip():
                raise ValueError("workspace must exist and task must be nonempty")
            if not math.isfinite(deadline) or deadline <= time.time():
                raise ValueError("EngineTailor absolute deadline has expired or is invalid")
            if not math.isfinite(turn_timeout) or turn_timeout <= 0:
                raise ValueError("turn timeout must be finite and positive")
            manifest = _Manifest(manifest_path)
            receipt["manifest"] = str(manifest_path.resolve()) if manifest_path else None
            if stop_file.exists():
                receipt.update(status="stopped", stop_reason="campaign_closed")
            else:
                from hmz.sdk import Hmz
                prompt = turn_contract(task, stop_file, turn_timeout, roles=len(agents),
                                       accelerator_lock=plan.get("accelerator_lock"))
                if resume_epic is not None:
                    _validate_resume(resume_epic, workspace, prompt, plan)
                budget: dict[str, Any] = {"duration": timedelta(seconds=deadline - time.time()), "graceful": False}
                if plan.get("max_cost") is not None:
                    budget["cost"] = plan["max_cost"]
                descendants = _Descendants()
                run = Hmz(workspace).run(
                    plan["flow"], prompt,
                    agents={role: bounded_agent(spec, member=members[role], workspace=workspace)
                            for role, spec in agents.items()},
                    budget=budget, resume=resume_epic or False,
                )
                run.opened(opened)
                run.watch(observe)
                handlers = {sig: signal.signal(sig, lambda number, frame: request_stop(f"signal:{number}"))
                            for sig in (signal.SIGTERM, signal.SIGINT)}
                run.start()
                started = checked = time.monotonic()
                while True:
                    complete = run.wait(0.2)
                    descendants.capture()
                    now = time.monotonic()
                    if now - checked >= 1:
                        manifest.check()
                        checked = now
                    with observer_lock:
                        receipt["epic"] = str(run.epic) if run.epic else None
                        if failure is not None:
                            raise failure
                        age = now - active.get("started", started)
                        if not active.get("events") and age > ACTIVITY_SECONDS:
                            raise RuntimeError(f"flow activity was not observed within {ACTIVITY_SECONDS} seconds")
                        if active and not active["ended"] and age >= turn_timeout:
                            raise RuntimeError("flow turn exceeded its wall-time bound")
                        receipt["status"] = "running" if any(
                            role["observed"] for role in receipt["roles"].values()) else "awaiting_activity"
                        receipt["progress"] = summarize(read_records(workspace))
                        write_receipt(receipt_path, receipt)
                    if stop_file.exists():
                        request_stop("campaign_closed")
                    elif receipt["progress"]["status"] == "blocked":
                        request_stop("progress_blocked")
                    elif time.time() >= deadline:
                        request_stop("deadline")
                    if stop_reason is not None or complete:
                        break
                manifest.check()
                if stop_reason is None:
                    if run.raised is not None:
                        raise run.raised
                    # A flow may legitimately finish, or its cost cap may end it; either way
                    # this is execution only, never a passing result.
                    receipt.update(status="returned", stop_reason="returned")
                else:
                    receipt.update(status="blocked" if stop_reason == "progress_blocked" else "stopped",
                                   stop_reason=stop_reason)
        except BaseException as exc:
            failure = exc
            receipt.update(status="failed", error=type(exc).__name__, **error_detail(exc))
        finally:
            try:
                if run is not None:
                    descendants.capture()
                    run.stop()
                    closer = threading.Thread(target=run.close, daemon=True)
                    closer.start()
                    until = time.monotonic() + CLEANUP_SECONDS
                    while not run.wait(0.2) and time.monotonic() < until:
                        descendants.capture()
                    closer.join(max(0, until - time.monotonic()))
                    receipt["cleanup_survivors"] = descendants.close()
                    if closer.is_alive() or not run.wait(0) or receipt["cleanup_survivors"]:
                        raise RuntimeError("Humanize or its descendants did not stop within the cleanup bound")
                    receipt["epic"] = str(run.epic) if run.epic else None
                    if run.epic:
                        from hmz.runtime.epic import read
                        epic = read(Path(run.epic))
                        receipt["epic_status"] = epic.how if epic else None
            except BaseException as exc:
                failure = failure or exc
                receipt.update(status="failed", cleanup_error=type(exc).__name__,
                               cleanup_detail=error_detail(exc))
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
                receipt["ended_at"] = time.time()
                write_receipt(receipt_path, receipt)
        if failure is not None:
            raise failure
    return receipt


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--resume-epic")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--turn-timeout", type=float, default=7200)
    args = parser.parse_args()
    # SDK console text can contain remote error bodies. Receipts contain only
    # execution metadata; never copy those bodies into the host log.
    try:
        with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            result = run_flow(workspace=args.workspace, task=args.task.read_text(), deadline=args.deadline,
                              receipt_path=args.receipt, plan=load_plan(args.plan), resume_epic=args.resume_epic,
                              stop_file=args.stop_file, manifest_path=args.manifest, turn_timeout=args.turn_timeout)
    except Exception:
        print('Humanize host failed; inspect its execution receipt')
        return 1
    return 0 if result["status"] in {"stopped", "returned", "blocked"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
