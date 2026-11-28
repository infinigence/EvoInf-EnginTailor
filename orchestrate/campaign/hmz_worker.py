"""Own one dispatched Humanize host and finalize its bounded worker handoff."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "orchestrate.campaign"

from . import hmz_executor as executor
from . import worker_handoff
from .collect import parse_front_matter
from .hmz_host import _Descendants
from .hmz_runtime import error_detail, write_receipt


# Fixed-flow executors kept for already compiled tasks; ``hmz`` takes the
# manager's flow, role binding, cost cap and protected inputs from the contract.
EXECUTORS = {"hmz_ralph_loop": "ralph_loop", "hmz_flame_chase": "flame_chase", "hmz": None}
STOP_REASONS = re.compile(r'deadline|campaign_closed|progress_blocked|returned|role_unhealthy:[A-Za-z_][A-Za-z0-9_]*')


def execution_plan(policy: dict) -> dict:
    """What the dispatched host runs: a fixed flow, or the manager's own flow and binding."""
    selected = policy.get('worker_executor', 'spawn')
    if selected not in EXECUTORS:
        raise ValueError('task does not declare a Humanize executor')
    if EXECUTORS[selected] is not None:
        return {'flow': EXECUTORS[selected]}
    return {'flow': policy['hmz_flow'], 'agents': policy.get('hmz_agents'),
            'max_cost': policy.get('hmz_max_cost'),
            'protect': [Path(path) for path in policy.get('hmz_protect', [])]}


def git(workspace: Path, *args: str) -> str:
    return subprocess.check_output(['git', '-C', str(workspace), *args], text=True).strip()


def evidence_directory(workspace: Path, slug: str) -> Path:
    if not slug or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for char in slug) or '..' in slug:
        raise ValueError('invalid worker slug')
    return workspace / 'runs' / slug / 'humanize'


def write_result(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.result-', delete=False) as handle:
        handle.write(text)
        temporary = handle.name
    os.replace(temporary, path)


def finalize(workspace: Path, slug: str, directory: Path, receipt: dict) -> dict:
    """Keep valid agent conclusions; never invent measurements or recipe findings."""
    directory.mkdir(parents=True, exist_ok=True)
    contract = json.loads((workspace / '.task-contract.json').read_text())
    result = workspace / 'RESULT.md'
    marker = f'TASK-DONE {slug}'
    try:
        draft = result.read_text() if result.is_file() and not result.is_symlink() else ''
    except (OSError, UnicodeError):
        draft = ''
    front = parse_front_matter(draft)
    use_draft = (not receipt.get('cleanup_error') and front.get('slug') == slug
                 and front.get('verdict', '').upper() in {'WIN', 'ENABLE', 'STOP', 'FAIL'})
    if use_draft:
        write_result(result, draft.rstrip() + ('' if draft.rstrip().endswith(marker) else '\n\n' + marker) + '\n')
        use_draft = worker_handoff.validate(workspace, slug)[0]
    if not use_draft:
        if draft:
            (directory / 'agent-result-draft.md').write_text(draft)
        policy = contract.get('policy', {})
        direction = policy.get('direction_id') or ''
        reason = receipt.get('stop_reason')
        if not isinstance(reason, str) or not STOP_REASONS.fullmatch(reason):
            reason = 'inconclusive'
        write_result(result,
            f'---\nslug: {slug}\nverdict: STOP\ngate: n/a\nexecution_inconclusive: true\n'
            f'execution_cleanup_complete: {"false" if receipt.get("cleanup_error") else "true"}\n'
            'default_on: false\nwin_bar_met: false\nstrategic_merge: false\nregressions: none\n'
            f'direction_id: {direction}\ndirection_outcome: PARKED\n'
            'direction_reason_code: IMPLEMENTATION_BLOCKED\n'
            f'direction_reason: Humanize execution ended without a valid worker conclusion, status {reason}\n'
            'direction_evidence: RESULT.md\n'
            'direction_reopen_trigger: a new bounded task after the execution blocker is resolved\n'
            'summary: Humanize execution inconclusive\n---\n\n'
            'The host ended without a valid source-bound worker report. No correctness, '
            'performance, or recipe outcome is claimed. Existing worker commits are retained. '
            'Unassessed recipes remain unassessed. Only an unchanged, clean task can use '
            'the archive-only inconclusive handoff.\n\n'
            f'{marker}\n')
    ready, reason = worker_handoff.validate(workspace, slug)
    if receipt.get('cleanup_error'):
        ready, reason = False, 'executor cleanup incomplete'
    report = {'schema_version': 1, 'slug': slug, 'candidate_commit': git(workspace, 'rev-parse', 'HEAD'),
              'used_worker_draft': use_draft, 'handoff_passed': ready,
              'handoff_reason': reason,
              'execution_status': receipt.get('status') if receipt.get('status') in {'starting', 'running', 'returned', 'stopped', 'failed', 'blocked', 'interrupted'} else 'inconclusive'}
    write_receipt(directory / 'finalization.json', report)
    return report


# A TASK-DONE line on a report that fails its own handoff check does not end
# the agent: it keeps working (the task tells it to run worker_handoff after the
# marker and fix every HANDOFF BLOCKED reason). The host re-checks at most every
# HANDOFF_RECHECK_SECONDS and records the result for the agent in
# runs/<slug>/humanize/handoff-check.json. After HANDOFF_GRACE_SECONDS of an
# unfixed marker it stops as before and the finalizer decides.
HANDOFF_RECHECK_SECONDS = 10.0
HANDOFF_GRACE_SECONDS = 1800.0


class _HandoffGate:
    """Decide when a worker's RESULT.md marker really ends the execution."""

    def __init__(self, workspace: Path, slug: str, directory: Path, *, clock=time.monotonic,
                 validate=None, recheck: float | None = None, grace: float | None = None):
        self.workspace, self.slug, self.directory, self.clock = workspace, slug, directory, clock
        self.validate = validate or worker_handoff.validate
        self.recheck = HANDOFF_RECHECK_SECONDS if recheck is None else recheck
        self.grace = HANDOFF_GRACE_SECONDS if grace is None else grace
        self.marked_since = None
        self.checked_at = None

    def _marked(self) -> bool:
        report = self.workspace / 'RESULT.md'
        try:
            return (report.is_file() and not report.is_symlink()
                    and report.read_text().rstrip().endswith(f'TASK-DONE {self.slug}'))
        except (OSError, UnicodeError):
            return False

    def finished(self) -> bool:
        now = self.clock()
        if not self._marked():
            self.marked_since = self.checked_at = None
            return False
        if self.marked_since is None:
            self.marked_since = now
        if self.checked_at is not None and now - self.checked_at < self.recheck:
            return False
        self.checked_at = now
        try:
            ready, reason = self.validate(self.workspace, self.slug)
        except Exception as exc:  # noqa: BLE001 -- a broken check must not hang the host
            ready, reason = False, f'handoff check raised {type(exc).__name__}'
        expired = now - self.marked_since >= self.grace
        write_receipt(self.directory / 'handoff-check.json', {
            'schema_version': 1, 'slug': self.slug, 'ready': bool(ready), 'reason': str(reason)[:500],
            'checked_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'marker_age_seconds': round(now - self.marked_since, 1), 'grace_seconds': self.grace,
            'stopping': bool(ready) or expired})
        return bool(ready) or expired


def run_worker(workspace: Path, slug: str, deadline_utc: str, agent: str, python: str) -> int:
    workspace = workspace.resolve()
    directory = evidence_directory(workspace, slug)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'worker-host.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = dt.datetime.strptime(deadline_utc, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=dt.timezone.utc).timestamp()
        receipt = {'schema_version': 1, 'pid': os.getpid(), 'slug': slug,
                   'deadline_utc': deadline_utc, 'status': 'starting'}
        write_receipt(directory / 'worker-host.json', receipt)
        descendants = None
        handlers = {}
        deferred = []
        def interrupted(signum, _frame):
            raise InterruptedError(f'signal:{signum}')
        def defer(signum, _frame):
            # Cleanup and finalize must run to completion: stopping the runner and the
            # supervisor's early release can both signal this host while it cleans up.
            # Raising there turned a handoff-ready report into ``cleanup_error`` and an
            # inconclusive stub (native-stage2-timeline-a). Record instead of raising.
            deferred.append(signum)
        try:
            contract = json.loads((workspace / '.task-contract.json').read_text())
            plan = execution_plan(contract.get('policy', {}))
            if hashlib.sha256((workspace / 'TASK.md').read_bytes()).hexdigest() != contract.get('source_sha256'):
                raise ValueError('task bytes differ from compiled contract')
            if git(workspace, 'branch', '--show-current') != f'task/{slug}':
                raise ValueError('Humanize worker must stay on its dispatched task branch')
            if git(workspace, 'rev-parse', 'HEAD') != (workspace / '.task-base').read_text().strip():
                raise ValueError('Humanize worker must start at its dispatch base')
            if git(workspace, 'status', '--porcelain', '--untracked-files=no'):
                raise ValueError('Humanize worker must start with clean tracked inputs')
            if deadline <= time.time():
                raise ValueError('worker deadline expired before preparation')
            descendants = _Descendants()
            handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
            executor.prepare(workspace, python=python, agent=agent, **plan,
                             hours=(deadline - time.time()) / 3600,
                             dispatch_deadline=deadline, control_directory=directory)
            executor.start(workspace, control_directory=directory)
            gate = _HandoffGate(workspace, slug, directory)
            while True:
                descendants.capture()
                current = executor.status(workspace, control_directory=directory)
                receipt.update(status=current['status'], flow=plan['flow'])
                write_receipt(directory / 'worker-host.json', receipt)
                if not current['process_alive']:
                    break
                if gate.finished() or time.time() >= deadline:
                    break
                time.sleep(.2)
        except BaseException as exc:
            receipt.update(status='failed', error=type(exc).__name__, **error_detail(exc))
        finally:
            for sig in handlers:
                signal.signal(sig, defer)
            try:
                if descendants is not None:
                    descendants.capture()
                if (directory / 'manifest.json').exists():
                    current = executor.stop(workspace, control_directory=directory)
                    receipt['execution'] = current
                    receipt['stop_reason'] = current.get('stop_reason')
            except BaseException as exc:
                receipt.update(status='failed', cleanup_error=type(exc).__name__)
            finally:
                try:
                    if descendants is not None and descendants.close():
                        raise RuntimeError('Humanize descendants remain alive')
                except BaseException as exc:
                    receipt.update(status='failed', cleanup_error=type(exc).__name__)
                if deferred:
                    receipt['cleanup_signals'] = list(deferred)
                receipt['ended_at'] = time.time()
                write_receipt(directory / 'worker-host.json', receipt)
        try:
            report = finalize(workspace, slug, directory, receipt)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        if report['handoff_passed']:
            print(f'TASK-DONE {slug}')
            return 0
        print('Humanize handoff blocked; inspect its finalization receipt')
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--deadline', required=True)
    parser.add_argument('--agent', required=True)
    parser.add_argument('--python', required=True)
    args = parser.parse_args()
    return run_worker(args.workspace, args.slug, args.deadline, args.agent, args.python)


if __name__ == '__main__':
    raise SystemExit(main())
