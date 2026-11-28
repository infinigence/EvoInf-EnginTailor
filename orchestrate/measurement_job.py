"""Fresh measurement jobs, source binding and real process-group cleanup."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Callable

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'orchestrate'

from .measurement_queue import file_digest, job_directory, read_binding, write

SCRIPT = Path(__file__).resolve()


def _git(repository: str | Path, *arguments: str) -> str:
    return subprocess.check_output(['git', '-C', str(repository), *arguments], text=True).strip()



def _source_ready(binding: dict, candidate: str, *, verification_task: dict | None = None) -> None:
    from .campaign import commit_pin, handoff
    worktree = Path(binding['worktree'])
    _task_inputs_ready(binding)
    if verification_task is not None:
        if (verification_task.get('base_commit') != binding['base_commit']
                or Path(verification_task.get('worktree', '')).resolve() != worktree):
            raise ValueError('queue verification differs from its dispatched source identity')
        good, reason = commit_pin.validate_task_material(verification_task)
        selected, error = commit_pin.validate_candidate(verification_task, binding['slug'])
        clean, dirty = handoff.worktree_inputs_clean(worktree)
        if not good or selected != candidate or not clean:
            raise ValueError('verification input binding failed: ' + (reason or error or dirty))
        return
    if _git(worktree, 'rev-parse', candidate + '^{commit}') != candidate:
        raise ValueError('measurement candidate does not resolve exactly')
    for first, last in ((binding['base_commit'], candidate), (candidate, 'task/' + binding['slug'])):
        if subprocess.run(['git', '-C', str(worktree), 'merge-base', '--is-ancestor', first, last],
                          capture_output=True).returncode:
            raise ValueError('measurement candidate is outside the dispatched task history')
    policy = binding['contract']['policy']
    valid, reason = handoff.change_scope_clean(worktree, binding['base_commit'], candidate,
        change_class=policy['change_class'], source_change_paths=policy['source_change_paths'])
    if not valid:
        raise ValueError(reason)



def _group_alive(pid: int) -> bool:
    """Zombies have released memory and descriptors; other group members have not."""
    result = subprocess.run(['ps', '-axo', 'pgid=,stat='], capture_output=True, text=True, check=True)
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == str(pid) and not fields[1].startswith('Z'):
            return True
    return False



def _task_source_ready(binding: dict, candidate: str) -> None:
    from .campaign.handoff import worktree_inputs_clean
    _task_inputs_ready(binding)
    clean, _reason = worktree_inputs_clean(Path(binding['worktree']))
    if _git(binding['worktree'], 'rev-parse', 'HEAD') != candidate or not clean:
        raise ValueError('task source changed during its canonical-path measurement')


def _task_inputs_ready(binding: dict) -> None:
    for name, key in (('TASK.md', 'task_sha256'), ('.task-contract.json', 'contract_sha256')):
        if file_digest(Path(binding['worktree']) / name) != binding[key]:
            raise ValueError('measurement task inputs changed from dispatch')



def process_identity(pid: int) -> str:
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'lstart=,command='], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ''



def recover_group(directory: Path) -> bool:
    """Reap only the exact recorded child; uncertain ownership blocks admission."""
    path = directory / 'active.json'
    if not path.exists():
        return True
    active = json.loads(path.read_text())
    pid = active['pid']
    if pid is None:
        return True
    if not _group_alive(pid):
        return True
    if not active.get('identity') or process_identity(pid) != active['identity']:
        return False
    for number in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, number)
        except ProcessLookupError:
            pass
        until = time.monotonic() + 1
        while _group_alive(pid) and time.monotonic() < until:
            time.sleep(.02)
        if not _group_alive(pid):
            return True
    return False



def _finish_group(process: subprocess.Popen) -> None:
    for number in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, number)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            continue
        if not _group_alive(process.pid):
            return
    until = time.monotonic() + 2
    while _group_alive(process.pid) and time.monotonic() < until:
        time.sleep(.02)
    if _group_alive(process.pid):
        raise RuntimeError('measurement descendants did not stop')



def run_command(command: list[str], *, directory: Path, identity: str, deadline: float,
                environment: dict | None = None, cwd: Path | None = None,
                descriptors: tuple[int, ...] = (), before_wait: Callable[[], None] = lambda: None,
                active_path: Path | None = None, log_path: Path | None = None,
                launch_metadata: Callable[[int], dict] = lambda pid: {}) -> int:
    """One extracted process-group runner for the queue and image transport."""
    active_path = active_path or directory / 'active.json'
    log_path = log_path or directory / 'output.log'
    with log_path.open('w') as log:
        process = subprocess.Popen(command, cwd=cwd, env=environment, stdout=log,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=descriptors, start_new_session=True)
        clean = False
        metadata = {}
        try:
            metadata = launch_metadata(process.pid)
            write(active_path, {'pid': process.pid, 'id': identity, 'deadline': deadline,
                                **metadata})
            while True:
                before_wait()
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError('measurement action deadline reached')
                try:
                    return process.wait(timeout=min(.2, remaining))
                except subprocess.TimeoutExpired:
                    continue
        finally:
            handlers = ({number: signal.signal(number, signal.SIG_IGN) for number in
                         (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
                        if threading.current_thread() is threading.main_thread() else {})
            try:
                _finish_group(process)
                clean = True
            finally:
                for number, handler in handlers.items():
                    signal.signal(number, handler)
                write(active_path, {**metadata, 'pid': None if clean else process.pid, 'id': identity,
                                    'finished': time.time(), 'cleanup_complete': clean})


def _release_checkout(binding: dict, checkout: Path) -> bool:
    """Remove our tracked source copy only; preserve any unexpected job data."""
    if not checkout.exists() or checkout == Path(binding['worktree']):
        return True
    unknown = set()
    for selection in (['--others', '--exclude-standard'], ['--others', '--ignored', '--exclude-standard']):
        unknown.update(_git(checkout, 'ls-files', *selection).splitlines())
    sidecars = {'TASK.md', '.task-contract.json', '.task-base'}
    if any(name not in sidecars and '__pycache__' not in Path(name).parts and not name.endswith('.pyc') for name in unknown):
        return False
    result = subprocess.run(['git', '-C', binding['worktree'], 'worktree', 'remove', str(checkout)],
                            capture_output=True, text=True)
    return result.returncode == 0



def execute_job(record_path: Path) -> int:
    """Fresh job guardian. It owns locks, source binding and descendant cleanup."""
    from .lock_run import acquired_locks
    from .campaign import handoff
    record = json.loads(record_path.read_text())
    binding = read_binding(record['reference'])
    role, request = record['role'], record['request']
    directory = job_directory(binding, role, request['id'])
    if record_path.resolve() != (directory / 'job.json').resolve():
        raise ValueError('measurement job record escaped its bound directory')
    charge = json.loads((Path(record['reference']['binding']).parent / 'charges.json').read_text())[role][request['id']]
    if (charge != record['charge'] or charge['request_sha256'] != record['request_sha256']
            or any(charge[key] != request[key] for key in ('id', 'action', 'candidate'))):
        raise ValueError('measurement job has no exact spent reservation')
    # Even an accidental invocation of the internal guardian cannot redraw an
    # existing request. A failed start consumes the same prospective allowance.
    with (directory / 'execution-claimed').open('x') as claim:
        claim.write(str(os.getpid()) + '\n')
        claim.flush()
        os.fsync(claim.fileno())
    parent_descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(parent_descriptor)
    finally:
        os.close(parent_descriptor)
    outcome = {'status': 'failed', 'candidate': request['candidate'], 'role': role,
               'request_sha256': record['request_sha256'], 'binding_sha256': record['reference']['sha256'],
               'pid': os.getpid(), 'started_at': time.time(), 'model_requests_charged': charge['model_requests'],
               'cleanup_complete': True}
    checkout = directory / 'checkout'
    task_source = False
    handlers = {}
    interrupted_signal = None
    def interrupted(signum, _frame):
        nonlocal interrupted_signal
        interrupted_signal = signum
    try:
        with acquired_locks(binding['locks'], deadline=charge['deadline']) as descriptors:
            verification_task = record.get('verification_task') if role == 'verification' else None
            if role == 'verification' and verification_task is None:
                raise ValueError('controller verification requires its exact dispatch record')
            _source_ready(binding, request['candidate'], verification_task=verification_task)
            outcome['inputs_checked_under_lock'] = True
            env = {key: value for key, value in os.environ.items()
                   if key not in {'PYTHONPATH', 'PYTHONHOME', 'PYTHONOPTIMIZE'} and not key.startswith('GIT_')}
            from .campaign.agent_profile import ENV_KEYS
            for key in ENV_KEYS:
                env.pop(key, None)
            env.update(binding['environment'])
            # A measured command runs with the frozen checkout as its cwd, so
            # CPython would drop __pycache__/*.pyc beside the sources it imports.
            # Those land under a source directory, and the post-run check below
            # rejects any untracked source input -- the job would fail its own
            # cleanliness check for the bytecode it just wrote. Keep the
            # checkout clean at the source instead of teaching the check to
            # tolerate dirt: this check is what proves the measured bytes are
            # the dispatched bytes.
            env['PYTHONDONTWRITEBYTECODE'] = '1'
            env['ENGINETAILOR_ACCELERATOR_LOCK'] = binding['accelerator_lock']
            env['ENGINETAILOR_MEASUREMENT_LOCKS'] = json.dumps(binding['locks'])
            env['ENGINETAILOR_MEASUREMENT_OUTPUT'] = str(directory)
            if role == 'verification':
                command = ['bash', str(Path(binding['controller']) / 'orchestrate/verify.sh'), binding['slug']]
                cwd = Path(binding['controller'])
            else:
                job = binding['contract']['policy']['measurement_queue']['jobs'][request['action']]
                task_source = job.get('source_policy', 'frozen') == 'task'
                if task_source:
                    _task_source_ready(binding, request['candidate'])
                    checkout = Path(binding['worktree'])
                else:
                    subprocess.run(['git', '-C', binding['worktree'], 'worktree', 'add', '--detach',
                                    str(checkout), request['candidate']], check=True, capture_output=True)
                    parent = Path(record['reference']['binding']).parent
                    (checkout / 'TASK.md').write_bytes((parent / 'TASK.md').read_bytes())
                    (checkout / '.task-contract.json').write_bytes((parent / 'task-contract.json').read_bytes())
                    (checkout / '.task-base').write_text(binding['base_commit'] + '\n')
                    (directory / 'source.diff').write_bytes(subprocess.check_output(['git', '-C', binding['worktree'],
                        'diff', '--binary', binding['base_commit'], request['candidate']]))
                replacements = {'{candidate}': request['candidate'], '{round}': request['id'],
                                '{workspace}': str(checkout), '{output}': str(directory)}
                command = [replacements.get(word, word) for word in job['argv']]
                command = [env['ENGINETAILOR_PYTHON'] if word == 'python' else word for word in command]
                if len(command) > 1 and command[1].startswith(('orchestrate/', 'scripts/')):
                    command[1] = str(Path(binding['controller']) / command[1])
                cwd = checkout
            handlers = {number: signal.signal(number, interrupted) for number in
                        (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
            def check_cancel():
                if interrupted_signal is not None or (directory / 'cancel.json').exists():
                    raise InterruptedError('measurement cancelled')
            outcome['cleanup_complete'] = False
            try:
                code = run_command(command, directory=directory, identity=request['id'],
                    deadline=charge['deadline'], environment=env, cwd=cwd, descriptors=descriptors,
                    before_wait=check_cancel,
                    launch_metadata=lambda pid: {'guardian': os.getpid(), 'identity': process_identity(pid)})
            finally:
                active = directory / 'active.json'
                if active.exists():
                    outcome['cleanup_complete'] = json.loads(active.read_text()).get('cleanup_complete', False)
            if time.time() >= charge['deadline']:
                raise TimeoutError('measurement cleanup exceeded its original deadline')
            outcome['exit_code'] = code
            if role == 'verification':
                _source_ready(binding, request['candidate'], verification_task=verification_task)
            elif task_source:
                _task_source_ready(binding, request['candidate'])
            else:
                clean, reason = handoff.worktree_inputs_clean(checkout)
                if _git(checkout, 'rev-parse', 'HEAD') != request['candidate'] or not clean:
                    raise ValueError('frozen measurement source changed: ' + reason)
            outcome['outputs_checked_under_lock'] = True
            outcome['evidence'] = {name: file_digest(directory / name) for name in ('output.log', 'job.json')}
            outcome['status'] = 'returned' if code == 0 else 'failed'
    except BaseException as exc:
        outcome.update(status='failed', error=type(exc).__name__)
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
        if role == 'worker' and not task_source:
            try:
                outcome['checkout_released'] = _release_checkout(binding, checkout)
            except (OSError, subprocess.SubprocessError):
                outcome['checkout_released'] = False
        outcome['finished_at'] = time.time()
        write(directory / 'execution.json', outcome)
    return 0 if outcome['status'] == 'returned' else 1



def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    args = parser.parse_args()
    try:
        if sys.stdin.buffer.read(1) != b'1':
            return 1
        return execute_job(args.record)
    except Exception as exc:
        print('Measurement guardian failed: ' + type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
