"""Shared trusted request transport for bounded device jobs.

Target adapters own commands, request budgets and acceptance. This module owns
one consumer, immutable request identities and transport receipts. A returned
process is never an acceptance verdict.
"""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import tempfile
import time
import sys
from typing import Callable

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'orchestrate'


SCRIPT = Path(__file__).resolve()
QUEUE_DIRECTORY = Path('/tmp').resolve()


@dataclass(frozen=True)
class Inbox:
    requests: Path
    receipts: Path
    binding: Path | None = None
    role: str = 'worker'
    binding_sha256: str | None = None


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.receipt-', delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def read_request(path: Path) -> tuple[dict, str]:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            raise ValueError('invalid request file')
        raw = stream.read(4097)
    if len(raw) > 4096:
        raise ValueError('request exceeds byte limit')
    request = json.loads(raw)
    if (not isinstance(request, dict) or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', path.stem)
            or request.get('id') != path.stem):
        raise ValueError('request id must match filename')
    return request, hashlib.sha256(raw).hexdigest()


def serve(*, control: Path, inboxes: Callable[[], list[Inbox]],
          process: Callable[[Inbox, dict, str], dict], closed: Callable[[], str | None],
          deadline: float, poll_seconds: float = 2) -> None:
    """Extracted image-service loop; existing reservations never authorize redraw."""
    control.mkdir(parents=True, exist_ok=True)
    with (control / 'owner.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(control / 'status.json', {'status': 'running', 'pid': os.getpid(), 'deadline': deadline})
        reason = None
        try:
            while not (reason := closed()):
                for inbox in inboxes():
                    inbox.requests.mkdir(parents=True, exist_ok=True)
                    inbox.receipts.mkdir(parents=True, exist_ok=True)
                    for path in sorted(inbox.requests.glob('*.json')):
                        if reason := closed():
                            break
                        receipt = inbox.receipts / (path.stem + '.json')
                        if receipt.exists():
                            continue
                        outcome = {'request_path': str(path), 'started_at': time.time(), 'status': 'reserved'}
                        write(receipt, outcome)
                        try:
                            request, digest = read_request(path)
                            outcome['request_sha256'] = digest
                            outcome.update(process(inbox, request, digest))
                        except Exception as exc:
                            # Remote or subprocess exceptions can contain credentials.
                            outcome.update(status='failed', error=type(exc).__name__)
                            if isinstance(exc, InterruptedError):
                                reason = 'interrupted'
                        finally:
                            outcome['finished_at'] = time.time()
                            write(receipt, outcome)
                        if reason:
                            break
                    if reason:
                        break
                if reason:
                    break
                time.sleep(poll_seconds)
        except InterruptedError:
            reason = 'interrupted'
        finally:
            write(control / 'status.json', {'status': reason or 'stopped', 'pid': os.getpid(), 'deadline': deadline})


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()




def register(*, directory: Path, campaign: str, slug: str, repository: Path, worktree: Path,
             base_commit: str, task_bytes: bytes, contract: dict, locks: list[str],
             deadline: float, verification_deadline: float, environment: dict[str, str]) -> dict:
    """Publish controller-owned authority before starting a CPU author."""
    from .campaign.agent_profile import ENV_KEYS
    if not locks or any(not Path(path).is_absolute() for path in locks):
        raise ValueError('measurement queue requires explicit absolute device locks')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', campaign) or '..' in campaign:
        raise ValueError('invalid measurement campaign')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', slug) or '..' in slug:
        raise ValueError('invalid measurement task slug')
    plan = contract.get('policy', {}).get('measurement_queue')
    if not plan:
        raise ValueError('queue author requires a compiled measurement_plan')
    if contract.get('policy', {}).get('change_class') not in {'candidate', 'measurement'}:
        raise ValueError('queue does not admit protected infrastructure tasks')
    if (not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > time.time()
                for value in (deadline, verification_deadline)) or deadline > verification_deadline):
        raise ValueError('queue requires original unexpired worker/verification deadlines')
    # The immutable dispatch base must carry the prospective plan. A worker
    # cannot replace it with an untracked artifact or manufacture new allowance.
    raw_plan = subprocess.check_output(['git', '-C', str(repository), 'show', f'{base_commit}:{plan["path"]}'])
    if hashlib.sha256(raw_plan).hexdigest() != plan['sha256']:
        raise ValueError('measurement plan differs from the immutable dispatch base')
    if hashlib.sha256(task_bytes).hexdigest() != contract.get('source_sha256'):
        raise ValueError('measurement task bytes differ from the compiled contract')
    canonical_locks = sorted({str(Path(path).expanduser().resolve()) for path in locks})
    identity = hashlib.sha256(json.dumps(canonical_locks).encode()).hexdigest()[:20]
    root = QUEUE_DIRECTORY / f'enginetailor-measurements-{os.getuid()}-{identity}'
    contract_bytes = (json.dumps(contract, indent=2, sort_keys=True) + '\n').encode()
    binding = {'schema_version': 1, 'campaign': campaign, 'slug': slug,
               'controller': str(repository.resolve()), 'worktree': str(worktree.resolve()),
               'base_commit': base_commit, 'contract': contract,
               'task_sha256': hashlib.sha256(task_bytes).hexdigest(),
               'contract_sha256': hashlib.sha256(contract_bytes).hexdigest(),
               'deadline': deadline, 'verification_deadline': verification_deadline,
               'locks': canonical_locks, 'queue_root': str(root),
               'accelerator_lock': str(Path(locks[0]).expanduser().resolve()),
               'environment': {key: value for key, value in environment.items() if key not in ENV_KEYS}}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'binding.json'
    if path.exists():
        if json.loads(path.read_text()) != binding:
            raise ValueError('measurement binding already exists with a different authority')
    else:
        (directory / 'TASK.md').write_bytes(task_bytes)
        (directory / 'task-contract.json').write_bytes(contract_bytes)
        write(path, binding)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    registration = root / 'registrations' / (hashlib.sha256(str(path.resolve()).encode()).hexdigest() + '.json')
    write(registration, {'binding': str(path.resolve()), 'sha256': digest})
    return {'binding': str(path.resolve()), 'sha256': digest, 'root': str(root)}


def read_binding(reference: dict) -> dict:
    path = Path(reference['binding'])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('measurement binding bytes changed')
    binding = json.loads(raw)
    for name, key in (('TASK.md', 'task_sha256'), ('task-contract.json', 'contract_sha256')):
        if hashlib.sha256((path.parent / name).read_bytes()).hexdigest() != binding[key]:
            raise ValueError('measurement dispatch snapshot changed')
    return binding


def validate_author(reference: dict, *, contract: dict, workspace: Path, slug: str, base: str) -> None:
    binding = read_binding(reference)
    if (not contract.get('policy', {}).get('measurement_queue')
            or binding['contract'] != contract or binding['slug'] != slug or binding['base_commit'] != base
            or Path(binding['worktree']) != workspace.resolve()):
        raise ValueError('queue author differs from its exact dispatch binding')


def reserve_request(directory: Path, binding: dict, *, role: str, request: dict, digest: str,
                    deadline_cap: float | None = None) -> dict:
    """Consume a fixed allowance once; failed or interrupted jobs stay spent."""
    if role not in {'worker', 'verification'}:
        raise ValueError('unsupported measurement request role')
    if set(request) != {'id', 'action', 'candidate'}:
        raise ValueError('measurement requests accept only id, action and candidate')
    if (not isinstance(request['id'], str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', request['id'])
            or not isinstance(request['candidate'], str) or not re.fullmatch('[0-9a-f]{40}', request['candidate'])):
        raise ValueError('measurement requires a bounded request ID and exact commit')
    plan = binding['contract']['policy']['measurement_queue']
    budget = plan['worker' if role == 'worker' else 'verification']
    if role == 'verification':
        if request['action'] != 'verify':
            raise ValueError('controller verification permits only the registered verifier')
        job = {'model_requests': budget['model_requests'], 'timeout_seconds': budget['timeout_seconds']}
    else:
        if not isinstance(request['action'], str) or request['action'] not in plan['jobs']:
            raise ValueError('undeclared measurement action')
        job = plan['jobs'][request['action']]
    deadline = binding['deadline' if role == 'worker' else 'verification_deadline']
    if deadline_cap is not None:
        if role != 'verification' or not math.isfinite(deadline_cap):
            raise ValueError('only controller verification can shorten its deadline')
        deadline = min(deadline, deadline_cap)
    if time.time() >= deadline:
        raise TimeoutError('original measurement request deadline expired')
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger_path = directory / 'charges.json'
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {'worker': {}, 'verification': {}}
        charges = ledger[role]
        if request['id'] in charges:
            raise FileExistsError('measurement request already reserved; no redraw')
        if (len(charges) >= budget['request_limit']
                or sum(row['model_requests'] for row in charges.values()) + job['model_requests'] > budget['model_request_limit']
                or role == 'worker' and sum(row['action'] == request['action'] for row in charges.values()) >= job['request_limit']):
            raise ValueError('measurement request allowance exhausted')
        charge = {'id': request['id'], 'action': request['action'], 'candidate': request['candidate'],
                  'request_sha256': digest, 'model_requests': job['model_requests'],
                  'deadline': min(deadline, time.time() + job['timeout_seconds']), 'reserved_at': time.time()}
        charges[request['id']] = charge
        write(ledger_path, ledger)
        return charge


def job_directory(binding: dict, role: str, request_id: str) -> Path:
    if role not in {'worker', 'verification'} or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', request_id):
        raise ValueError('invalid measurement job identity')
    return Path(binding['worktree']) / 'runs' / binding['slug'] / 'measurements' / role / request_id


def _reference(inbox: Inbox) -> dict:
    return {'binding': str(inbox.binding), 'sha256': inbox.binding_sha256}


def _run_request(inbox: Inbox, request: dict, digest: str) -> dict:
    from .measurement_job import SCRIPT as JOB_SCRIPT, recover_group
    reference = _reference(inbox)
    binding = read_binding(reference)
    parent = inbox.binding.parent
    if (parent / 'closed.json').exists() or (inbox.role == 'worker' and (parent / 'worker-sealed.json').exists()):
        return {'status': 'cancelled', 'binding_sha256': reference['sha256']}
    context = (json.loads((parent / ('verification-' + request['id'] + '.json')).read_text())
               if inbox.role == 'verification' else None)
    charge = reserve_request(parent, binding, role=inbox.role, request=request, digest=digest,
                             deadline_cap=context.get('verification_deadline_unix') if context else None)
    directory = job_directory(binding, inbox.role, request['id'])
    directory.mkdir(parents=True, exist_ok=False)
    record = {'reference': reference, 'role': inbox.role, 'request': request,
              'request_sha256': digest, 'charge': charge}
    if inbox.role == 'verification':
        record['verification_task'] = context
    path = directory / 'job.json'
    write(path, record)
    with (directory / 'guardian.log').open('w') as log:
        guardian = subprocess.Popen([sys.executable, str(JOB_SCRIPT), '--record', str(path)],
            stdin=subprocess.PIPE, stdout=log, stderr=log, start_new_session=True)
        try:
            # The child cannot launch until this durable process ownership exists.
            write(directory / 'guardian.json', {'pid': guardian.pid, 'record': str(path)})
            guardian.stdin.write(b'1')
            guardian.stdin.close()
            try:
                guardian.wait(timeout=max(0, charge['deadline'] - time.time()) + 8)
            except subprocess.TimeoutExpired:
                # Reconcile the guardian's terminal cleanup below even when
                # the coordinator's own bounded wait expires first.
                pass
        finally:
            if guardian.poll() is None:
                guardian.terminate()
                try:
                    guardian.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    guardian.kill()
                    guardian.wait(timeout=2)
    outcome_path = directory / 'execution.json'
    if not outcome_path.exists():
        clean = recover_group(directory)
        return {'status': 'interrupted' if clean else 'reserved', 'cleanup_complete': clean,
                'binding_sha256': reference['sha256'],
                'request_sha256': digest, 'model_requests_charged': charge['model_requests']}
    outcome = json.loads(outcome_path.read_text())
    if not outcome.get('cleanup_complete'):
        clean = recover_group(directory)
        outcome.update(status='failed' if clean else 'reserved', cleanup_complete=clean)
    return outcome | {'directory': str(directory)}


def _registrations(root: Path) -> list[tuple[dict, dict]]:
    bindings = []
    for path in sorted((root / 'registrations').glob('*.json')):
        reference = json.loads(path.read_text())
        binding = read_binding(reference)
        if Path(binding['queue_root']) != root:
            raise ValueError('measurement binding belongs to another lock domain')
        bindings.append((reference, binding))
    return bindings


def _reconcile(inbox: Inbox, binding: dict) -> bool:
    """Recover terminal receipts without rerunning a spent request after a crash."""
    from .measurement_job import recover_group
    blocked = False
    for receipt in inbox.receipts.glob('*.json'):
        outcome = json.loads(receipt.read_text())
        if outcome.get('status') != 'reserved' and outcome.get('cleanup_complete') is not False:
            continue
        directory = job_directory(binding, inbox.role, receipt.stem)
        execution = directory / 'execution.json'
        if execution.exists():
            result = json.loads(execution.read_text())
            if not result.get('cleanup_complete'):
                if not recover_group(directory):
                    blocked = True
                    continue
                result.update(cleanup_complete=True, cleanup_reconciled=True)
            write(receipt, outcome | result | {'directory': str(directory), 'finished_at': time.time()})
            continue
        guardian_file = directory / 'guardian.json'
        if guardian_file.exists():
            guardian = json.loads(guardian_file.read_text())
            process = subprocess.run(['ps', '-p', str(guardian['pid']), '-o', 'command='], capture_output=True, text=True)
            if process.returncode == 0 and guardian['record'] in process.stdout:
                blocked = True
                continue
            if not recover_group(directory):
                blocked = True
                continue
        # Without an acknowledgment the guardian received EOF and launched no
        # model. A spent reservation still cannot become another model draw.
        write(receipt, outcome | {'status': 'interrupted', 'finished_at': time.time(),
                                  'binding_sha256': inbox.binding_sha256})
    return blocked


def run_service(root: Path) -> None:
    def inboxes():
        result = []
        blocked = False
        for reference, binding in _registrations(root):
            parent = Path(reference['binding']).parent
            for role in ('worker', 'verification'):
                inbox = Inbox(parent / 'requests' / role, parent / 'receipts' / role,
                              Path(reference['binding']), role, reference['sha256'])
                inbox.receipts.mkdir(parents=True, exist_ok=True)
                blocked |= _reconcile(inbox, binding)
                result.append(inbox)
        return [] if blocked else result
    def closed():
        active = [binding for reference, binding in _registrations(root)
                  if not (Path(reference['binding']).parent / 'closed.json').exists()
                  and time.time() < binding['verification_deadline']]
        return None if active else 'deadline_reached'
    def interrupted(_signum, _frame):
        raise InterruptedError('measurement queue stopped')
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, interrupted)
    bindings = _registrations(root)
    serve(control=root / 'control', inboxes=inboxes, process=_run_request, closed=closed,
          deadline=max((binding['verification_deadline'] for _, binding in bindings), default=time.time()))


def ensure_service(reference: dict) -> None:
    binding = read_binding(reference)
    root = Path(binding['queue_root'])
    control = root / 'control'
    control.mkdir(parents=True, exist_ok=True)
    with (control / 'owner.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    with (control / 'host.log').open('a') as log:
        subprocess.Popen([sys.executable, str(SCRIPT), 'serve', '--root', str(root)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    until = min(binding['verification_deadline'], time.time() + 5)
    while time.time() < until:
        with (control / 'owner.lock').open('a') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
        time.sleep(.05)
    raise RuntimeError('measurement queue did not become ready')


def request(reference: dict, *, request_id: str, action: str, candidate: str,
            verification_task: dict | None = None) -> dict:
    binding = read_binding(reference)
    role = 'verification' if verification_task is not None else 'worker'
    parent = Path(reference['binding']).parent
    payload = {'id': request_id, 'action': action, 'candidate': candidate}
    def checked(outcome):
        if outcome.get('status') == 'returned':
            directory = job_directory(binding, role, request_id)
            if (outcome.get('candidate') != candidate or outcome.get('binding_sha256') != reference['sha256']
                    or outcome.get('request_sha256') != hashlib.sha256(raw).hexdigest()
                    or not outcome.get('cleanup_complete') or not outcome.get('inputs_checked_under_lock')
                    or not outcome.get('outputs_checked_under_lock')
                    or outcome.get('evidence') != {name: file_digest(directory / name) for name in ('output.log', 'job.json')}):
                raise ValueError('measurement receipt or evidence binding changed')
        return outcome
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', request_id):
        raise ValueError('invalid measurement request ID')
    path = parent / 'requests' / role / (request_id + '.json')
    raw = (json.dumps(payload, indent=2) + '\n').encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('measurement request ID already binds different bytes')
    if verification_task is not None:
        context = parent / ('verification-' + request_id + '.json')
        if context.exists() and json.loads(context.read_text()) != verification_task:
            raise ValueError('verification ID already binds another dispatch context')
        write(context, verification_task)
    if not path.exists():
        write(path, payload)
    receipt = parent / 'receipts' / role / (request_id + '.json')
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior.get('status') != 'reserved':
            if prior.get('request_sha256') not in {None, hashlib.sha256(raw).hexdigest()}:
                raise ValueError('measurement receipt binds different request bytes')
            return checked(prior)
    ensure_service(reference)
    deadline = binding['verification_deadline' if role == 'verification' else 'deadline']
    checked_at = time.monotonic()
    while time.time() < deadline:
        if receipt.exists():
            outcome = json.loads(receipt.read_text())
            if outcome.get('status') != 'reserved':
                if outcome.get('request_sha256') not in {None, hashlib.sha256(raw).hexdigest()}:
                    raise ValueError('measurement receipt binds different request bytes')
                return checked(outcome)
        if time.monotonic() - checked_at >= 1:
            ensure_service(reference)
            checked_at = time.monotonic()
        time.sleep(.1)
    raise TimeoutError('original task deadline reached waiting for measurement')


def seal(reference: dict, *, terminal: bool = False) -> None:
    binding = read_binding(reference)
    parent = Path(reference['binding']).parent
    write(parent / ('closed.json' if terminal else 'worker-sealed.json'), {'at': time.time()})
    if terminal:
        write(parent / 'worker-sealed.json', {'at': time.time()})
    for path in (Path(binding['worktree']) / 'runs' / binding['slug'] / 'measurements' / 'worker').glob('*/job.json'):
        write(path.parent / 'cancel.json', {'at': time.time()})


def run_verification(reference: dict, task: dict, candidate: str) -> subprocess.CompletedProcess:
    binding = read_binding(reference)
    if task.get('verify_env') != binding['environment']:
        raise ValueError('queue verifier environment differs from its dispatch binding')
    if str(Path(task.get('accelerator_lock', '')).resolve()) != binding['accelerator_lock']:
        raise ValueError('queue verifier lock differs from its dispatch binding')
    seal(reference)
    identity = task.get('verification_request_id') or 'verify-' + candidate[:12]
    outcome = request(reference, request_id=identity, action='verify', candidate=candidate, verification_task=task)
    directory = job_directory(binding, 'verification', identity)
    path = directory / 'output.log'
    output = path.read_text() if path.exists() else 'queue verification: ' + str(outcome.get('error', outcome['status']))
    green = (outcome.get('status') == 'returned' and outcome.get('exit_code') == 0
             and outcome.get('cleanup_complete') and outcome.get('inputs_checked_under_lock')
             and outcome.get('outputs_checked_under_lock'))
    return subprocess.CompletedProcess(['queue', 'verify', binding['slug']], 0 if green else 1, output, '')


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'request', 'validate-author'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--id')
    parser.add_argument('--job')
    parser.add_argument('--candidate')
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--slug')
    parser.add_argument('--base')
    args = parser.parse_args()
    try:
        if args.action == 'serve':
            run_service(args.root)
        else:
            reference = {'binding': os.environ['ENGINETAILOR_MEASUREMENT_BINDING'],
                         'sha256': os.environ['ENGINETAILOR_MEASUREMENT_BINDING_SHA256']}
            if args.action == 'validate-author':
                validate_author(reference, contract=json.loads(args.contract.read_text()), workspace=args.workspace,
                                slug=args.slug, base=args.base)
                return 0
            outcome = request(reference, request_id=args.id, action=args.job, candidate=args.candidate)
            print(json.dumps(outcome))
            return 0 if outcome['status'] == 'returned' else 1
    except Exception as exc:
        print('Measurement queue failed: ' + type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
