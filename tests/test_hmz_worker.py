import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import datetime as dt

import pytest

from orchestrate.campaign import hmz_worker as worker
from orchestrate.campaign import handoff, worker_handoff
from orchestrate.campaign.collect import parse_front_matter


def repository(tmp_path, *, change_class='candidate', recipes=()):
    subprocess.run(['git', 'init', '-q', '-b', 'task/sample', str(tmp_path)], check=True)
    def git(*args):
        return subprocess.check_output(['git', '-C', str(tmp_path), *args], text=True).strip()
    git('config', 'user.name', 'Unit test')
    git('config', 'user.email', 'unit@example.invalid')
    (tmp_path / '.gitignore').write_text('/TASK.md\n/RESULT.md\n/.task-contract.json\n/runs/\n')
    (tmp_path / 'candidate.py').write_text('value = 0\n')
    git('add', '.gitignore', 'candidate.py')
    git('commit', '-qm', 'initial fixture')
    (tmp_path / '.task-base').write_text(git('rev-parse', 'HEAD'))
    (tmp_path / 'TASK.md').write_text('fixed task\n')
    (tmp_path / '.task-contract.json').write_text(json.dumps({
        'task_contract_version': 2,
        'source_sha256': hashlib.sha256((tmp_path / 'TASK.md').read_bytes()).hexdigest(),
        'policy': {'change_class': change_class, 'source_change_paths': [] if change_class == 'measurement' else ['candidate.py'],
                   'worker_executor': 'hmz_ralph_loop', 'recipe_ids': list(recipes)}}))
    return git, worker.evidence_directory(tmp_path, 'sample')


def test_fallback_keeps_gate_and_recipe_findings_unassessed(tmp_path):
    git, directory = repository(tmp_path, change_class='measurement', recipes=['sample-recipe'])
    before = git('rev-parse', 'HEAD')
    report = worker.finalize(tmp_path, 'sample', directory, {'status': 'failed', 'error': 'sk-test'})
    text = (tmp_path / 'RESULT.md').read_text()
    front = parse_front_matter(text)
    assert front['verdict'] == 'STOP' and front['gate'] == 'n/a'
    assert front['execution_inconclusive'] == 'true'
    assert 'recipe_outcomes' not in front
    assert 'sk-test' not in text
    assert text.rstrip().endswith('TASK-DONE sample')
    assert report['handoff_passed']
    assert 'unassessed' in report['handoff_reason']
    assert git('rev-parse', 'HEAD') == before


def test_valid_worker_draft_and_commits_are_kept(tmp_path):
    git, directory = repository(tmp_path)
    (tmp_path / 'candidate.py').write_text('value = 1\n')
    git('add', 'candidate.py')
    git('commit', '-qm', 'worker change')
    candidate = git('rev-parse', 'HEAD')
    (tmp_path / 'RESULT.md').write_text('---\nslug: sample\nverdict: STOP\ngate: n/a\n'
                                      'default_on: false\nwin_bar_met: false\nstrategic_merge: false\n---\n'
                                      'Agent conclusion and measured evidence stay here.\n')
    report = worker.finalize(tmp_path, 'sample', directory, {'status': 'returned'})
    assert report['used_worker_draft'] and report['handoff_passed']
    assert 'Agent conclusion' in (tmp_path / 'RESULT.md').read_text()
    assert git('rev-parse', 'HEAD') == candidate


def test_result_symlink_cannot_read_or_overwrite_an_external_file(tmp_path):
    git, directory = repository(tmp_path)
    private = tmp_path / 'private.txt'
    private.write_text('sk-test')
    (tmp_path / 'RESULT.md').symlink_to(private)
    worker.finalize(tmp_path, 'sample', directory, {'status': 'failed'})
    assert private.read_text() == 'sk-test'
    assert not (tmp_path / 'RESULT.md').is_symlink()
    assert 'sk-test' not in (tmp_path / 'RESULT.md').read_text()


def test_incomplete_cleanup_cannot_publish_a_valid_draft(tmp_path):
    git, directory = repository(tmp_path, change_class='measurement')
    (tmp_path / 'RESULT.md').write_text('---\nslug: sample\nverdict: WIN\ngate: PASS\n---\nTASK-DONE sample\n')
    report = worker.finalize(tmp_path, 'sample', directory, {'status': 'failed', 'cleanup_error': 'RuntimeError'})
    assert not report['used_worker_draft'] and not report['handoff_passed']
    assert parse_front_matter((tmp_path / 'RESULT.md').read_text())['verdict'] == 'STOP'


@pytest.mark.parametrize('changed', ['executor', 'dirty', 'commit', 'cleanup', 'verdict', 'gate', 'default_on'])
def test_inconclusive_exception_cannot_admit_other_results(tmp_path, changed):
    git, directory = repository(tmp_path, recipes=['sample-recipe'])
    report = worker.finalize(tmp_path, 'sample', directory, {'status': 'failed'})
    assert report['handoff_passed']
    result = tmp_path / 'RESULT.md'
    if changed == 'executor':
        contract = json.loads((tmp_path / '.task-contract.json').read_text())
        contract['policy']['worker_executor'] = 'spawn'
        (tmp_path / '.task-contract.json').write_text(json.dumps(contract))
    elif changed in {'dirty', 'commit'}:
        (tmp_path / 'candidate.py').write_text('value = 1\n')
        if changed == 'commit':
            git('add', 'candidate.py')
            git('commit', '-qm', 'worker candidate')
    else:
        old, new = {'cleanup': ('execution_cleanup_complete: true', 'execution_cleanup_complete: false'),
                    'verdict': ('verdict: STOP', 'verdict: WIN'),
                    'gate': ('gate: n/a', 'gate: PASS'),
                    'default_on': ('default_on: false', 'default_on: true')}[changed]
        result.write_text(result.read_text().replace(old, new))
    assert not handoff.inconclusive_humanize_stop(tmp_path, result.read_text())
    assert not worker_handoff.validate(tmp_path, 'sample')[0]


def test_changed_candidate_without_a_valid_conclusion_stays_blocked(tmp_path):
    git, directory = repository(tmp_path)
    (tmp_path / 'candidate.py').write_text('value = 1\n')
    git('add', 'candidate.py')
    git('commit', '-qm', 'unfinished candidate')
    report = worker.finalize(tmp_path, 'sample', directory, {'status': 'failed'})
    assert not report['handoff_passed']
    assert git('show', 'HEAD:candidate.py') == 'value = 1'


def test_host_always_cleans_descendants_after_stop_failure(tmp_path, monkeypatch):
    git, directory = repository(tmp_path)
    (tmp_path / 'tests').mkdir()
    calls = []
    class Descendants:
        def capture(self):
            calls.append('capture')
        def close(self):
            calls.append('close')
            return []
    def prepare(*args, **kwargs):
        assert kwargs['control_directory'] == directory
        assert kwargs['flow'] == 'ralph_loop'
        (directory / 'manifest.json').write_text('{}')
    monkeypatch.setattr(worker, '_Descendants', Descendants)
    monkeypatch.setattr(worker.executor, 'prepare', prepare)
    monkeypatch.setattr(worker.executor, 'start', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker.executor, 'status', lambda *args, **kwargs: {'process_alive': False, 'status': 'returned'})
    def stop(*args, **kwargs):
        raise RuntimeError('sk-test')
    monkeypatch.setattr(worker.executor, 'stop', stop)
    deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    assert worker.run_worker(tmp_path, 'sample', deadline, 'claude/model:xhigh', '/python') == 1
    assert calls[-1] == 'close'
    receipt = json.loads((directory / 'worker-host.json').read_text())
    assert receipt['cleanup_error'] == 'RuntimeError'
    assert 'sk-test' not in json.dumps(receipt)




@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGHUP])
def test_a_signal_during_cleanup_cannot_void_a_ready_handoff(tmp_path, monkeypatch, signum):
    # native-stage2-timeline-a: the handoff was ready, executor.stop() was stopping the runner,
    # a signal reached this host, InterruptedError became cleanup_error and finalize() refused
    # the draft. A signal during cleanup is now recorded, never raised.
    git, directory = repository(tmp_path, recipes=['sample-recipe'])
    (tmp_path / 'RESULT.md').write_text(MEASURED_STOP)
    class Descendants:
        def capture(self):
            pass
        def close(self):
            return []
    def prepare(*args, **kwargs):
        (directory / 'manifest.json').write_text('{}')
    def stop(*args, **kwargs):
        os.kill(os.getpid(), signum)
        return {'status': 'stopped', 'stop_reason': 'handoff_ready'}
    monkeypatch.setattr(worker, '_Descendants', Descendants)
    monkeypatch.setattr(worker.executor, 'prepare', prepare)
    monkeypatch.setattr(worker.executor, 'start', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker.executor, 'status', lambda *args, **kwargs: {'process_alive': False, 'status': 'returned'})
    monkeypatch.setattr(worker.executor, 'stop', stop)
    before = signal.getsignal(signum)
    deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    assert worker.run_worker(tmp_path, 'sample', deadline, 'claude/model:xhigh', '/python') == 0
    receipt = json.loads((directory / 'worker-host.json').read_text())
    assert 'cleanup_error' not in receipt and receipt['cleanup_signals'] == [int(signum)]
    final = json.loads((directory / 'finalization.json').read_text())
    assert final['used_worker_draft'] and final['handoff_passed'], final
    assert 'measured and did not hold' in (tmp_path / 'RESULT.md').read_text()
    assert signal.getsignal(signum) is before


def test_a_signal_while_the_flow_runs_still_interrupts_it(tmp_path, monkeypatch):
    git, directory = repository(tmp_path)
    class Descendants:
        def capture(self):
            pass
        def close(self):
            return []
    def prepare(*args, **kwargs):
        (directory / 'manifest.json').write_text('{}')
    def status(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return {'process_alive': True, 'status': 'running'}
    monkeypatch.setattr(worker, '_Descendants', Descendants)
    monkeypatch.setattr(worker.executor, 'prepare', prepare)
    monkeypatch.setattr(worker.executor, 'start', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker.executor, 'status', status)
    monkeypatch.setattr(worker.executor, 'stop', lambda *args, **kwargs: {'status': 'stopped'})
    deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    worker.run_worker(tmp_path, 'sample', deadline, 'claude/model:xhigh', '/python')
    receipt = json.loads((directory / 'worker-host.json').read_text())
    assert receipt['error'] == 'InterruptedError' and 'cleanup_error' not in receipt

MEASURED_STOP = ('---\nslug: sample\nverdict: STOP\ngate: n/a\ndefault_on: false\nwin_bar_met: false\n'
                 'strategic_merge: false\nrecipe_outcomes: sample-recipe=DID_NOT_HOLD\n'
                 'direction_outcome: TESTED_STOP\n---\nThe hypothesis was measured and did not hold.\n')


def test_measured_stop_on_an_unchanged_source_keeps_the_worker_conclusion(tmp_path):
    git, directory = repository(tmp_path, recipes=['sample-recipe'])
    base = git('rev-parse', 'HEAD')
    (tmp_path / 'RESULT.md').write_text(MEASURED_STOP)
    report = worker.finalize(tmp_path, 'sample', directory, {'status': 'stopped', 'stop_reason': 'signal:15'})
    assert report['used_worker_draft'] and report['handoff_passed'], report
    text = (tmp_path / 'RESULT.md').read_text()
    assert 'measured and did not hold' in text and 'execution_inconclusive' not in text
    assert git('rev-parse', 'HEAD') == base


@pytest.mark.parametrize('change', ['gate', 'outcome', 'default_on'])
def test_measured_stop_exception_stays_narrow(tmp_path, change):
    git, directory = repository(tmp_path, recipes=['sample-recipe'])
    old, new = {'gate': ('gate: n/a', 'gate: PASS'), 'outcome': ('TESTED_STOP', 'PARKED'),
                'default_on': ('default_on: false', 'default_on: true')}[change]
    (tmp_path / 'RESULT.md').write_text(MEASURED_STOP.replace(old, new) + 'TASK-DONE sample\n')
    base = git('rev-parse', 'HEAD')
    assert not handoff.unchanged_candidate_stop(tmp_path, 'sample', base, base, 'candidate')


def test_execution_plan_keeps_fixed_flows_and_takes_the_managers_own():
    from orchestrate.campaign.hmz_worker import execution_plan
    assert execution_plan({'worker_executor': 'hmz_flame_chase'}) == {'flow': 'flame_chase'}
    plan = execution_plan({'worker_executor': 'hmz', 'hmz_flow': 'tasks/flows/x.py',
                           'hmz_agents': {'lead': 'kimi'}, 'hmz_max_cost': 5.0,
                           'hmz_protect': ['/srv/trusted/baseline.json']})
    assert plan == {'flow': 'tasks/flows/x.py', 'agents': {'lead': 'kimi'}, 'max_cost': 5.0,
                    'protect': [Path('/srv/trusted/baseline.json')]}
    with pytest.raises(ValueError, match='Humanize executor'):
        execution_plan({'worker_executor': 'spawn'})


class _Clock:
    def __init__(self):
        self.now = 0.0
    def __call__(self):
        return self.now


def test_an_invalid_marker_keeps_the_agent_running_until_fixed(tmp_path):
    directory = tmp_path / 'humanize'
    directory.mkdir()
    (tmp_path / 'RESULT.md').write_text('---\nslug: sample\n===\nTASK-DONE sample\n')
    answers = iter([(False, 'RESULT front matter must declare recipe_outcomes'), (True, 'ready')])
    clock = _Clock()
    gate = worker._HandoffGate(tmp_path, 'sample', directory, clock=clock,
                               validate=lambda *a: next(answers), recheck=10, grace=1800)
    assert gate.finished() is False
    check = json.loads((directory / 'handoff-check.json').read_text())
    assert check['ready'] is False and 'recipe_outcomes' in check['reason'] and check['stopping'] is False
    clock.now = 5
    assert gate.finished() is False  # no re-check inside the interval
    clock.now = 11
    assert gate.finished() is True
    assert json.loads((directory / 'handoff-check.json').read_text())['ready'] is True


def test_an_unfixed_marker_stops_after_the_grace_period(tmp_path):
    directory = tmp_path / 'humanize'
    directory.mkdir()
    (tmp_path / 'RESULT.md').write_text('broken\nTASK-DONE sample\n')
    clock = _Clock()
    gate = worker._HandoffGate(tmp_path, 'sample', directory, clock=clock,
                               validate=lambda *a: (False, 'broken'), recheck=10, grace=30)
    assert gate.finished() is False
    clock.now = 29
    assert gate.finished() is False
    clock.now = 40
    assert gate.finished() is True
    assert json.loads((directory / 'handoff-check.json').read_text())['stopping'] is True


def test_no_marker_never_validates_and_a_removed_marker_resets(tmp_path):
    directory = tmp_path / 'humanize'
    directory.mkdir()
    calls = []
    clock = _Clock()
    gate = worker._HandoffGate(tmp_path, 'sample', directory, clock=clock,
                               validate=lambda *a: calls.append(1) or (False, 'x'), recheck=0, grace=30)
    assert gate.finished() is False and calls == []
    (tmp_path / 'RESULT.md').write_text('draft\nTASK-DONE sample\n')
    assert gate.finished() is False and gate.marked_since == 0.0
    (tmp_path / 'RESULT.md').write_text('draft without the marker\n')
    clock.now = 100
    assert gate.finished() is False and gate.marked_since is None


def test_a_raising_check_is_a_failed_check(tmp_path):
    directory = tmp_path / 'humanize'
    directory.mkdir()
    (tmp_path / 'RESULT.md').write_text('x\nTASK-DONE sample\n')
    def boom(*args):
        raise RuntimeError('sk-secret')
    gate = worker._HandoffGate(tmp_path, 'sample', directory, clock=_Clock(), validate=boom, recheck=0, grace=60)
    assert gate.finished() is False
    text = (directory / 'handoff-check.json').read_text()
    assert 'RuntimeError' in text and 'sk-secret' not in text


def test_failed_preparation_keeps_its_own_error_site_and_message(tmp_path, monkeypatch):
    git, directory = repository(tmp_path)
    class Descendants:
        def capture(self):
            pass
        def close(self):
            return []
    def prepare(*args, **kwargs):
        worker.executor.digest(tmp_path / 'missing-source')
    monkeypatch.setattr(worker, '_Descendants', Descendants)
    monkeypatch.setattr(worker.executor, 'prepare', prepare)
    deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    worker.run_worker(tmp_path, 'sample', deadline, 'claude/model:xhigh', '/python')
    receipt = json.loads((directory / 'worker-host.json').read_text())
    assert receipt['error'] == 'FileNotFoundError'
    assert any(site.startswith('orchestrate/campaign/hmz_executor.py:') for site in receipt['error_frames'])
    assert 'error_message' not in receipt  # raised inside pathlib, not EngineTailor code


def test_error_detail_keeps_own_messages_only():
    from orchestrate.campaign.hmz_runtime import error_detail
    try:
        worker.execution_plan({'worker_executor': 'not-an-executor'})
    except Exception as exc:  # noqa: BLE001
        own = error_detail(exc)
    assert own['error_frames'] and own['error_frames'][-1].startswith('orchestrate/campaign/hmz_worker.py:')
    assert 'error_message' in own
    try:
        json.loads('{remote body with sk-secret')
    except ValueError as exc:
        foreign = error_detail(exc)
    assert 'error_message' not in foreign and 'sk-secret' not in json.dumps(foreign)
