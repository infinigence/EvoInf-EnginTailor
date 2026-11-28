import json
from unittest.mock import patch

import pytest
from orchestrate.round_progress import record, record_owner_decision, read_records, summarize
from orchestrate.campaign import hmz_executor


def log(tmp_path, index, outcome='blocked', blocker='git-metadata-denied', content=None):
    source=tmp_path/'engine.py'
    source.write_text('same candidate')
    evidence=tmp_path/f'probe-{index}.json'
    evidence.write_text(json.dumps({'time':index,'status':'denied'} if content is None else content))
    return record(tmp_path, round_id=f'round-{index}', outcome=outcome,
                  evidence=evidence, candidate=source, parent_best='a'*40,
                  next_action='Wait for actual access restoration', blocker=blocker)


def test_fresh_timestamps_do_not_clear_same_blocker(tmp_path):
    assert log(tmp_path, 1)['status'] == 'recorded'
    log(tmp_path, 2)
    assert log(tmp_path, 3)['status'] == 'blocked'


def test_status_only_replies_do_not_count_as_improvements(tmp_path):
    for i in range(3):
        value = log(tmp_path, i, outcome='status')
    assert value['status'] == 'blocked'


def test_reused_measurement_does_not_count_twice(tmp_path):
    for i in range(4):
        value = log(tmp_path, i, outcome='experiment', content={'latency':10})
    assert value['status'] == 'blocked'
    assert log(tmp_path, 4, outcome='experiment', content={'latency':9})['status'] == 'recorded'


def test_handoff_is_idempotent_and_cannot_be_rewritten(tmp_path):
    one=log(tmp_path, 1)
    assert log(tmp_path, 1)==one
    assert len(read_records(tmp_path))==1
    with pytest.raises(ValueError, match='immutable'):
        log(tmp_path, 1, outcome='experiment')


def test_empty_progress_is_not_claimed_healthy():
    assert summarize([])['status']=='unreported'


def test_executor_exposes_blocked_progress(tmp_path):
    for i in range(3):
        log(tmp_path, i)
    with patch.object(hmz_executor.subprocess, 'run'):
        status=hmz_executor.status(tmp_path)
    assert status['progress']['status']=='blocked'
    assert not status['healthy']


def test_sdk_host_stops_on_three_identical_blockers(tmp_path):
    from types import SimpleNamespace
    import sys
    import time
    from orchestrate.campaign.hmz_host import run_flow
    for i in range(3):
        log(tmp_path, i)
    class Run:
        epic=tmp_path/'epic'
        raised=None
        stopped=False
        closed=False
        def watch(self, callback):
            self.callback=callback
        def opened(self, callback):
            self.open=callback
        def start(self):
            session=object()
            self.open('agent',None,session,None)
            self.callback(None,session,SimpleNamespace(kind='text'))
        def wait(self, timeout):
            return self.stopped
        def stop(self):
            self.stopped=True
        def close(self):
            self.closed=True
    run=Run()
    sdk=SimpleNamespace(Hmz=lambda workspace: SimpleNamespace(run=lambda *a,**kw:run))
    epic_mod=SimpleNamespace(read=lambda path: None)
    with patch.dict(sys.modules,{'hmz':SimpleNamespace(),'hmz.sdk':sdk,'hmz.runtime':SimpleNamespace(),'hmz.runtime.epic':epic_mod}), \
         patch('orchestrate.campaign.hmz_host.bounded_agent', return_value=object()), \
         patch('orchestrate.campaign.hmz_host._Descendants', return_value=SimpleNamespace(capture=lambda: None, close=lambda: [])):
        result=run_flow(workspace=tmp_path,task='test',deadline=time.time()+30,
                        receipt_path=tmp_path/'execution.json',
                        plan={'flow':'ralph_loop','agents':{'agent':{'spec':'codex/test','member':None}}})
    assert run.stopped and run.closed
    assert result['status']=='blocked'
    assert result['progress']['consecutive_no_progress']==3


def test_relative_inputs_resolve_against_selected_workspace(tmp_path):
    from pathlib import Path
    (tmp_path/'engine.py').write_text('candidate')
    (tmp_path/'result.json').write_text('{"measured": true}')
    value=record(tmp_path,round_id='relative',outcome='experiment',
                 candidate=Path('engine.py'),evidence=Path('result.json'),
                 parent_best='a'*40,next_action='Submit candidate')
    assert value['status']=='recorded'
    assert read_records(tmp_path)[0]['candidate']=='engine.py'


def owner_decision(tmp_path, round_id='owner-next', after_round='round-2'):
    plan = tmp_path / 'owner-plan.md'
    plan.write_text('Reviewed bounded next experiment; unchanged original budget.')
    return record_owner_decision(tmp_path, round_id=round_id,
                                after_round=after_round, reviewer='test-owner',
                                evidence=plan, next_action='Execute the reviewed plan')


def test_owner_decision_clears_scheduling_without_claiming_experiment(tmp_path):
    for i in range(3):
        log(tmp_path, i, outcome='status')
    before = {p.name: p.read_bytes() for p in (tmp_path / 'runs/handoffs').glob('*.json')}
    result = owner_decision(tmp_path)
    assert result['status'] == 'recorded'
    assert result['consecutive_no_progress'] == 0
    assert result['qualification'] == 'not_established_by_handoff'
    rows = read_records(tmp_path)
    assert rows[-1]['outcome'] == 'owner_decision'
    assert 'candidate_sha256' not in rows[-1]
    assert all((tmp_path / 'runs/handoffs' / name).read_bytes() == data
               for name, data in before.items())
    for i in range(3, 6):
        result = log(tmp_path, i, outcome='status')
    assert result['status'] == 'blocked'


def test_owner_decision_retains_old_measurement_identity(tmp_path):
    log(tmp_path, 0, outcome='experiment', content={'latency': 10})
    for i in range(1, 4):
        log(tmp_path, i, outcome='status')
    owner_decision(tmp_path, after_round='round-3')
    result = log(tmp_path, 4, outcome='experiment', content={'latency': 10})
    assert result['consecutive_no_progress'] == 1
    for i in range(5, 8):
        result = log(tmp_path, i, blocker='same-access-failure')
    assert result['status'] == 'blocked'


def test_owner_retry_cannot_clear_later_stall_or_rename_same_plan(tmp_path):
    for i in range(3):
        log(tmp_path, i, outcome='status')
    owner_decision(tmp_path)
    for i in range(3, 6):
        log(tmp_path, i, outcome='status')
    before = read_records(tmp_path)
    assert owner_decision(tmp_path)['status'] == 'blocked'
    assert read_records(tmp_path) == before
    with pytest.raises(ValueError, match='already used'):
        owner_decision(tmp_path, round_id='renamed-owner', after_round='round-5')
    with pytest.raises(ValueError, match='immutable'):
        owner_decision(tmp_path, after_round='round-5')
    assert read_records(tmp_path) == before


def test_owner_decision_rejects_stale_review_and_worker_outcome(tmp_path):
    for i in range(3):
        log(tmp_path, i, outcome='status')
    before = read_records(tmp_path)
    with pytest.raises(ValueError, match='current journal tail'):
        owner_decision(tmp_path, after_round='round-1')
    with pytest.raises(ValueError, match='outcome must be'):
        log(tmp_path, 4, outcome='owner_decision')
    assert read_records(tmp_path) == before


def test_owner_decision_rejects_reset_before_block_and_external_evidence(tmp_path):
    log(tmp_path, 0, outcome='status')
    with pytest.raises(ValueError, match='stopped scheduling'):
        owner_decision(tmp_path, after_round='round-0')
    outside = tmp_path.parent / (tmp_path.name + '-outside.md')
    outside.write_text('outside')
    try:
        with pytest.raises(ValueError, match='inside the workspace'):
            record_owner_decision(tmp_path, round_id='owner-outside', after_round='round-0',
                                  reviewer='test-owner', evidence=outside,
                                  next_action='Next bounded task')
    finally:
        outside.unlink()
    assert len(read_records(tmp_path)) == 1


@pytest.mark.parametrize('expired', [False, True])
def test_owner_resume_keeps_exact_epic_and_original_deadline(tmp_path, expired):
    import time
    from types import SimpleNamespace
    (tmp_path / 'tests').mkdir()
    for name in ['AGENTS.md', 'TASK.md', 'tests/check.py']:
        (tmp_path / name).write_text('fixed contract')
    env = {'source': {'vcs_info': {'commit_id': hmz_executor.PIN}}, 'sha256': 'fixed'}
    with patch.object(hmz_executor, 'environment', return_value=env), \
         patch.object(hmz_executor, 'check_flow'):
        hmz_executor.prepare(tmp_path, python='/tmp/python', agent='codex/test:xhigh',
                             hours=10, flow='ralph_loop')
        manifest_path = tmp_path / '.enginetailor-hmz/manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest.update(started_at=time.time() - 100,
                        deadline=time.time() + (-1 if expired else 100))
        hmz_executor.write_receipt(manifest_path, manifest)
        original_manifest = manifest_path.read_bytes()
        epic = str(tmp_path / 'exact-prior-epic')
        (tmp_path / '.enginetailor-hmz/execution.json').write_text(
            json.dumps({'status': 'blocked', 'epic': epic,
                        'started_at': manifest['started_at']}))
        for i in range(3):
            log(tmp_path, i, outcome='status')
        owner_decision(tmp_path)
        progress = hmz_executor.status(tmp_path)
        with patch.object(hmz_executor.subprocess, 'Popen',
                          return_value=SimpleNamespace(pid=987654321, poll=lambda: 0)) as launch, \
                patch.object(hmz_executor, 'status', return_value=progress):
            if expired:
                with pytest.raises(ValueError, match='deadline expired'):
                    hmz_executor.start(tmp_path, resume=True)
                launch.assert_not_called()
            else:
                hmz_executor.start(tmp_path, resume=True)
                argv = launch.call_args.args[0]
                assert argv[argv.index('--resume-epic') + 1] == epic
                assert float(argv[argv.index('--deadline') + 1]) == manifest['deadline']
        assert manifest_path.read_bytes() == original_manifest
