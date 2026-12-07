import json
from pathlib import Path
import subprocess
import pytest
from orchestrate.hmz_clef_judge import validate_candidate, load_config, digest, freeze


def run(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def repo(tmp_path):
    run(tmp_path, "init", "-q")
    run(tmp_path, "config", "user.email", "test@example.invalid")
    run(tmp_path, "config", "user.name", "test")
    (tmp_path / "engine.py").write_text("x=1")
    (tmp_path / "judge.py").write_text("x=2")
    run(tmp_path, "add", ".")
    run(tmp_path, "commit", "-qm", "seed")
    return tmp_path


def test_candidate_guard_blocks_judge_edits(repo):
    seed = run(repo, "rev-parse", "HEAD")
    config = dict(repository=str(repo), seed_commit=seed, mutable_paths=["engine.py"])
    (repo / "judge.py").write_text("x=3")
    run(repo, "commit", "-qam", "bad")
    with pytest.raises(ValueError, match="protected"):
        validate_candidate(config, run(repo, "rev-parse", "HEAD"))


def test_frozen_round_cannot_reset_spent_identity(repo, tmp_path):
    seed = run(repo, "rev-parse", "HEAD")
    config = dict(repository=str(repo), seed_commit=seed, mutable_paths=["engine.py"],
                  evidence_root=str(tmp_path / "evidence"))
    directory, checkout = freeze(config, seed, "round1")
    assert run(checkout, "rev-parse", "HEAD") == seed
    with pytest.raises(FileExistsError):
        freeze(config, seed, "round1")


def test_configuration_digest_and_deadline(tmp_path):
    path = tmp_path / "config.json"
    config = dict(repository="/repo", evidence_root="/evidence", data_root="/data",
        seed_commit="a"*40, mutable_paths=["enginetailor/models/clef_flash/engine.py"],
        deadline_utc="2000-01-01T00:00:00+00:00", review_command=["/review"])
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="digest"):
        load_config(path, "0"*64)
    with pytest.raises(ValueError, match="deadline"):
        load_config(path, digest(path))


def test_no_review_command_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(repository="/repo", evidence_root="/evidence",
        data_root="/data", seed_commit="a"*40, mutable_paths=[], deadline_utc="2099-01-01T00:00:00+00:00")))
    with pytest.raises(ValueError, match="review_command"):
        load_config(path, digest(path))


def test_new_round_cannot_redraw_same_source(repo, tmp_path):
    seed = run(repo, "rev-parse", "HEAD")
    config = dict(repository=str(repo), seed_commit=seed, mutable_paths=["engine.py"],
                  evidence_root=str(tmp_path / "evidence"))
    freeze(config, seed, "round1")
    run(repo, "commit", "--allow-empty", "-qm", "same source new commit")
    with pytest.raises(FileExistsError):
        freeze(config, run(repo, "rev-parse", "HEAD"), "round2")


def test_final_is_once_across_candidates(repo, tmp_path):
    seed = run(repo, "rev-parse", "HEAD")
    config = dict(repository=str(repo), seed_commit=seed, mutable_paths=["engine.py"],
                  evidence_root=str(tmp_path / "evidence"))
    freeze(config, seed, "final1", final=True)
    (repo / "engine.py").write_text("x=5")
    run(repo, "commit", "-qam", "candidate")
    with pytest.raises(FileExistsError):
        freeze(config, run(repo, "rev-parse", "HEAD"), "final2", final=True)


def test_final_gate_requires_external_target_checkout(tmp_path):
    from orchestrate.hmz_clef_judge import prepare_final_contract, final_gate_command
    import shlex
    import sys
    with pytest.raises(ValueError, match="trusted target checkout lacks final evaluator"):
        prepare_final_contract(tmp_path, "a" * 40, "final")
    assert not (tmp_path / "TASK.md").exists()
    source = tmp_path / "enginetailor/models/clef_flash/gate.py"
    source.parent.mkdir(parents=True)
    source.write_text("# supplied by trusted target checkout\n")
    module, command = final_gate_command(tmp_path)
    assert shlex.split(command) == [sys.executable, "-m", module]
    source.unlink()
    source.symlink_to(__file__)
    with pytest.raises(ValueError, match="trusted target checkout"):
        final_gate_command(tmp_path)


def test_preflight_exercises_index_without_changing_head_or_real_index(repo, tmp_path):
    from orchestrate.hmz_clef_judge import submission_preflight
    source=repo/'enginetailor/models/clef_flash/explore_gate.py'
    source.parent.mkdir(parents=True)
    source.write_text('# trusted test target entry')
    run(repo,'add','.')
    run(repo,'commit','-qm','target fixture')
    seed=run(repo,'rev-parse','HEAD')
    before=(repo/'.git/index').read_bytes()
    config=dict(repository=str(repo),seed_commit=seed,mutable_paths=['engine.py'],evidence_root=str(tmp_path/'receipts'))
    result=submission_preflight(config,seed)
    assert result['model_requests']==0
    assert 'isolated_index' in result['checked']
    assert (repo/'.git/index').read_bytes()==before
    assert run(repo,'rev-parse','HEAD')==seed


def test_preflight_denied_metadata_fails_before_model_or_pass(repo, tmp_path):
    from unittest.mock import patch
    from orchestrate.hmz_clef_judge import submission_preflight
    config=dict(repository=str(repo),seed_commit=run(repo,'rev-parse','HEAD'),mutable_paths=['engine.py'],evidence_root=str(tmp_path/'receipts'))
    with patch('orchestrate.hmz_clef_judge.tempfile.TemporaryFile',side_effect=PermissionError('shared git metadata denied')):
        with pytest.raises(PermissionError,match='shared git'):
            submission_preflight(config,config['seed_commit'])
    assert not (tmp_path/'receipts').exists()
