"""Forged existing-source records never reach a publisher build or device command."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from orchestrate.campaign import existing_source as reuse, promotion, target_publish, target_qualify


def git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    assert not p.returncode, p.stderr
    return p.stdout.strip()


@pytest.fixture
def repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-qb", "main")
    git(repo, "config", "user.name", "CPU Fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    (repo / "engine.py").write_bytes(b"# CPU fixture only\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "CPU fixture")
    return repo, git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("record", [{}, {"status": reuse.STATUS}, {"status": "promoted", "reuse_proof": {}},
    {"status": reuse.STATUS, "source_applied": True, "changed_paths": []}])
def test_forged_reuse_record_refused_before_publisher_build(repository, monkeypatch, record):
    st = SimpleNamespace(lifecycle_policy_version=1, promotion=record, target_branch="target/fixture")
    monkeypatch.setattr(target_publish._state, "campaign_lock", lambda _: mock.MagicMock())
    monkeypatch.setattr(target_publish._state, "load", lambda _: st)
    with mock.patch.object(target_publish, "_build_commit") as build:
        with pytest.raises((ValueError, RuntimeError)):
            target_publish.publish("fixture", repo=repository[0])
        build.assert_not_called()


def test_qualifier_forged_reuse_refused_before_device_command(repository, monkeypatch):
    repo, seed = repository
    git(repo, "branch", "target/fixture", seed)
    st = SimpleNamespace(promotion={"status": reuse.STATUS, "target_commit": seed}, target_branch="target/fixture")
    monkeypatch.setattr(target_qualify.state, "campaign_lock", lambda _: mock.MagicMock())
    monkeypatch.setattr(target_qualify.state, "load", lambda _: st)
    monkeypatch.setattr(target_qualify, "_read_json_blob", lambda *_: {})
    monkeypatch.setattr(target_qualify, "_git", lambda *_: subprocess.CompletedProcess([], 0, seed + "\n", ""))
    with mock.patch.object(target_qualify.subprocess, "Popen") as device:
        with pytest.raises(ValueError):
            target_qualify.qualify("fixture", repo=repo, snapshot=Path("/fixture"))
        device.assert_not_called()


def test_ordinary_empty_delta_promotion_still_refuses_without_application(repository):
    with pytest.raises(promotion.PromotionError, match="no target source delta"):
        promotion._apply_delta(repository[0], {"changed_paths": []}, "fixture")


def test_unregistered_campaign_has_no_existing_source_authority(repository):
    st = SimpleNamespace(name="demo-m4-performance-12h-20261007")
    with pytest.raises(reuse.ExistingSourceError, match="no existing-source requalification"):
        reuse.validate(st, "fixture", repo=repository[0], spec_path="s", reviewed_main_commit="c",
                       evidence_path="e")
