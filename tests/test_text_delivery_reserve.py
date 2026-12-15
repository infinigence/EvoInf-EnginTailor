"""The stage04 reserve exception admits only the reviewed immutable authority."""
import copy
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from orchestrate.campaign import search_finalize as final

# These boundaries are checked against historical campaign records, which stay
# outside Git since 2026-10-14 (docs/ARCHIVE.md), and no record may ever be
# tracked (test_experiment_records_untracked.py), so a gate on the tracked path
# could never open: test the record on disk instead.
REVIEWED_AUTHORITY = (Path(__file__).resolve().parents[1] / "campaigns"
                      / final._TEXT_STAGE04 / "preparation/ROOT-TEXT-DELIVERY-REVIEW.json")
needs_campaign_records = pytest.mark.skipif(
    not REVIEWED_AUTHORITY.exists(),
    reason="historical campaign records are local-only (docs/ARCHIVE.md)")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          text=True, capture_output=True).stdout


@pytest.fixture
def authority(tmp_path):
    trusted = Path(__file__).resolve().parents[1]
    campaign = "campaigns/" + final._TEXT_STAGE04
    owner = (trusted / campaign / "OBJECTIVE.md").read_bytes()
    relative = campaign + "/preparation/ROOT-TEXT-DELIVERY-REVIEW.json"
    review = tmp_path / relative
    review.parent.mkdir(parents=True)
    review.write_bytes((trusted / relative).read_bytes())
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "add", "--", relative)
    git(tmp_path, "commit", "-qm", "reviewed authority")
    state = SimpleNamespace(name=final._TEXT_STAGE04,
        target_identity={"id": "qwen3-06b-m4-bf16-text-agent32-v1"},
        original_window={"stage": "original", "start_utc": "2026-10-10T14:02:29Z",
            "source_search_cutoff_utc": "2026-10-11T00:02:29Z",
            "deadline_utc": "2026-10-11T02:02:29Z",
            "authorization_path": campaign + "/OBJECTIVE.md",
            "authorization_sha256": "a931cad018302ef103fb21a2c8cb3c7538a182eeb42cedb1cbff4744bd34c271"})
    spec = {"authorization_excerpt": final._TEXT_STAGE04_AUTHORIZATION}
    return tmp_path, state, spec, owner, review


@needs_campaign_records
def test_exact_reviewed_stage_authority_is_admitted_without_mutating_inputs(authority):
    repo, state, spec, owner, review = authority
    before = (copy.deepcopy(vars(state)), copy.deepcopy(spec), owner, review.read_bytes(),
              git(repo, "rev-parse", "HEAD"))
    final._reserve_authority(state, spec, owner, repo=repo)
    assert before == (vars(state), spec, owner, review.read_bytes(), git(repo, "rev-parse", "HEAD"))
    assert git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("mutation", ["campaign", "target", "stage", "start", "cutoff",
    "deadline", "owner-path", "owner-hash", "owner-bytes", "excerpt", "missing-review",
    "dirty-review", "committed-wrong-review", "symlink-review"])
@needs_campaign_records
def test_stage_reserve_authority_rejects_unreviewed_inputs(authority, mutation):
    repo, state, spec, owner, review = authority
    fields = {"stage": "stage", "start": "start_utc", "cutoff": "source_search_cutoff_utc",
              "deadline": "deadline_utc", "owner-path": "authorization_path",
              "owner-hash": "authorization_sha256"}
    if mutation == "campaign":
        state.name += "-other"
    elif mutation == "target":
        state.target_identity["id"] += "-other"
    elif mutation in fields:
        state.original_window[fields[mutation]] += "changed"
    elif mutation == "owner-bytes":
        owner += b"\n"
    elif mutation == "excerpt":
        spec["authorization_excerpt"] = final._MINIMUM_RESERVE_AUTHORIZATION
    elif mutation == "missing-review":
        review.unlink()
    elif mutation == "symlink-review":
        target = repo / "review.json"
        review.rename(target)
        review.symlink_to(target)
    else:
        review.write_bytes(review.read_bytes() + b"\n")
        if mutation == "committed-wrong-review":
            git(repo, "add", "--", str(review.relative_to(repo)))
            git(repo, "commit", "-qm", "unapproved review")
    with pytest.raises((ValueError, OSError)):
        final._reserve_authority(state, spec, owner, repo=repo)


def test_preexisting_minimum_reserve_authority_needs_no_stage_exception(tmp_path):
    text = final._MINIMUM_RESERVE_AUTHORIZATION
    final._reserve_authority(None, {"authorization_excerpt": text},
                             ("Owner\n" + text.replace(" ", "\n") + "\n").encode(), repo=tmp_path)
