"""Recovery preserves immutable dispatch, counters and earlier verification."""
import copy
import contextlib
import datetime as dt
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest import mock

from orchestrate.campaign import cli


def test_reverify_retains_prior_record_and_bound_deadline_without_rewriting_dispatch(tmp_path, capture_failure=False, save_failure=False):
    old = {"green": True, "log": "historical truncated record", "candidate_commit": "b" * 40}
    task = {"status": "failed", "worker_stopped_utc": "2026-10-06T09:14:09Z",
            "verify": copy.deepcopy(old), "verify_env": {"pin": "unchanged"},
            "task_material": {"task_sha256": "fixture"}, "worktree": str(tmp_path),
            "worker_budget": {"deadline_utc": "immutable"}, "base_commit": "a" * 40,
            "candidate_commit": "b" * 40, "gpus": [], "gpu": None,
            "accelerator_count": 1, "result": {"verdict": "ENABLE"}}
    before = copy.deepcopy(task)
    hard_deadline = time.time() + 100
    state = SimpleNamespace(name="test", status="running", tasks={"sample": task},
        running_tasks=lambda: [], wall_window=lambda: (dt.datetime.now(dt.timezone.utc), dt.datetime.fromtimestamp(hard_deadline, dt.timezone.utc)),
        counters={"dispatched": 3, "enables": 0})
    captured = []
    def verify(slug, temporary_task, **kwargs):
        captured.append(copy.deepcopy(temporary_task))
        if capture_failure:
            temporary_task["verify_evidence"] = {"green": False, "error": "capture failed"}
            return False, "capture failed"
        temporary_task["verify_evidence"] = {"path": "campaigns/test/independent-verification/sample/receipt.json", "sha256": "e" * 64, "green": True}
        return True, "ALL GREEN fresh fixture"
    args = SimpleNamespace(name="test", slug="sample", wall_minutes=120, reason="recover discarded raw stdout")
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(cli._state, "campaign_lock", return_value=contextlib.nullcontext()))
        stack.enter_context(mock.patch.object(cli._state, "load", return_value=state))
        stack.enter_context(mock.patch.object(cli._state, "save", side_effect=OSError("initial save failed") if save_failure else None))
        stack.enter_context(mock.patch.object(cli._state, "campaign_dir", return_value=tmp_path / "campaigns/test"))
        stack.enter_context(mock.patch.object(cli._supervisor.commit_pin, "validate_task_material", return_value=(True, "")))
        stack.enter_context(mock.patch.object(cli._supervisor.commit_pin, "validate_candidate", return_value=("b" * 40, "")))
        stack.enter_context(mock.patch.object(cli._supervisor, "trusted_verify_env", return_value=({"ENGINETAILOR_CAMPAIGN_GPUS": "0"}, "")))
        stack.enter_context(mock.patch.object(cli._supervisor, "worktree_clean", return_value=(True, "")))
        stack.enter_context(mock.patch.object(cli._supervisor, "run_verify", side_effect=verify))
        lease = stack.enter_context(mock.patch.object(cli._gpu, "lease_many", return_value=(0,)))
        release = stack.enter_context(mock.patch.object(cli._gpu, "release_many"))
        stack.enter_context(mock.patch.object(cli._events, "append"))
        assert cli.cmd_reverify(args) == (1 if save_failure else 2 if capture_failure else 0)
    if save_failure:
        release.assert_called_once_with((0,), owner="test")
        assert captured == []
        assert task["verify"] == old
        return
    assert task["verify_history"] == [old]
    assert task["verify"]["evidence"]["green"] is (not capture_failure)
    for key in ("status", "verify_env", "task_material", "worker_budget", "worktree", "base_commit", "gpus", "gpu", "candidate_commit"):
        assert task[key] == before[key]
    assert state.counters == {"dispatched": 3, "enables": 0}
    assert captured[0]["verification_deadline_unix"] == state.wall_window()[1].timestamp()
    assert captured[0]["gpus"] == [0]
    release.assert_called_once_with((0,), owner="test")
    lease.assert_called_once_with(state, count=1, gpus=(0,))


def test_reverify_invalid_budget_cannot_lease_or_touch_state():
    args = SimpleNamespace(name="test", slug="sample", wall_minutes=121, reason="invalid")
    with mock.patch.object(cli._state, "load") as load, mock.patch.object(cli._gpu, "lease_many") as lease:
        assert cli.cmd_reverify(args) == 1
    load.assert_not_called()
    lease.assert_not_called()


def test_reverify_capture_failure_records_red_without_artifact_keyerror(tmp_path):
    test_reverify_retains_prior_record_and_bound_deadline_without_rewriting_dispatch(tmp_path, capture_failure=True)


def test_reverify_initial_save_failure_releases_lease(tmp_path):
    test_reverify_retains_prior_record_and_bound_deadline_without_rewriting_dispatch(tmp_path, save_failure=True)
