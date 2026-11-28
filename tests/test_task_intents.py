import json
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from orchestrate.task_contract import _resolve_change_intent, TaskContractError
from orchestrate.campaign import merge, supervisor

def policy(intent, change="candidate", integration="archive_only"):
    return dict(task_intent=intent, change_class=change, integration_policy=integration,
                source_change_paths="enginetailor/ops/attention.py" if change == "candidate" else "")

@pytest.mark.parametrize("intent", ["exploration", "evaluation"])
def test_intent_compiles(intent):
    _resolve_change_intent(policy(intent), version=2)

@pytest.mark.parametrize("fm,version", [(policy("unknown"), 2), (policy("exploration", integration="automated"), 2), (policy("final_qualification"), 2), (policy("exploration"), 1)])
def test_invalid_authority_rejected(fm, version):
    with pytest.raises(TaskContractError):
        _resolve_change_intent(fm, version=version)

def test_final_is_readonly():
    with pytest.raises(TaskContractError, match="not supported"):
        _resolve_change_intent(policy("final_qualification", "measurement"), version=2)

def test_exploration_skips_verify_and_cannot_merge(tmp_path):
    contract = {"policy": policy("exploration")}
    (tmp_path / ".task-contract.json").write_text(json.dumps(contract))
    task = dict(contract["policy"], worktree=str(tmp_path))
    assert supervisor.early_screening_stop_reason("unused", "unused", task, {"verdict": "WIN"})
    assert merge._respect_integration_policy({"action": "merge"}, task)["action"] == "archive"
    contract["policy"]["task_intent"] = "evaluation"
    (tmp_path / ".task-contract.json").write_text(json.dumps(contract))
    with pytest.raises(ValueError):
        supervisor.early_screening_stop_reason("unused", "unused", task, {})

def test_evaluation_preserves_verification_path():
    assert not supervisor.early_screening_stop_reason("unused", "unused", {}, {"verdict": "WIN"})
    assert merge._respect_integration_policy({"action": "merge"}, {})["action"] == "merge"

def test_archive_retry_counts_once_only_after_success():
    st = SimpleNamespace()
    task = {}
    with patch.object(merge, "_bump_counters") as bump:
        merge._count_archived_outcome(st, task, "STOP", archived=False)
        bump.assert_not_called()
        merge._count_archived_outcome(st, task, "STOP", archived=True)
        merge._count_archived_outcome(st, task, "STOP", archived=True)
        bump.assert_called_once_with(st, "STOP", verified_win=False, verified_enable=False)
