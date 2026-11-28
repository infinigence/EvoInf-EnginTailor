from types import SimpleNamespace
from unittest.mock import patch

import pytest
from orchestrate.campaign import merge, collect


def test_archived_retry_survives_removed_worktree(tmp_path):
    task = {"status": "archived", "worktree": str(tmp_path / "removed"),
            "merge": {"action": "archive", "archived": True, "reason": "screen STOP"}}
    state = SimpleNamespace(tasks={"trial": task}, counters={"stops": 1})
    with patch.object(merge._state, "load", return_value=state), patch.object(collect, "collect") as read, patch.object(merge, "_bump_counters") as bump:
        first = merge.merge("campaign", "trial", False)
        second = merge.merge("campaign", "trial", False)
    assert first == second
    assert first["already_archived"] is True
    read.assert_not_called()
    bump.assert_not_called()
    assert state.counters["stops"] == 1


@pytest.mark.parametrize("status,archived,protocol", [
    ("failed", False, {}),
])
def test_failed_archive_and_reassessment_are_not_short_circuited(tmp_path, status, archived, protocol):
    task = {"status": status, "worktree": str(tmp_path), "request_protocol": protocol,
            "merge": {"action": "archive", "archived": archived}}
    with patch.object(merge._state, "load", return_value=SimpleNamespace(tasks={"trial": task})), patch.object(collect, "collect", side_effect=RuntimeError("normal path")):
        with pytest.raises(RuntimeError, match="normal path"):
            merge.merge("campaign", "trial", False)
