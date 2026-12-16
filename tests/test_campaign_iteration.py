from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from orchestrate.campaign import cli, coverage, dispatch, iteration, state


def _direction(
    campaign: state.CampaignState,
    direction_id: str,
    *,
    status: str = "todo",
    dependencies: list[str] | None = None,
) -> None:
    kwargs = {}
    if status == "tested_stop":
        kwargs = {
            "reason_code": "MEASURED_STOP",
            "evidence_paths": [f"runs/{direction_id}/RESULT.md"],
        }
    campaign.set_direction(
        direction_id,
        status=status,
        reason="test direction",
        dependencies=dependencies,
        **kwargs,
    )


def test_direction_graph_rejects_unknown_self_and_cycle() -> None:
    campaign = state.CampaignState("dependencies")
    with pytest.raises(ValueError, match="unknown dependency"):
        _direction(campaign, "child", dependencies=["missing"])

    _direction(campaign, "parent")
    with pytest.raises(ValueError, match="depend on itself"):
        campaign.set_direction(
            "parent",
            status="todo",
            reason="self edge",
            dependencies=["parent"],
        )

    _direction(campaign, "child", dependencies=["parent"])
    with pytest.raises(ValueError, match="dependency cycle"):
        campaign.set_direction(
            "parent",
            status="todo",
            reason="cycle",
            dependencies=["child"],
        )


def test_direction_dependencies_preserve_unless_explicitly_cleared() -> None:
    campaign = state.CampaignState("dependencies")
    _direction(campaign, "parent")
    _direction(campaign, "child", dependencies=["parent"])

    campaign.set_direction("child", status="todo", reason="keep edge")
    assert campaign.directions["child"]["dependencies"] == ["parent"]

    campaign.set_direction(
        "child",
        status="todo",
        reason="clear edge",
        dependencies=[],
    )
    assert campaign.directions["child"]["dependencies"] == []


def test_state_load_fails_closed_on_invalid_dependency_graph() -> None:
    campaign = state.CampaignState("dependencies")
    payload = campaign.to_dict()
    payload["directions"] = {
        "child": {"status": "todo", "dependencies": ["missing"]}
    }
    with pytest.raises(ValueError, match="unknown dependency"):
        state.CampaignState.from_dict(payload)


def test_terminal_direction_satisfies_dependency_for_projection_and_dispatch() -> None:
    campaign = state.CampaignState("dependencies")
    _direction(campaign, "parent")
    _direction(campaign, "child", dependencies=["parent"])

    assert iteration.direction_dependency_blockers(campaign, "child") == [
        "parent"
    ]
    with pytest.raises(RuntimeError, match="unfinished dependencies: parent"):
        iteration.require_dispatchable(campaign, ["child"])

    _direction(campaign, "parent", status="tested_stop")
    assert iteration.direction_dependency_blockers(campaign, "child") == []
    iteration.require_dispatchable(campaign, ["child"])


@pytest.mark.parametrize(
    ("mutation", "expected_kind", "expected_reason"),
    [
        (
            lambda campaign: campaign.counters.__setitem__(
                "consecutive_stops", 3
            ),
            "replan",
            "max_consecutive_stops=3 hit",
        ),
        (
            lambda campaign: campaign.counters.__setitem__("dispatched", 20),
            "budget",
            "max_tasks=20 dispatched and none running",
        ),
    ],
)
def test_campaign_stop_condition_is_shared_with_supervisor(
    mutation,
    expected_kind: str,
    expected_reason: str,
) -> None:
    campaign = state.CampaignState("budget")
    mutation(campaign)

    assert iteration.campaign_stop_condition(campaign) == {
        "kind": expected_kind,
        "reason": expected_reason,
    }
    with pytest.raises(RuntimeError, match="transition pending|budget exhausted"):
        iteration.require_dispatchable(campaign, ["unknown"])


def test_campaign_stop_condition_checks_wall_clock() -> None:
    campaign = state.CampaignState("budget")
    campaign.created_utc = "2026-08-01T00:00:00Z"
    campaign.budget["max_wall_hours"] = 1

    assert iteration.campaign_stop_condition(
        campaign,
        now_utc=dt.datetime(2026, 8, 1, 2, tzinfo=dt.timezone.utc),
    ) == {
        "kind": "budget",
        "reason": "max_wall_hours=1 exceeded",
    }


def test_manager_view_exposes_obligations_without_choosing_a_direction() -> None:
    campaign = state.CampaignState("manager-view")
    _direction(campaign, "parent")
    _direction(campaign, "child", dependencies=["parent"])

    view = iteration.manager_view(
        campaign,
        repo_root=Path.cwd(),
        gpus_free=2,
        recent_events=[{"id": 7, "type": "verify_pass"}],
    )

    assert view["dispatch"]["allowed"] is True
    assert view["dispatch"]["ready_directions"] == ["parent"]
    assert view["dispatch"]["blocked_directions"] == {
        "child": ["unfinished dependencies: parent"]
    }
    assert view["required_actions"] == [
        "dispatch",
        "resolve_direction_dependencies",
    ]
    assert view["recent_events"] == [{"id": 7, "type": "verify_pass"}]
    assert "directions" not in view


@pytest.mark.parametrize(
    ("status", "gpus_free", "expected_action"),
    [
        ("running", 0, "wait_for_capacity"),
        ("replan_required", 1, "resume_replan"),
        ("complete", 1, "terminal"),
    ],
)
def test_manager_view_surfaces_capacity_and_campaign_modes(
    status: str,
    gpus_free: int,
    expected_action: str,
) -> None:
    campaign = state.CampaignState("manager-view")
    campaign.status = status
    _direction(campaign, "ready")

    view = iteration.manager_view(
        campaign,
        repo_root=Path.cwd(),
        gpus_free=gpus_free,
    )

    assert expected_action in view["required_actions"]
    if status != "running" or gpus_free == 0:
        assert view["dispatch"]["allowed"] is False


def test_manager_view_surfaces_required_intake_without_reimplementing_it() -> None:
    campaign = state.CampaignState("manager-view")
    campaign.ecosystem_policy_version = 1
    _direction(campaign, "ready")

    view = iteration.manager_view(
        campaign,
        repo_root=Path.cwd(),
        gpus_free=1,
    )

    assert "register_intake" in view["required_actions"]
    assert view["ecosystem"]["valid"] is False
    assert view["dispatch"]["allowed"] is False


def test_manager_view_bounds_memory_and_surfaces_inactive_dispositions() -> None:
    campaign = state.CampaignState("manager-view")
    campaign.memory_inventory = {
        f"recipe-{index:02d}": {"status": "unassessed"}
        for index in range(30)
    }
    campaign.set_direction(
        "parked",
        status="parked",
        reason="implementation needs repair",
        reopen_trigger="repair the recorded failure",
    )

    view = iteration.manager_view(
        campaign,
        repo_root=Path.cwd(),
        gpus_free=1,
    )

    assert "resolve_direction_dispositions" in view["required_actions"]
    assert view["coverage"]["directions_inactive_unresolved"] == ["parked"]
    assert view["coverage"]["memory_unresolved_count"] == 30
    assert len(view["coverage"]["memory_unresolved_preview"]) == 12
    assert view["coverage"]["memory_unresolved_truncated"] is True
    assert "memory_unresolved" not in view["coverage"]


def test_status_manager_json_is_compact_projection() -> None:
    campaign = state.CampaignState("manager-view")
    _direction(campaign, "ready")
    args = SimpleNamespace(
        name=campaign.name,
        json=False,
        manager_json=True,
        events=2,
    )

    output = io.StringIO()
    with (
        mock.patch.object(cli._state, "load", return_value=campaign),
        mock.patch.object(
            cli._events,
            "latest",
            return_value=[{"id": 1, "type": "dispatched"}],
        ),
        mock.patch.object(cli._gpu, "free_count", return_value=1),
        contextlib.redirect_stdout(output),
    ):
        assert cli.cmd_status(args) == 0

    payload = json.loads(output.getvalue())
    assert payload["dispatch"]["ready_directions"] == ["ready"]
    assert "tasks" not in payload
    assert "memory_inventory" not in payload


def test_status_reads_one_current_manifest_per_request(capsys) -> None:
    campaign = state.CampaignState("coverage-read")
    campaign.direction_policy_version = 1
    campaign.set_direction(
        "first", status="tested_stop", origin="experience", reason_code="MEASURED_STOP",
        reason="measured below bar", evidence_paths=["runs/first/RESULT.md"],
    )
    coverage.close_frontier(campaign, summary="covered", evidence_paths=["profile.json"])

    def status(*flags):
        with (
            mock.patch.object(state, "load", return_value=campaign) as load,
            mock.patch.object(cli._gpu, "free_count", return_value=1),
            mock.patch.object(coverage, "manifest_sha256", wraps=coverage.manifest_sha256) as digest,
        ):
            assert cli.main(["status", "--name", campaign.name, *flags]) == 0
            load.assert_called_once_with(campaign.name)
            digest.assert_called_once_with(campaign)
        return capsys.readouterr().out

    assert "frontier_current=True" in status()
    campaign.memory_inventory["new"] = {"status": "unassessed"}
    full = json.loads(status("--json"))["coverage"]
    assert not full["frontier_closed"]
    assert full["memory_unresolved"] == ["new"]
    manager = json.loads(status("--manager-json"))
    assert manager["coverage"]["completion_blocker_count"] == 2
    assert "classify_memory" in manager["required_actions"]
    assert "close_frontier" not in manager["required_actions"]

    campaign.memory_inventory["new"]["status"] = "not_applicable"
    manager = json.loads(status("--manager-json"))
    assert manager["coverage"]["completion_blocker_count"] == 1
    assert "close_frontier" in manager["required_actions"]
    assert manager["advisory"]["recommendation"] == "STOP"


def test_batch_rejects_duplicate_directions_before_state_mutation() -> None:
    campaign = state.CampaignState("campaign")
    _direction(campaign, "same")
    plans = [
        {"slug": "first", "direction_id": "same", "gpus": [0]},
        {"slug": "second", "direction_id": "same", "gpus": [1]},
    ]

    with (
        mock.patch.object(
            dispatch._state,
            "campaign_lock",
            return_value=contextlib.nullcontext(),
        ),
        mock.patch.object(dispatch._state, "load", return_value=campaign),
        mock.patch.object(
            dispatch.lifecycle,
            "dispatch_ref",
            return_value="campaign/campaign",
        ),
        mock.patch.object(
            dispatch.commit_pin,
            "resolve_commit",
            return_value=("a" * 40, None),
        ),
        mock.patch.object(
            dispatch,
            "_prepare_dispatch_plan",
            side_effect=plans,
        ),
        mock.patch.object(dispatch.gpu, "release_many") as release_many,
        mock.patch.object(dispatch._state, "save") as save,
    ):
        with pytest.raises(RuntimeError, match="duplicate direction ids"):
            dispatch._prepare_dispatches(
                "campaign",
                [{"slug": "first"}, {"slug": "second"}],
                worker="codex",
                model=None,
                effort=None,
                dry_run=False,
            )

    assert campaign.tasks == {}
    save.assert_not_called()
    assert release_many.call_args_list == [
        mock.call([0], owner="campaign"),
        mock.call([1], owner="campaign"),
    ]


def test_manager_view_names_the_agent_pool_without_secrets(tmp_path, monkeypatch) -> None:
    private = tmp_path / "pool.env"
    private.write_text("ANTHROPIC_AUTH_TOKEN=sk-secret\nANTHROPIC_BASE_URL=http://gw.example\n")
    private.chmod(0o600)
    profile = tmp_path / "pool.json"
    profile.write_text(json.dumps({"schema_version": 1, "agents": {
        "fast": {"backend": "claude", "model": "model-fast", "effort": "high",
                 "env_file": str(private)},
        "strong": {"backend": "claude", "model": "model-strong", "effort": "xhigh",
                   "env_file": str(private)}},
        "roles": {"manager": "fast", "worker": "strong"}}))
    monkeypatch.setenv("ENGINETAILOR_AGENT_PROFILE", str(profile))

    campaign = state.CampaignState("manager-view")
    view = iteration.manager_view(campaign, repo_root=Path.cwd(), gpus_free=1)

    pool = view["agent_pool"]
    assert pool["configured"] is True
    assert pool["selection"]["default_worker_member"] == "strong"
    assert pool["members"]["fast"]["model"] == "model-fast"
    assert "sk-secret" not in json.dumps(view)


def test_manager_view_reports_an_absent_pool_when_no_profile_is_bound(monkeypatch) -> None:
    monkeypatch.delenv("ENGINETAILOR_AGENT_PROFILE", raising=False)
    campaign = state.CampaignState("manager-view")
    view = iteration.manager_view(campaign, repo_root=Path.cwd(), gpus_free=1)
    assert view["agent_pool"] == {"configured": False, "members": {}, "selection": None}
