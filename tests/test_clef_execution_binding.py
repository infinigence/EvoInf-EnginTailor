"""Execution rebinding must not change frozen scientific evidence."""
import hashlib
import json
from datetime import datetime, timezone
from unittest import mock
import pytest
from enginetailor.models.clef_flash import protocol_contract as protocol, explore_gate, request_budget


# Both qualified protocols' frozen bindings, so the assertion names the protocol
# it pins and passes on any host. `chip.py` selects `PROTOCOLS[chip.key()]`
# from the CPU brand string (default "m1pro"), and ENGINETAILOR_CLEF_FRONTIER
# overrides that selection for tests and explicit use; the digests are computed
# from `PROTOCOLS` directly so they cannot change with the host. Digest of the
# m1pro binding set was first pinned 2026-10-10 (protocol_contract).
BINDINGS_SHA256 = {
    "m1pro": "8a71f46f2d7129e6c9398109137a2cba66d5e88b23d02d3cb7e186689b493579",
    "m4": "65831679b5881c3b00e04372e4b535b0a77136723a636e28daa2d97f9dbec54e",
}

CAMPAIGNS = {
    "m1pro": "clef-flash9b-m1pro-mlx-12h-20261010",
    "m4": "clef-flash9b-m4-ane-20261018",
}


@pytest.mark.parametrize("key", sorted(protocol.PROTOCOLS))
def test_frozen_evidence_and_caps_unchanged(key):
    selected = protocol.PROTOCOLS[key]
    digest = hashlib.sha256(json.dumps(selected["BINDINGS"], sort_keys=True).encode()).hexdigest()
    assert digest == BINDINGS_SHA256[key], f"{key} frozen bindings changed"
    assert selected["CAMPAIGN"] == CAMPAIGNS[key]
    assert "DEADLINE" in selected, f"{key} must carry its own campaign deadline"


def test_request_limits_unchanged():
    assert request_budget.LIMITS == {"total": 20, "worker": 16, "verifier": 4}


def test_extended_deadline():
    # The deadline belongs to the selected protocol: the M1 Pro keeps its historical
    # timestamp and the M4 carries the owner-set 30-day replacement.
    assert protocol.PROTOCOLS["m1pro"]["DEADLINE"] == "2026-10-11T09:24:14+00:00"
    assert protocol.PROTOCOLS["m4"]["DEADLINE"] == "2026-12-21T00:00:00+00:00"
    selected = protocol.PROTOCOLS[protocol.CHIP]["DEADLINE"]
    assert protocol.DEADLINE == (datetime.fromisoformat(selected) if selected else None)
    for value, before in (
        ("2026-10-11T09:24:14+00:00", datetime(2026, 10, 11, 2, tzinfo=timezone.utc)),
        ("2026-12-21T00:00:00+00:00", datetime(2026, 12, 20, 2, tzinfo=timezone.utc)),
    ):
        deadline = datetime.fromisoformat(value)
        with mock.patch.object(protocol, "DEADLINE", deadline), \
                mock.patch.object(protocol, "datetime") as clock:
            clock.now.return_value = before
            assert protocol.remaining_seconds(600) == 600
            clock.now.return_value = deadline
            with pytest.raises(ValueError, match="deadline"):
                protocol.remaining_seconds(600)


def test_unconfigured_deadline_refuses_to_run():
    with mock.patch.object(protocol, "DEADLINE", None):
        with pytest.raises(ValueError, match="owner-approved"):
            protocol.remaining_seconds(600)


def test_current_ledger_mirror_accepted_old_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(explore_gate, "ROOT", tmp_path / "checkout")
    for campaign, valid in ((protocol.EXECUTION_CAMPAIGN_PATH, True), (protocol.CAMPAIGN_PATH, False)):
        ledger = tmp_path / campaign / "request-budgets" / "test-round.jsonl"
        ledger.parent.mkdir(parents=True)
        monkeypatch.setenv("ENGINETAILOR_REQUEST_BUDGET", str(ledger))
        if valid:
            explore_gate.mirror_evidence()
        else:
            with pytest.raises(ValueError, match="noncanonical"):
                explore_gate.mirror_evidence()


def test_explore_context_checks_real_execution_directory_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "DATA_ROOT", tmp_path)
    amendment = tmp_path / "cap.md"
    amendment.write_text("fixed request cap")
    performance = tmp_path / protocol.CAMPAIGN_PATH / "amendments/PERFORMANCE-SHARE-v3.md"
    performance.parent.mkdir(parents=True)
    performance.write_text("fixed performance policy")
    from enginetailor.models.clef_flash.contract import sha256
    monkeypatch.setattr(explore_gate, "PERFORMANCE_AMENDMENT_SHA256", sha256(performance))
    contract = {"request_protocol": {
        "validation_protocol_version": 2, "validation_scope": "exploration",
        "model_request_limit": 20, "worker_request_limit": 16, "verifier_request_limit": 4,
        "protocol_amendment_path": "cap.md", "protocol_amendment_sha256": sha256(amendment),
        "performance_amendment_path": str(performance.relative_to(tmp_path)),
        "performance_amendment_sha256": sha256(performance), "round_id": "fresh-round"}}
    monkeypatch.setenv("ENGINETAILOR_REQUEST_ROUND", "fresh-round")
    monkeypatch.setenv("ENGINETAILOR_REQUEST_ROLE", "worker")
    with mock.patch("orchestrate.task_contract.verify_compiled_contract", return_value=contract), \
            mock.patch.object(protocol, "validate_environment", side_effect=RuntimeError("reached environment check")):
        for campaign, message in ((protocol.EXECUTION_CAMPAIGN_PATH, "reached environment check"),
                                  (protocol.CAMPAIGN_PATH, "canonical campaign")):
            monkeypatch.setenv("ENGINETAILOR_REQUEST_BUDGET", str(tmp_path / campaign / "request-budgets/fresh-round.jsonl"))
            with pytest.raises((RuntimeError, ValueError), match=message):
                explore_gate.context()
