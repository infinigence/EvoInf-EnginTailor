"""The native-engine gate only restates the pinned native judge's full-tier verdict."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from enginetailor.models.inkling2 import gate_native_judge as gate
from orchestrate import acceptance_runner
from orchestrate.gate_registry import capability

COMMIT = "a" * 40
BASELINE = "b" * 64
EVALUATORS = "c" * 64
CONFIG = {
    "full_baseline": "/pinned/baseline-full.json",
    "pins": {"/pinned/baseline-full.json": BASELINE},
    "noise": {"ttft": 0.02, "suite": 0.03},
    "evaluator_paths": [],
}


def admitted_row(**overrides) -> dict:
    row = {
        "schema": gate.SCHEMA, "engine": gate.ENGINE, "candidate_commit": COMMIT, "tier": "full",
        "status": "measured", "verdict": "ADMITTED", "trial": 7, "baseline_sha256": BASELINE,
        "evaluators_sha256": EVALUATORS, "semantic": "PASS", "garbled": 0,
        "cell_changes": {"e1k/o1024": {"ttft_s": -0.10}, "e100k/o8192": {"ttft_s": 0.019}},
        "suite_change": -0.041, "suite_request_latency_s": 675.0, "evidence": "/trial/7",
    }
    row.update(overrides)
    return row


def receipts_from(rows):
    def lookup(row):
        return dict(row)
    return lookup


def decide(rows, **kwargs):
    kwargs.setdefault("receipts", receipts_from(rows))
    return gate.decide(COMMIT, rows, config=CONFIG, evaluators=kwargs.pop("evaluators", EVALUATORS), **kwargs)


def test_admitted_full_trial_passes():
    passed, reasons, admitted = decide([admitted_row()])
    assert passed and not reasons and [r["trial"] for r in admitted] == [7]


@pytest.mark.parametrize("override, fragment", [
    ({"verdict": "NOT_SIGNIFICANT"}, "not ADMITTED"),
    ({"semantic": "FAIL"}, "semantic"),
    ({"garbled": 1}, "garbled"),
    ({"suite_change": -0.029}, "suite change"),
    ({"cell_changes": {"e10k/o1024": {"ttft_s": 0.021}}}, "TTFT"),
    ({"baseline_sha256": "d" * 64}, "baseline"),
    ({"evaluators_sha256": "e" * 64}, "evaluator digest"),
    ({"schema": "other"}, "schema"),
])
def test_any_inconsistent_admission_fails(override, fragment):
    passed, reasons, _ = decide([admitted_row(**override)])
    assert not passed and any(fragment in reason for reason in reasons), reasons


def test_fast_or_other_commit_rows_do_not_count():
    passed, reasons, _ = decide([admitted_row(tier="fast"), admitted_row(candidate_commit="f" * 40)])
    assert not passed and "no measured full-tier" in reasons[0]


def test_a_contrary_measured_full_trial_blocks_optional_stopping():
    rows = [admitted_row(), admitted_row(trial=8, verdict="NOT_SIGNIFICANT", suite_change=-0.01)]
    passed, reasons, _ = decide(rows)
    assert not passed and "trial 8 NOT_SIGNIFICANT" in reasons[0]


def test_unmeasured_rows_are_ignored_but_never_pass_alone():
    passed, _, _ = decide([admitted_row(status="memory_abort", verdict="NO_RESULT")])
    assert not passed
    passed, _, _ = decide([admitted_row(), admitted_row(trial=9, status="error", verdict="NO_RESULT")])
    assert passed


def test_receipt_must_exist_and_agree():
    passed, reasons, _ = decide([admitted_row()], receipts=lambda row: None)
    assert not passed and "receipt missing" in reasons[0]
    passed, reasons, _ = decide([admitted_row()], receipts=lambda row: dict(row, verdict="REJECTED"))
    assert not passed and "receipt verdict" in reasons[0]


def test_negative_control_convicts_every_perturbation_of_an_admitted_commit(capsys):
    rows = [admitted_row()]
    ok, survivors = gate.negative_control(COMMIT, rows, config=CONFIG, evaluators=EVALUATORS,
                                          receipts=receipts_from(rows))
    assert ok and survivors == []
    assert capsys.readouterr().out.count("convicted") == 5


def test_judge_config_pin_and_pinned_inputs(tmp_path: Path):
    pinned = tmp_path / "baseline.json"
    pinned.write_text("{}")
    config = dict(CONFIG, evidence_root=str(tmp_path), full_baseline=str(pinned),
                  pins={str(pinned): hashlib.sha256(b"{}").hexdigest()})
    path = tmp_path / "judge.json"
    path.write_text(json.dumps(config))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert gate.load_judge(path, digest)["full_baseline"] == str(pinned)
    with pytest.raises(ValueError, match="changed"):
        gate.load_judge(path, "0" * 64)
    pinned.write_text("{\"edited\": true}")
    with pytest.raises(ValueError, match="pinned input changed"):
        gate.load_judge(path, digest)


def test_evaluator_digest_matches_the_judge_formula(tmp_path: Path):
    (tmp_path / "e.py").write_text("x = 1\n")
    expected = hashlib.sha256(json.dumps(
        {"e.py": hashlib.sha256(b"x = 1\n").hexdigest()}, sort_keys=True).encode()).hexdigest()
    assert gate.evaluator_digest(tmp_path, ["e.py"]) == expected


def test_registered_as_trusted_entry_from_the_control_checkout():
    registered = capability("enginetailor.models.inkling2.gate_native_judge")
    assert registered.trusted_entry and registered.allowed_flags == frozenset()
    assert registered.smoke_module == "enginetailor.models.inkling2.smoke"
    root = Path(acceptance_runner.__file__).resolve().parents[1]
    assert (root / "enginetailor/models/inkling2/gate_native_judge.py").is_file()


def test_main_fails_closed_with_one_verdict_line(monkeypatch, capsys):
    monkeypatch.setattr(gate, "load_judge", lambda: (_ for _ in ()).throw(ValueError("judge config changed")))
    assert gate.main(["--commit", COMMIT]) == 1
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(("GATE", "CONTROL"))]
    assert lines == ["GATE FAIL: native judge evidence unavailable: ValueError: judge config changed"]
