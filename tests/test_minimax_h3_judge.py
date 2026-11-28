"""CPU-only tests for the MiniMax-H3 judge decision and the receipt-based campaign gate."""

from __future__ import annotations

import copy
import json

import pytest

from enginetailor.models.minimax_h3 import gate_judge
from orchestrate import minimax_h3_judge as judge

NOISE = {"cell": 0.03, "suite": 0.03}
BASE_COMMIT = "a" * 40
COMMIT = "b" * 40


BASE_S = {"s1-establish": 75.0, "s2-conflict": 78.0, "s3-intervene": 78.0, "s4-water": 200.0,
          "s5-realize": 78.0, "s6-night": 78.0}


def _record(changes=(-0.05,) * 6, exact=True, tier="full", status="measured"):
    cells = {}
    for cell, change in zip(BASE_S, changes):
        base = BASE_S[cell]
        cells[cell] = {"candidate_median_s": base * (1 + change), "baseline_median_s": base,
                       "change": change, "exact_runs": 2, "runs": 2}
    cand = sum(v["candidate_median_s"] for v in cells.values())
    base = sum(v["baseline_median_s"] for v in cells.values())
    runs = [{"arm": "candidate", "cell": c, "exact": exact} for c in cells] + \
           [{"arm": "baseline", "cell": c, "exact": True} for c in cells]
    return {"schema": judge.SCHEMA, "trial": 1, "tier": tier, "status": status, "candidate_commit": COMMIT,
            "baseline_commit": BASE_COMMIT, "evaluators_sha256": "e" * 64, "cells": cells, "runs": runs,
            "all_exact": exact, "suite_candidate_s": cand, "suite_baseline_s": base,
            "suite_change": cand / base - 1.0, "evidence": "/nonexistent"}


@pytest.mark.parametrize("record,tier,expected", [
    (_record(), "full", "ADMITTED"),
    (_record(), "fast", "SCREENED"),
    (_record(exact=False), "full", "REJECTED"),
    (_record(changes=(-0.10, +0.04, -0.10, -0.10, -0.10, -0.10)), "full", "REJECTED"),
    (_record(changes=(-0.01,) * 6), "full", "NOT_SIGNIFICANT"),
    (_record(status="error"), "full", "NO_RESULT"),
])
def test_judge_decide(record, tier, expected):
    assert judge.decide(tier, record, NOISE)[0] == expected


def test_judge_config_validation(tmp_path):
    pinned = tmp_path / "baseline.json"
    pinned.write_text("{}")
    config = {"schema": judge.CONFIG_SCHEMA, "repository": str(tmp_path), "lane_branch": "x",
              "evidence_root": str(tmp_path), "baseline_commit": BASE_COMMIT, "baseline_source_digest": "d" * 64,
              "baseline_binary_sha256": "c" * 64, "evaluator_paths": [], "noise": dict(NOISE),
              "memory_guard": {}, "prepare_max_bytes": 40 * 1024**3,
              "pins": {str(pinned): judge.digest(pinned)}}
    path = tmp_path / "judge.json"
    path.write_text(json.dumps(config))
    assert judge.load_config(path)["noise"] == NOISE
    pinned.write_text("{\"edited\": 1}")
    with pytest.raises(ValueError, match="pinned judge input changed"):
        judge.load_config(path)
    config["pins"] = {}
    config["noise"]["suite"] = 0.9
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="noise.suite"):
        judge.load_config(path)


def test_request_parser_refuses_numbers(tmp_path):
    good = tmp_path / "t1-full-1.json"
    good.write_text(json.dumps({"id": "t1-full-1", "candidate": COMMIT, "tier": "full"}))
    assert judge.parse_request(good)["tier"] == "full"
    bad = tmp_path / "t1-full-2.json"
    bad.write_text(json.dumps({"id": "t1-full-2", "candidate": COMMIT, "tier": "full", "suite_change": -0.5}))
    with pytest.raises(ValueError):
        judge.parse_request(bad)


GATE_CONFIG = {"noise": NOISE, "baseline_commit": BASE_COMMIT}


def _admitted_row():
    row = _record()
    row["verdict"] = judge.decide("full", row, NOISE)[0]
    return row


def _receipts(row):
    return copy.deepcopy(row)


def test_gate_judge_passes_a_real_admission():
    row = _admitted_row()
    passed, reasons, admitted = gate_judge.decide(COMMIT, [row], config=GATE_CONFIG, evaluators="e" * 64,
                                                  receipts=_receipts)
    assert passed, reasons
    assert len(admitted) == 1


def test_gate_judge_rejects_a_mislabelled_row():
    row = _record(changes=(-0.01,) * 6)
    row["verdict"] = "ADMITTED"  # a lie: the numbers do not clear the suite bar
    passed, reasons, _ = gate_judge.decide(COMMIT, [row], config=GATE_CONFIG, evaluators="e" * 64,
                                           receipts=_receipts)
    assert not passed and any("does not clear" in r for r in reasons)


def test_gate_judge_rejects_a_forged_suite_change():
    row = _admitted_row()
    row["suite_change"] = -0.5
    passed, reasons, _ = gate_judge.decide(COMMIT, [row], config=GATE_CONFIG, evaluators="e" * 64,
                                           receipts=_receipts)
    assert not passed and any("re-derive" in r for r in reasons)


def test_gate_judge_negative_control_convicts_every_case(capsys):
    row = _admitted_row()
    ok, survivors = gate_judge.negative_control(COMMIT, [row], config=GATE_CONFIG, evaluators="e" * 64,
                                                receipts=_receipts)
    assert ok, survivors
    assert capsys.readouterr().out.count("convicted") == 6


def test_gate_judge_fails_closed_without_a_pin():
    with pytest.raises(ValueError, match="not pinned"):
        gate_judge.load_judge(pinned_sha256="")


def test_tiers_cover_the_frozen_drama_cells():
    from enginetailor.models.minimax_h3 import contracts
    assert set(judge.TIERS["full"]["cells"]) == set(contracts.cell_ids()) == gate_judge.FULL_CELLS
    assert set(judge.TIERS["fast"]["cells"]) < set(judge.TIERS["full"]["cells"])
    assert judge.TIERS["fast"]["budget_s"] <= 20 * 60 and judge.TIERS["full"]["budget_s"] <= 30 * 60
    assert set(judge.TIERS["milestone"]["cells"]) == set(contracts.milestone_cell_ids())
    assert not set(contracts.milestone_cell_ids()) & set(contracts.cell_ids())
    assert judge.WARM_CELL in judge.TIERS["fast"]["cells"]
