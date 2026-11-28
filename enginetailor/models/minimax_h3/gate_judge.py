"""Campaign acceptance for MiniMax-H3: the trusted judge's own receipt, re-derived.

Campaign ``minimax-h3-native-m5ultra`` admits a candidate only through the pinned judge
(``orchestrate/minimax_h3_judge.py``) at the full tier. This module measures nothing. It
prints GATE PASS only when the judge ledger already holds ADMITTED for the exact commit, and it
re-derives that verdict from the judge-written numbers, so a mislabelled row cannot pass:

* the judge config is hash-pinned here, and every file the config pins must still match;
* every measured full-tier trial of the commit must be ADMITTED (no optional stopping);
* each admitted row must show every candidate run byte-identical, no cell slower than its
  paired baseline by more than ``noise.cell`` and a suite change below ``-noise.suite``;
* the evaluator digest is recomputed from the runtime worktree and must equal the judge's;
* the per-trial receipt must agree with the ledger row.

``--negative-control`` replays the decision on perturbed copies of the commit's real rows
(unknown commit, flipped verdict, changed evaluator digest, a contradicting REJECTED trial, a
non-exact run, a missing receipt); every copy must be convicted.

Standard library only (the verifier runs Python 3.9).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

JUDGE_CONFIG = Path.home() / ".config" / "enginetailor" / "minimax-h3-judge" / "judge.json"
# Set by the owner when the judge config is first written; empty fails closed.
JUDGE_CONFIG_SHA256 = "1b87bdc6df057126b9fd3cbeb9cf607dd580f007ff9d6a6ff0a6a257ed3f897d"
SCHEMA = "enginetailor.minimax-h3-trial.v1"
TIER = "full"
FULL_CELLS = {"s1-establish", "s2-conflict", "s3-intervene", "s4-water", "s5-realize", "s6-night"}
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_judge(config_path: Path = JUDGE_CONFIG, pinned_sha256: str = JUDGE_CONFIG_SHA256) -> dict:
    if not pinned_sha256:
        raise ValueError("JUDGE_CONFIG_SHA256 is not pinned yet")
    actual = sha256_file(config_path)
    if actual != pinned_sha256:
        raise ValueError(f"judge config {config_path} changed: sha256 {actual} != pinned {pinned_sha256}")
    config = json.loads(Path(config_path).read_text())
    for name in ("evidence_root", "evaluator_paths", "pins", "noise", "baseline_commit"):
        if name not in config:
            raise ValueError(f"judge config lacks {name!r}")
    for path, expected in config["pins"].items():
        if sha256_file(Path(path)) != expected:
            raise ValueError(f"judge-pinned input changed since the judge was configured: {path}")
    return config


def ledger_rows(config: dict) -> list:
    path = Path(config["evidence_root"]) / "ledger" / "trials.jsonl"
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"ledger line {number} is not an object")
            rows.append(row)
    return rows


def evaluator_digest(worktree: Path, evaluator_paths: list) -> str:
    digests = {p: sha256_file(Path(worktree) / p) for p in evaluator_paths}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def read_receipt(row: dict):
    evidence = row.get("evidence")
    if not isinstance(evidence, str) or not evidence:
        return None
    try:
        return json.loads((Path(evidence) / "receipt.json").read_text())
    except (OSError, ValueError):
        return None


def decide(commit: str, rows: list, *, config: dict, evaluators: str, receipts) -> tuple:
    reasons = []
    mine = [r for r in rows if r.get("candidate_commit") == commit and r.get("tier") == TIER]
    measured = [r for r in mine if r.get("status") == "measured"]
    if not measured:
        others = ", ".join(f"trial {r.get('trial')} {r.get('status')}" for r in mine) or "none"
        return False, [f"no measured full-tier judge trial for {commit} (rows: {others})"], []
    contrary = [r for r in measured if r.get("verdict") != "ADMITTED"]
    if contrary:
        reasons.append("measured full-tier trials of this commit that are not ADMITTED: "
                       + ", ".join(f"trial {r.get('trial')} {r.get('verdict')}" for r in contrary))
    cell_noise, suite_noise = float(config["noise"]["cell"]), float(config["noise"]["suite"])
    admitted = [r for r in measured if r.get("verdict") == "ADMITTED"]
    for row in admitted:
        tag = f"trial {row.get('trial')}"
        if row.get("schema") != SCHEMA:
            reasons.append(f"{tag}: schema {row.get('schema')!r} != {SCHEMA!r}")
        if row.get("baseline_commit") != config["baseline_commit"]:
            reasons.append(f"{tag}: not judged against the pinned baseline commit")
        if row.get("evaluators_sha256") != evaluators:
            reasons.append(f"{tag}: recorded evaluator digest differs from the runtime worktree's")
        runs = row.get("runs") or []
        cand = [r for r in runs if str(r.get("arm", "")).startswith("candidate")]
        if not cand or not all(r.get("exact") is True for r in cand) or row.get("all_exact") is not True:
            reasons.append(f"{tag}: not every candidate run is byte-identical to the frozen capture")
        cells = row.get("cells")
        if not isinstance(cells, dict) or set(cells) != FULL_CELLS:
            reasons.append(f"{tag}: full tier must cover exactly the six frozen cells")
        else:
            for cell, values in sorted(cells.items()):
                change = (values or {}).get("change")
                if not isinstance(change, (int, float)) or change > cell_noise:
                    reasons.append(f"{tag}: {cell} change {change!r} exceeds {cell_noise:.0%}")
            try:
                cand_suite = sum(v["candidate_median_s"] for v in cells.values())
                base_suite = sum(v["baseline_median_s"] for v in cells.values())
                derived = cand_suite / base_suite - 1.0
            except (KeyError, TypeError, ZeroDivisionError):
                derived = None
            if derived is None or abs(derived - float(row.get("suite_change", 1e9))) > 1e-9:
                reasons.append(f"{tag}: suite change does not re-derive from the per-cell medians")
            elif derived > -suite_noise:
                reasons.append(f"{tag}: suite change {derived:+.2%} does not clear -{suite_noise:.0%}")
        receipt = receipts(row)
        if not isinstance(receipt, dict):
            reasons.append(f"{tag}: judge receipt missing at {row.get('evidence')}")
        else:
            for key in ("trial", "candidate_commit", "tier", "verdict", "suite_change", "evaluators_sha256"):
                if receipt.get(key) != row.get(key):
                    reasons.append(f"{tag}: receipt {key} {receipt.get(key)!r} != ledger {row.get(key)!r}")
    return not reasons, reasons, admitted


def negative_control(commit: str, rows: list, *, config: dict, evaluators: str, receipts) -> tuple:
    mine = [r for r in rows if r.get("candidate_commit") == commit]
    cases = {"unknown commit": ("0" * 40, rows, evaluators, receipts),
             "verdicts flipped": (commit, [dict(r, verdict="NOT_SIGNIFICANT") if r in mine else r for r in rows],
                                  evaluators, receipts),
             "evaluator digest changed": (commit, rows, "f" * 64, receipts),
             "receipt missing": (commit, rows, evaluators, lambda row: None)}
    contradiction = copy.deepcopy(mine[-1]) if mine else {"candidate_commit": commit}
    contradiction.update(tier=TIER, status="measured", verdict="REJECTED", trial=-1)
    cases["contradicting trial"] = (commit, rows + [contradiction], evaluators, receipts)
    inexact = []
    for row in rows:
        if row in mine and row.get("runs"):
            row = copy.deepcopy(row)
            # Perturb a CANDIDATE run: the last run of a trial is often a baseline run.
            cand = [r for r in row["runs"] if str(r.get("arm", "")).startswith("candidate")]
            if cand:
                cand[-1]["exact"] = False
        inexact.append(row)
    cases["one run not exact"] = (commit, inexact, evaluators, receipts)
    survivors = []
    for name, (case_commit, case_rows, case_evaluators, case_receipts) in cases.items():
        passed, _, _ = decide(case_commit, case_rows, config=config, evaluators=case_evaluators,
                              receipts=case_receipts)
        print(f"control case: {name}: {'NOT CONVICTED' if passed else 'convicted'}")
        if passed:
            survivors.append(name)
    return not survivors, survivors


def git_head(worktree: Path) -> str:
    return subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runtime-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--commit")
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    label = "CONTROL" if args.negative_control else "GATE"
    try:
        worktree = args.runtime_worktree.resolve()
        commit = args.commit or git_head(worktree)
        if not _COMMIT.fullmatch(commit):
            raise ValueError(f"commit must be 40 lowercase hex: {commit!r}")
        config = load_judge()
        rows = ledger_rows(config)
        if args.commit:
            evaluators = next((r["evaluators_sha256"] for r in reversed(rows)
                               if r.get("candidate_commit") == commit and r.get("evaluators_sha256")), None)
        else:
            evaluators = evaluator_digest(worktree, config["evaluator_paths"])
    except Exception as exc:  # noqa: BLE001 -- fail closed with a single verdict line
        print(f"{label} FAIL: judge evidence unavailable: {type(exc).__name__}: {exc}")
        return 1
    if args.negative_control:
        ok, survivors = negative_control(commit, rows, config=config, evaluators=evaluators, receipts=read_receipt)
        print("CONTROL PASS: every perturbed copy of the judge evidence was convicted" if ok
              else f"CONTROL FAIL: not convicted: {', '.join(survivors)}")
        return 0 if ok else 1
    passed, reasons, admitted = decide(commit, rows, config=config, evaluators=evaluators, receipts=read_receipt)
    for reason in reasons:
        print(f"  - {reason}")
    if passed:
        top = min(admitted, key=lambda r: r["suite_change"])
        print(f"GATE PASS: judge trial {top['trial']} ADMITTED {commit} at full tier: suite "
              f"{top['suite_candidate_s']:.2f} s vs paired baseline {top['suite_baseline_s']:.2f} s "
              f"({top['suite_change']:+.2%}), every run byte-identical ({len(admitted)} admitted, none contrary)")
        return 0
    print(f"GATE FAIL: no admissible judge verdict for {commit}; submit it with "
          "orchestrate/minimax_h3_judge.py request --tier full")
    return 1


if __name__ == "__main__":
    sys.exit(main())
