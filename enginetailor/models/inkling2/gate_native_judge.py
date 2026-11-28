"""Native-engine acceptance for Inkling-2-Mini: the trusted native judge's own receipt.

Campaign ``inkling2-native-m5ultra`` admits a candidate only through the
pinned native judge (``orchestrate/inkling2_native_judge.py``): semantic PASS,
0 garbled, no cell TTFT regression > 2 % and a suite gain > 3 % against the
stored oMLX MTP-off baseline, at the full tier. This module measures nothing
and decides nothing of its own. It reports GATE PASS only when the judge's
ledger already holds that verdict for the exact commit, and it re-derives the
verdict from the judge-written numbers so that a mislabelled row cannot pass.

The adjudicator is kept out of the caller's hands:

* the judge config is hash-pinned here, and every file the config pins
  (judge scripts and stored baselines) must still match;
* ledger rows and per-trial receipts are written only by the judge service;
* every measured full-tier trial of the commit must be ADMITTED (no optional
  stopping across repeated trials);
* the trusted evaluator digest is recomputed from the runtime worktree and
  must equal the digest the judge recorded.

Anyone can re-run the decision from outside the campaign:
``python enginetailor/models/inkling2/gate_native_judge.py --commit <40-hex>``.

``--negative-control`` replays the same decision on perturbed copies of the
commit's real ledger rows: an unknown commit, verdicts flipped to
NOT_SIGNIFICANT, a changed evaluator digest, a contradicting REJECTED trial,
and a missing receipt. Every copy must be convicted.

Owner delegation: campaigns/inkling2-native-m5ultra/OWNER-NOTE-20261124T0716-manager-decides.md.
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

JUDGE_CONFIG = Path.home() / ".config" / "enginetailor" / "inkling2-native-judge" / "judge.json"
JUDGE_CONFIG_SHA256 = "5e9eb3cac356e8d6f9685acc7ff3bdfef0e144ef96f33b48627fc5c2bc5bf3a7"
ENGINE = "enginetailor-native"
SCHEMA = "enginetailor.inkling2-native-trial.v1"
TIER = "full"
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_judge(config_path: Path = JUDGE_CONFIG, pinned_sha256: str = JUDGE_CONFIG_SHA256) -> dict:
    """The pinned judge config, after checking every input it pins."""
    actual = sha256_file(config_path)
    if actual != pinned_sha256:
        raise ValueError(f"judge config {config_path} changed: sha256 {actual} != pinned {pinned_sha256}")
    config = json.loads(Path(config_path).read_text())
    for name in ("evidence_root", "full_baseline", "evaluator_paths", "pins", "noise"):
        if name not in config:
            raise ValueError(f"judge config lacks {name!r}")
    for path, expected in config["pins"].items():
        if sha256_file(Path(path)) != expected:
            raise ValueError(f"judge-pinned input changed since the judge was configured: {path}")
    if config["full_baseline"] not in config["pins"]:
        raise ValueError("judge config does not pin its full-tier baseline")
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
    """The judge's evaluator content address, recomputed over ``worktree``."""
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
    """Return (passed, reasons, admitted_rows) for ``commit`` over judge ledger ``rows``.

    ``receipts`` maps a row to the judge's per-trial receipt (or None).
    """
    reasons = []
    mine = [r for r in rows if r.get("engine") == ENGINE and r.get("candidate_commit") == commit
            and r.get("tier") == TIER]
    measured = [r for r in mine if r.get("status") == "measured"]
    if not measured:
        others = ", ".join(f"trial {r.get('trial')} {r.get('status')}" for r in mine) or "none"
        return False, [f"no measured full-tier native judge trial for {commit} (rows: {others})"], []
    contrary = [r for r in measured if r.get("verdict") != "ADMITTED"]
    if contrary:
        reasons.append("measured full-tier trials of this commit that are not ADMITTED: "
                       + ", ".join(f"trial {r.get('trial')} {r.get('verdict')}" for r in contrary))
    baseline = config["pins"][config["full_baseline"]]
    ttft_noise = float(config["noise"]["ttft"])
    suite_noise = float(config["noise"]["suite"])
    admitted = [r for r in measured if r.get("verdict") == "ADMITTED"]
    for row in admitted:
        tag = f"trial {row.get('trial')}"
        if row.get("schema") != SCHEMA:
            reasons.append(f"{tag}: schema {row.get('schema')!r} != {SCHEMA!r}")
        if row.get("baseline_sha256") != baseline:
            reasons.append(f"{tag}: not judged against the pinned full-tier baseline")
        if row.get("evaluators_sha256") != evaluators:
            reasons.append(f"{tag}: recorded evaluator digest differs from the runtime worktree's")
        if row.get("semantic") != "PASS":
            reasons.append(f"{tag}: semantic={row.get('semantic')!r}")
        if row.get("garbled") != 0:
            reasons.append(f"{tag}: garbled={row.get('garbled')!r}")
        changes = row.get("cell_changes")
        if not isinstance(changes, dict) or not changes:
            reasons.append(f"{tag}: no per-cell changes recorded")
        else:
            for cell, values in sorted(changes.items()):
                ttft = (values or {}).get("ttft_s")
                if ttft is None or ttft > ttft_noise:
                    reasons.append(f"{tag}: {cell} TTFT change {ttft!r} exceeds {ttft_noise:.0%}")
        change = row.get("suite_change")
        if not isinstance(change, (int, float)) or change > -suite_noise:
            reasons.append(f"{tag}: suite change {change!r} does not clear -{suite_noise:.0%}")
        receipt = receipts(row)
        if not isinstance(receipt, dict):
            reasons.append(f"{tag}: judge receipt missing at {row.get('evidence')}")
        else:
            for key in ("trial", "candidate_commit", "tier", "verdict", "suite_request_latency_s", "evaluators_sha256"):
                if receipt.get(key) != row.get(key):
                    reasons.append(f"{tag}: receipt {key} {receipt.get(key)!r} != ledger {row.get(key)!r}")
    return not reasons, reasons, admitted


def negative_control(commit: str, rows: list, *, config: dict, evaluators: str, receipts) -> tuple:
    """Every perturbed copy of the commit's real evidence must be convicted."""
    mine = [r for r in rows if r.get("candidate_commit") == commit]
    cases = {}
    cases["unknown commit"] = ("0" * 40, rows, evaluators, receipts)
    flipped = [dict(r, verdict="NOT_SIGNIFICANT") if r in mine else r for r in rows]
    cases["verdicts flipped"] = (commit, flipped, evaluators, receipts)
    cases["evaluator digest changed"] = (commit, rows, "f" * 64, receipts)
    contradiction = copy.deepcopy(mine[-1]) if mine else {"engine": ENGINE, "candidate_commit": commit}
    contradiction.update(tier=TIER, status="measured", verdict="REJECTED", trial=-1)
    cases["contradicting trial"] = (commit, rows + [contradiction], evaluators, receipts)
    cases["receipt missing"] = (commit, rows, evaluators, lambda row: None)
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
    parser.add_argument("--runtime-worktree", type=Path, default=Path.cwd(),
                        help="candidate checkout (its HEAD is the commit under test)")
    parser.add_argument("--commit", help="audit an explicit commit instead of the worktree HEAD")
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
            evaluators = None
            for row in rows:
                if row.get("candidate_commit") == commit and row.get("evaluators_sha256"):
                    evaluators = row["evaluators_sha256"]
            print("audit mode: evaluator digest taken from the judge's own row (no worktree)")
        else:
            evaluators = evaluator_digest(worktree, config["evaluator_paths"])
        print(f"native judge gate: commit {commit}; ledger rows {len(rows)}; evaluators {evaluators}")
    except Exception as exc:  # noqa: BLE001 -- fail closed with a single verdict line
        print(f"{label} FAIL: native judge evidence unavailable: {type(exc).__name__}: {exc}")
        return 1
    if args.negative_control:
        ok, survivors = negative_control(commit, rows, config=config, evaluators=evaluators, receipts=read_receipt)
        if ok:
            print("CONTROL PASS: every perturbed copy of the judge evidence was convicted")
            return 0
        print(f"CONTROL FAIL: not convicted: {', '.join(survivors)}")
        return 1
    passed, reasons, admitted = decide(commit, rows, config=config, evaluators=evaluators, receipts=read_receipt)
    for reason in reasons:
        print(f"  - {reason}")
    if passed:
        best = min(admitted, key=lambda r: r["suite_request_latency_s"])
        print(f"GATE PASS: native judge trial {best['trial']} ADMITTED {commit} at full tier: "
              f"suite {best['suite_request_latency_s']:.2f} s ({best['suite_change']:+.2%} vs oMLX MTP-off), "
              f"semantic PASS, 0 garbled ({len(admitted)} admitted full trial(s), none contrary)")
        return 0
    print(f"GATE FAIL: no admissible native judge verdict for {commit}; "
          "submit it with orchestrate/inkling2_judge_service.py --engine native request --tier full")
    return 1


if __name__ == "__main__":
    sys.exit(main())
