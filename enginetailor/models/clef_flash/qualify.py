"""Margin-aware qualification of the selected Clef engine on the at-risk requests (default) or all 542.

Owner rule (2026-10-15): no decision whose stock top-two margin is at least 2% may change its
stock top label; near-ties below 2% may change but every change is recorded; per suite, the
candidate may have at most one fewer correct decision than stock. The 2% threshold was set
after the first g20 qualification run (7 changes, all at stock margins of 1.25% or less), so
that run is not a prospective test of it. Confident changes accepted by name (owner decision
2026-10-16, user decision 2026-10-17; ACCEPTED_FLIPS) are reported; any other confident change fails.

Scope (user decision 2026-10-17: run a subset, also for the final check): by default only the
at-risk requests run, every request with a decision at stock margin below AT_RISK_MARGIN (164 of 542;
near-ties included, so per-suite correct counts are exact). A decision at stock margin m changes its
label only when its probabilities move by more than m/2 (flip ratio = drift / (m/2) above 1). Four
stored 542-request runs (g20, S35, C14, m1pro_mlp_frontier) gave the same confident flips, near-tie flips and suite
losses on the subset as on all 542, and kept every decision outside the subset at flip ratio <= 0.52
while the subset's [4%, 8%) band reached 0.60-0.84. If that band reaches FLIP_RATIO_GUARD, the
perturbation has reached the subset's edge: the subset verdict fails and `--full` must be run.
`--full` runs all 542 requests.
`--images` checks the pinned image corpus with its own frozen stock outputs;
its probes still come from the text corpus. Image at-risk runs enforce the guard.

M4 (chip key "m4"; user 2026-10-18, against the stock originals frozen on the M4): the M4 MLP frontier is
accepted with one more named flip, at most SUITE_CORRECT_LOSS_LIMITS correct decisions fewer in typed-test,
and the flip-ratio guard reported but not enforced (FLIP_RATIO_GUARD_WAIVER; the user chose not to run the
full 542). On the M1 Pro (chip key "m1pro", the default) none of these apply. `chip.key()` selects the rule
on the same host as the protocol (`protocol_contract`). The selected engine runs in an isolated subprocess
(gate.collect: the selected requests, the fresh, reverse and repeated probes and the over-limit refusal).
Probability drift and the protected comparator's old limits are reported, not enforced. Run it
under orchestrate.lock_run like every model run.

    python -m enginetailor.models.clef_flash.qualify            # at-risk subset (default)
    python -m enginetailor.models.clef_flash.qualify --full     # all 542 requests
    python -m enginetailor.models.clef_flash.qualify --images   # the image corpus (at-risk; with --full all rows)
    python -m enginetailor.models.clef_flash.qualify --rejudge runs/clef-qualify/RUN   # same outputs, this rule
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

from . import chip
from .contract import read_json, sha256
from .protocol_contract import load_experiment, source_commit, validate_bindings, validate_environment
from .review import compare, read_rows

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "runs" / "clef-qualify"
COLLECTION_TIMEOUT_S = 7200
CONFIDENT_MARGIN = 0.02
MAX_SUITE_CORRECT_LOSS = 1
AT_RISK_MARGIN = 0.08
FLIP_RATIO_BAND = (0.04, 0.08)
FLIP_RATIO_GUARD = 0.9
# (request id, question) -> why the owner accepted that confident change.
_ACCEPTED_FLIPS_M1PRO = {
    ("customer_service_000060", "needs_human"): (
        "owner 2026-10-16: stock true at margin 3.03%; the shipped g20 engine moves it to 1.86% and "
        "layer-stack S01 (attention projections through the g20 kernel) flips it to false; accuracy "
        "unchanged (typed-test +2 correct)"),
    ("agent_trace_observability_000036", "needs_review"): (
        "user 2026-10-17 (我同意): stock true at margin 2.05%; the GPU+ANE M1 Pro MLP frontier (int8 Neural Engine "
        "share of the MLPs) moves it by 1.03% to false, C14 by 0.63%; no suite loses a correct decision"),
}
# Each chip's rule. "m1pro" is the M1 Pro lane's rule unchanged; "m4" adds the user's 2026-10-18 M4 decisions.
RULES = {
    "m1pro": dict(
        ACCEPTED_FLIPS=_ACCEPTED_FLIPS_M1PRO,
        SUITE_CORRECT_LOSS_LIMITS={},
        SUITE_CORRECT_LOSS_AUTHORITY=None,
        FLIP_RATIO_GUARD_WAIVER=None,
    ),
    "m4": dict(
        ACCEPTED_FLIPS={
            **_ACCEPTED_FLIPS_M1PRO,
            ("incidents-04-en", "severity"): (
                "user 2026-10-18 (M4 lane, accept without the full 542): M4 stock 3 (gold) at margin 3.28%; m4a012 "
                "gives 1 at margin 0.34%, the label of the M1 Pro stock (margin 1.23%)"),
        },
        # Per-suite correct-loss limits above MAX_SUITE_CORRECT_LOSS, with the decision that set them.
        SUITE_CORRECT_LOSS_LIMITS={"typed-test": 5},
        SUITE_CORRECT_LOSS_AUTHORITY=(
            "user 2026-10-18 (M4 lane): m4a012 against the M4 stock has 5 fewer correct typed-test decisions on the "
            "at-risk subset: 3 where the M4 stock differs from the M1 Pro stock and m4a012 agrees with the M1 Pro "
            "stock, the accepted agent_trace_observability_000036, and 3 near-tie changes, against 2 gains"),
        # When set, the at-risk flip-ratio guard is reported but does not fail the verdict.
        FLIP_RATIO_GUARD_WAIVER=(
            "user 2026-10-18 (M4 lane): accept m4a012 without the full 542 although the [4%, 8%) band reached 0.933"),
    ),
}
CHIP = chip.key()
ACCEPTED_FLIPS = dict(RULES[CHIP]["ACCEPTED_FLIPS"])
SUITE_CORRECT_LOSS_LIMITS = dict(RULES[CHIP]["SUITE_CORRECT_LOSS_LIMITS"])
SUITE_CORRECT_LOSS_AUTHORITY = RULES[CHIP]["SUITE_CORRECT_LOSS_AUTHORITY"]
FLIP_RATIO_GUARD_WAIVER = RULES[CHIP]["FLIP_RATIO_GUARD_WAIVER"]


def at_risk(cases, labels, original):
    """The requests with any decision at stock top-two margin below AT_RISK_MARGIN, in corpus order."""
    stock = compare(cases, labels, original, original)
    keep = {case["id"] for case in stock["cases"]
            if any(decision["stock_margin"] < AT_RISK_MARGIN for decision in case["decisions"])}
    picked = [(case, row) for case, row in zip(cases, original) if case["id"] in keep]
    return [c for c, _ in picked], {c["id"]: labels[c["id"]] for c, _ in picked}, [r for _, r in picked]


def band_flip_ratio(report):
    """Largest probability drift over half the stock margin among decisions in FLIP_RATIO_BAND."""
    lo, hi = FLIP_RATIO_BAND
    return max((d["max_abs"] / (d["stock_margin"] / 2) for case in report["cases"] for d in case["decisions"]
                if lo <= d["stock_margin"] < hi), default=0.0)


def compare_margin_aware(cases, labels, original, candidate):
    """Apply the owner rule on top of the protected comparator (whose own limits are reported).

    Coverage and output validity stay hard failures (compare raises).
    """
    report = compare(cases, labels, original, candidate)
    suites = {case["id"]: case["suite"] for case in cases}
    confident, near_ties, accepted = [], [], []
    correct = {"stock": Counter(), "candidate": Counter()}
    for case in report["cases"]:
        for decision in case["decisions"]:
            suite = suites[case["id"]]
            correct["stock"][suite] += decision["stock_correct"]
            correct["candidate"][suite] += decision["candidate_correct"]
            if decision["stock_label"] != decision["candidate_label"]:
                row = [case["id"], decision["question"], decision["stock_margin"]]
                if decision["stock_margin"] < CONFIDENT_MARGIN:
                    near_ties.append(row)
                else:
                    (accepted if tuple(row[:2]) in ACCEPTED_FLIPS else confident).append(row)
    losses = {suite: correct["stock"][suite] - correct["candidate"][suite] for suite in correct["stock"]}
    failures = [f"top-label: {len(confident)} decisions with stock margin >= {CONFIDENT_MARGIN} changed"] if confident else []
    limits = {suite: SUITE_CORRECT_LOSS_LIMITS.get(suite, MAX_SUITE_CORRECT_LOSS) for suite in losses}
    failures += [f"quality: {suite} lost {loss} correct decisions" for suite, loss in losses.items()
                 if loss > limits[suite]]
    report.update(rule=f"no change at stock margin >= {CONFIDENT_MARGIN}; per-suite correct loss <= {MAX_SUITE_CORRECT_LOSS}"
                       + "".join(f", {suite} <= {limit}" for suite, limit in sorted(SUITE_CORRECT_LOSS_LIMITS.items())),
                  probability_rule_failures=report["failures"], confident_flips=confident, near_tie_flips=near_ties,
                  accepted_flips=[row + [ACCEPTED_FLIPS[tuple(row[:2])]] for row in accepted],
                  suite_correct=dict(stock=dict(correct["stock"]), candidate=dict(correct["candidate"])),
                  suite_correct_loss=losses, failures=failures, passed=not failures)
    return report


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def judge(run_dir, cases, labels, original, commit, suffix="", scope="full", corpus=None):
    """corpus = the full (cases, labels, original) for the probes when `cases` is the at-risk subset."""
    from .gate import quality_reports

    runtime = read_json((run_dir / "runtime.json").read_text())
    if runtime.get("source_commit") != commit:
        raise ValueError("collector runtime source commit differs")
    candidate = read_rows(run_dir / "outputs.jsonl")
    report = compare_margin_aware(cases, labels, original, candidate)
    save(run_dir / f"comparison{suffix}.json", report)
    probes = read_json((run_dir / "probes.json").read_text())
    all_cases, all_labels, all_original = corpus or (cases, labels, original)
    expected_ids = [all_cases[0]["id"], all_cases[8]["id"], all_cases[8]["id"], all_cases[0]["id"]] + [all_cases[8]["id"]] * 8
    indexed = {c["id"]: (c, r) for c, r in zip(all_cases, all_original)}
    probe_confident = []
    for probe in probes["rows"]:
        case, stock = indexed[probe["id"]]
        probe_confident += compare_margin_aware([case], {case["id"]: all_labels[case["id"]]}, [stock], [probe])["confident_flips"]
    memory = [row["active"] for row in probes["rows"][-4:]]
    checks = {"margin_rule": report["passed"],
              "probe_coverage": [row["id"] for row in probes["rows"]] == expected_ids,
              "probe_no_confident_flips": not probe_confident,
              "overlimit_refused": bool(probes["overlimit_refused"]),
              "repeated_request_memory_plateau": max(memory) - min(memory) <= 2 * 1024**2}
    flip_ratio = band_flip_ratio(report)
    if scope.endswith("at-risk") and not (scope == "at-risk" and FLIP_RATIO_GUARD_WAIVER):
        checks["at_risk_flip_ratio_below_guard"] = flip_ratio < FLIP_RATIO_GUARD
    quality_path = run_dir / "quality.json"
    if scope == "full":
        quality = read_json(quality_path.read_text()) if quality_path.exists() else quality_reports(cases, original, candidate, run_dir)
        tasks = {suite: {name: values["overall"]["accuracy_or_gold_maximizer_agreement"] for name, values in arms.items()}
                 for suite, arms in quality.items()}
    elif scope.startswith("images-"):   # the text target's scorer has no image suites; per-suite correct counts are in the report
        tasks = "image corpus: accuracy against the expected letters is suite_correct (stock and candidate)"
    else:   # the target's task scorer needs every request of a suite; per-suite correct counts above are exact on the subset
        tasks = "not computed on the at-risk subset (the target scorer requires full suites; run --full)"
    receipt = {"schema": "enginetailor.clef_margin_qualification.v2", "candidate_commit": commit, "run": run_dir.name,
               "scope": scope, "rule": report["rule"], "passed": all(checks.values()), "checks": checks, "requests": report["requests"],
               "accepted_flips": report["accepted_flips"], "band_flip_ratio": flip_ratio,
               "suite_correct": report["suite_correct"],
               "full_542_required": scope == "at-risk" and flip_ratio >= FLIP_RATIO_GUARD,
               "full_corpus_required": scope.endswith("at-risk") and flip_ratio >= FLIP_RATIO_GUARD
                                       and not (scope == "at-risk" and FLIP_RATIO_GUARD_WAIVER),
               **({"flip_ratio_guard_waiver": FLIP_RATIO_GUARD_WAIVER if scope == "at-risk" else None,
                   "suite_correct_loss_limits": dict(SUITE_CORRECT_LOSS_LIMITS, authority=SUITE_CORRECT_LOSS_AUTHORITY)}
                  if CHIP == "m4" else {}),
               "decisions": report["decisions"], "confident_flips": report["confident_flips"],
               "near_tie_flips": report["near_tie_flips"], "suite_correct_loss": report["suite_correct_loss"],
               "probe_confident_flips": probe_confident,
               "max_abs_probability_drift": report["max_abs"], "mean_abs_probability_drift": report["mean_abs"],
               "old_probability_rule_failures": report["probability_rule_failures"], "task_agreement": tasks,
               "peak_memory_bytes": runtime.get("peak_memory_bytes"),
               "files": {name: sha256(run_dir / name) for name in ("outputs.jsonl", "runtime.json", "probes.json",
                                                                   f"comparison{suffix}.json") + (("quality.json",) if scope == "full" else ())}}
    save(run_dir / f"qualification{suffix}.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("passed", "checks", "decisions", "near_tie_flips", "suite_correct_loss",
                                               "max_abs_probability_drift", "mean_abs_probability_drift")}), flush=True)
    print("QUALIFY PASS" if receipt["passed"] else "QUALIFY FAIL", run_dir, flush=True)
    return receipt["passed"]


def qualify(full=False, images=False):
    from .bench import run_child

    validate_environment()
    text = load_experiment()
    if images:
        from .vision_corpus import load_vision_experiment
        corpus = load_vision_experiment()
    else:
        corpus = text
    cases, labels, original = corpus
    scope = ("images-" if images else "") + ("full" if full else "at-risk")
    if not full:
        cases, labels, original = at_risk(*corpus)
    commit = source_commit(ROOT)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8] + ("-images" if images else "")
    run_dir = EVIDENCE / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    inputs = run_dir / "inputs.jsonl"
    inputs.write_text("".join(json.dumps({"id": c["id"], "record": c["record"]}, ensure_ascii=False) + "\n" for c in cases))
    probe_inputs = run_dir / "probe-inputs.jsonl"
    probe_inputs.write_text("".join(json.dumps({"id": c["id"], "record": c["record"]}, ensure_ascii=False) + "\n"
                                    for c in (text[0][0], text[0][8])))
    run_child([sys.executable, "-m", "enginetailor.models.clef_flash.qualify", "--collector", str(inputs), "--output", str(run_dir),
               "--probes", str(probe_inputs)],
              cwd=ROOT, log=run_dir / "collector.log", timeout_seconds=COLLECTION_TIMEOUT_S)
    validate_bindings()
    if source_commit(ROOT) != commit:
        raise ValueError("source changed during collection")
    return judge(run_dir, cases, labels, original, commit, scope=scope, corpus=text)


def rejudge(run_dir):
    """Apply this rule to an earlier run's unchanged outputs (no model run)."""
    text = load_experiment()
    previous = read_json((run_dir / "qualification.json").read_text())
    scope = previous.get("scope", "full")
    if scope.startswith("images-"):
        from .vision_corpus import load_vision_experiment
        corpus = load_vision_experiment()
    else:
        corpus = text
    cases, labels, original = corpus
    if scope.endswith("at-risk"):
        cases, labels, original = at_risk(*corpus)
    for name in [n for n in ("outputs.jsonl", "runtime.json", "probes.json", "quality.json") if n in previous["files"]]:
        if sha256(run_dir / name) != previous["files"][name]:
            raise ValueError("earlier qualification evidence changed: " + name)
    return judge(run_dir, cases, labels, original, previous["candidate_commit"], suffix="-margin", scope=scope, corpus=text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rejudge", type=Path)
    parser.add_argument("--full", action="store_true", help="all 542 requests instead of the at-risk subset")
    parser.add_argument("--probes", type=Path, help="collector: the probe requests (the full corpus's cases 0 and 8)")
    parser.add_argument("--images", action="store_true", help="judge the image corpus (vision_corpus.py)")
    args = parser.parse_args()
    if args.collector:
        from .gate import collect
        collect(args.collector, args.output, args.probes)
        return
    if args.rejudge:
        raise SystemExit(0 if rejudge(args.rejudge.resolve()) else 1)
    raise SystemExit(0 if qualify(full=args.full, images=args.images) else 1)


if __name__ == "__main__":
    main()
