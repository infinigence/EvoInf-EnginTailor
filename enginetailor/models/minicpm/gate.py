"""Trusted real-trajectory MiniCPM5 stability layer; semantic correctness is a
separate registered layer and both hold a veto.

Owner amendment, 2026-11-03, recorded with its evidence
(`runs/minicpm5-wf-probe-4/INT8-DECISION.md`, `runs/minicpm5-wf-probe-7/`).

What this layer measures, stated so it is not read as more than it is: top-1
token agreement under teacher forcing, where every step is fed the frozen
reference token. That is **trajectory stability** against a frozen reference.
It is not semantic correctness, and on this corpus the two came out inverted —
`int8_down` passed at 431/433 while losing a rubric-required follow-up, and
`int8_all` failed at 427/433 with zero factual errors and two answers more
correct than the frozen oracle. Teacher forcing is why: a drift has no
trajectory to grow along when each step is handed the right token back.

So correctness moved to its own layer (`gate_semantic_agent`, registered as
this gate's `semantic_module`), and this layer keeps the job it can actually
do, with one change:

**The floor is anchored on the measured baseline, not on an absolute 98%.**
Baseline's own Chinese agreement is 168/171, and `ceil(0.98 x 171) = 168`, so
the absolute floor left a margin of exactly zero: any candidate that moved one
Chinese token the wrong way failed, whatever it did to meaning. A gate tighter
than the baseline's own distance from its reference admits only candidates
that are trajectory-identical, which is bit-exactness wearing a percentage.
The floor is now `BASELINE_AGREEMENT` minus `STABILITY_SLACK`, which gives the
same 98% overall, a real margin in Chinese, and a *stricter* English floor
(259 of 262 against the old 257), since English baseline is perfect. The
amendment is not a blanket relaxation, and the constants are declared so a
re-freeze of the reference has to restate them.

**A per-case floor was considered and left out.** The worry is a candidate that
destroys one case while the aggregate absorbs it, which is the shape probe-7
measured from the other side: the ANE int8 wavefront is length-gated at 1024
tokens, so 14 of 16 cases are bit-identical by construction and all the risk
sits in two cases carrying 75 of 433 tokens. Computed over the real per-case
token counts, destroying any one of the 16 fails the anchored floors, so a
per-case rule on this corpus is a check that can never fire. The *overall*
floor alone would not do it -- the two 5-token cases leave 425 of 433, above
the 424 overall floor -- and what catches them is the per-language floor, which
is the specific reason both populations are scored separately rather than only
in aggregate. One of those two is also where this amendment is strictly
stronger than what it replaces: destroying `history-en-correction` leaves
257/262 English, exactly the old absolute floor's `ceil(0.98 x 262) = 257`, so
the round number admitted a destroyed case and the baseline-anchored 259 does
not. If the corpus ever grows a case short enough to hide from the language
floors, this is the place to add a per-case rule, and `cases` already carries
the per-case agreement a reviewer needs. The property is pinned as a test.

Neither change can admit something the old rule rejected on semantics, because
the old rule never looked at semantics. What it can do is stop rejecting
candidates for moving one token.

**What this layer does not catch, stated plainly.** probe-4's `int8_all` fails
the old absolute floor at 427/433 and clears the anchored one at 166 of 171
Chinese -- exactly on the floor. probe-7 then measured that arm's real ANE
output as non-language on both long cells. So this amendment makes the
correctness layer the only thing standing between that candidate and
admission, which is the intended division of labour and also the reason the
correctness layer is registered rather than advisory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

from .contract import REFERENCE_PATH, ROOT, SUITE_PATH, sha256_file, validate_corpus

# Measured on this frozen corpus with the qualified engine, per language:
# zh 168/171 = 0.9825, en 262/262 = 1.0000, overall 430/433 = 0.9931.
# The reference is independently captured, so baseline's own gap to it is the
# apparatus' noise floor, not a candidate defect.
BASELINE_AGREEMENT = {"overall": 430 / 433, "zh": 168 / 171, "en": 262 / 262}
# How far below the measured baseline a candidate may sit and still be called
# stable. 1.5 points keeps the overall floor at 98%, the historical value, and
# gives Chinese the margin the absolute floor denied it.
STABILITY_SLACK = 0.015


def _floor(population, total):
    """Smallest matched count that clears the floor for `population`."""
    return math.ceil((BASELINE_AGREEMENT[population] - STABILITY_SLACK) * total)


def score(cases, predictions):
    expected_ids = {case["id"] for case in cases}
    if len(expected_ids) != len(cases) or set(predictions) != expected_ids:
        raise ValueError("prediction must cover every reference case exactly once")
    rows = []
    languages = {lang: {"matched": 0, "total": 0} for lang in ("zh", "en")}
    for case in cases:
        expected = case["token_ids"]
        actual = predictions[case["id"]]
        if len(actual) != len(expected):
            raise ValueError("teacher-forced trajectory length mismatch")
        matched = sum(a == b for a, b in zip(actual, expected, strict=True))
        lang = languages[case["language"]]
        lang["matched"] += matched
        lang["total"] += len(expected)
        rows.append({"id": case["id"], "matched": matched, "total": len(expected),
                     "agreement": matched / len(expected),
                     "mismatch_steps": [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]})
    matched = sum(row["matched"] for row in rows)
    total = sum(row["total"] for row in rows)
    if not total or any(not row["total"] for row in languages.values()):
        raise ValueError("both language populations must be nonempty")
    for row in languages.values():
        row["agreement"] = row["matched"] / row["total"]
    passed = (matched >= _floor("overall", total)
              and all(row["matched"] >= _floor(lang, row["total"])
                      for lang, row in languages.items()))
    return {"passed": passed, "matched": matched, "total": total,
            "agreement": matched / total, "languages": languages, "cases": rows,
            "layer": "stability", "baseline_agreement": BASELINE_AGREEMENT,
            "stability_slack": STABILITY_SLACK}


def collect_teacher_forced(engine, cases, *, corrupt=False):
    predictions = {}
    timings = []
    for case in cases:
        started = time.perf_counter()
        session = engine.new_session()
        actual = [session.prefill_top1(case["prompt_token_ids"])]
        # Always consume original reference tokens, never candidate predictions.
        for original_token in case["token_ids"][:-1]:
            actual.append(session.decode_top1(original_token))
        engine.synchronize()
        if corrupt:
            actual = [(token + 1) % 130560 for token in actual]
        predictions[case["id"]] = actual
        elapsed = (time.perf_counter() - started) * 1000
        timings.append({"id": case["id"], "latency_ms": elapsed,
                        "tokens": len(actual), "ms_per_token": elapsed / len(actual)})
        del session
        print(json.dumps({"case": case["id"], "tokens": len(actual),
                          "latency_ms": elapsed}), flush=True)
    return predictions, timings


def run(snapshot, *, variant="candidate", corrupt=False):
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snapshot)
    from .engine import Engine
    engine = Engine(snapshot, variant=variant)
    try:
        predictions, timings = collect_teacher_forced(engine, corpus["cases"], corrupt=corrupt)
    finally:
        engine.close()
    result = score(corpus["cases"], predictions)
    # Exercise the same scorer on deliberately damaged outputs on every faithful run.
    negative = score(corpus["cases"], {c["id"]: [(t + 1) % 130560 for t in c["token_ids"]]
                                               for c in corpus["cases"]})
    result.update({"schema_version": 2, "variant": variant, "corrupt": corrupt,
                   "reference_sha256": sha256_file(REFERENCE_PATH),
                   "suite_sha256": corpus["suite_sha256"],
                   "snapshot_manifest_sha256": corpus["snapshot"]["manifest_sha256"],
                   "negative_control_rejected": not negative["passed"],
                   # Admission needs this layer AND the registered semantic
                   # layer. A stability PASS alone is not a qualification.
                   "semantic_layer_required": "enginetailor.models.minicpm.gate_semantic_agent",
                   "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "timings": timings,
                   "timing_samples_ms_per_token": [t["ms_per_token"] for t in timings]})
    print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
    passed = not result["passed"] if corrupt else result["passed"] and not negative["passed"]
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if passed else " FAIL"), flush=True)
    return result, 0 if passed else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--candidate-variant", choices=("public", "candidate"), default="candidate")
    parser.add_argument("--negative-control", "--corrupt", dest="corrupt", action="store_true")
    args = parser.parse_args()
    if not args.snapshot:
        parser.error("--snapshot or ENGINETAILOR_MODEL_DIR is required")
    _, code = run(args.snapshot, variant=args.candidate_variant, corrupt=args.corrupt)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
