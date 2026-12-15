"""Numerical rule of the Qwen3.5-4B + DLite target. Protected.

The candidate is teacher-forced along every frozen original answer through its own
production paths (prefill, then 8-row verification blocks) and its argmax is compared
with the FP32 oracle's argmax at each answer position. Owner rule 2026-10-29 (DSpark
style): top-1 agreement >= 98 % overall and in each language (zh, en). Reported, not
required: agreement at confident positions (FP32 top-1/top-2 margin >= 1.0).
"""
from __future__ import annotations

from . import contract

THRESHOLD = 0.98
CONFIDENT_MARGIN = 1.0


def score(oracle_cases, predictions):
    if set(predictions) != {c["id"] for c in oracle_cases}:
        raise ValueError("predictions must cover every oracle case exactly once")
    langs = {lang: {"matched": 0, "total": 0} for lang in contract.LANGUAGES}
    confident = {"matched": 0, "total": 0}
    rows = []
    for c in oracle_cases:
        want, got = c["fp32_argmax"], predictions[c["id"]]
        if len(got) != len(want):
            raise ValueError(f"{c['id']}: teacher-forced length {len(got)} != oracle {len(want)}")
        hits = [a == b for a, b in zip(got, want)]
        langs[c["language"]]["matched"] += sum(hits)
        langs[c["language"]]["total"] += len(hits)
        for hit, margin in zip(hits, c["fp32_margin"]):
            if margin >= CONFIDENT_MARGIN:
                confident["matched"] += hit
                confident["total"] += 1
        rows.append({"id": c["id"], "matched": sum(hits), "total": len(hits),
                     "mismatch_positions": [i for i, h in enumerate(hits) if not h]})
    if any(not v["total"] for v in langs.values()):
        raise ValueError("both language populations must be nonempty")
    for v in langs.values():
        v["agreement"] = v["matched"] / v["total"]
    matched, total = sum(r["matched"] for r in rows), sum(r["total"] for r in rows)
    passed = matched >= THRESHOLD * total and all(v["matched"] >= THRESHOLD * v["total"] for v in langs.values())
    return {"passed": passed, "threshold": THRESHOLD, "matched": matched, "total": total,
            "agreement": matched / total, "languages": langs,
            "confident_margin": CONFIDENT_MARGIN, "confident_matched": confident["matched"],
            "confident_total": confident["total"],
            "confident_agreement": confident["matched"] / max(1, confident["total"]), "cases": rows}


def teacher_forced(engine, workload_cases, oracle_cases):
    """Candidate argmax at each answer position via prefill + 8-row verify blocks."""
    prompts = {c["id"]: c["prompt_token_ids"] for c in workload_cases}
    out = {}
    for c in oracle_cases:
        session = engine.new_session()
        preds = [session.prefill_top1(prompts[c["id"]])]
        tokens = c["trajectory"][:-1]
        for s in range(0, len(tokens), contract.BLOCK):
            rows = session.verify_top1(tokens[s:s + contract.BLOCK])
            if len(rows) != len(tokens[s:s + contract.BLOCK]):
                raise ValueError("verification must return one argmax per input row")
            preds.extend(rows)
        out[c["id"]] = preds
        del session
    engine.synchronize()
    return out
