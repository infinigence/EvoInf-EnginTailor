"""Registered gate of the Qwen3.5-4B + DLite M4 target. Protected.

    python -m enginetailor.models.qwen35_dlite.gate_final [--model DIR] [--draft DIR] [--negative-control]

Run from the candidate tree with both Metal locks held. Two checks over all 26 frozen cases:

1. Numerical (owner rule 2026-10-29): teacher-forced along every frozen original answer
   through the candidate's prefill and 8-row verification, the candidate argmax agrees with
   the FP32 oracle at >= 98 % of positions overall and in each language.
2. Speculative consistency: every token the candidate's speculative `generate` emits is
   checked against the candidate's own verification argmax along that output; agreement
   must be >= 98 %, EOS must end the answer and the 256-token budget must hold. A path
   that accepts draft tokens without verifying them fails here.

`--negative-control` shifts every teacher-forced argmax by one token id; the rule must
reject it (CONTROL PASS). Semantic equivalence of complete answers is reviewed separately
(gate_semantic); timing admission is bench.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from . import contract, gate

ORACLE = contract.TARGET_DIR / "reference/oracle.json"
ORACLE_SHA256 = "0322d573b5adf2c57b40e19dfe6d3ffb0b72cd4721d57fb7d8282e80ff56ff8a"
SELF_THRESHOLD = 0.98


def source_commit():
    root = Path.cwd()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "enginetailor"], cwd=root,
                           capture_output=True, text=True).stdout
    if any(line[3:].endswith(".py") for line in dirty.splitlines()):
        raise ValueError("commit candidate source before running the registered gate")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()


def default_dirs(args):
    model = Path(args.model or os.environ.get("ENGINETAILOR_MODEL_DIR", ""))
    draft = Path(args.draft or os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR")
                 or model.parent / "Qwen3.5-4B-DLite-bf98d74")
    if not model.is_dir() or not draft.is_dir():
        raise ValueError("pinned model and draft snapshots are required")
    return model, draft


def speculative_consistency(engine, cases):
    rows, matched, total = [], 0, 0
    for c in cases:
        t0 = time.perf_counter()
        gen = engine.generate(c["prompt_token_ids"], contract.MAX_NEW_TOKENS, contract.EOS)
        ids = gen["token_ids"]
        if not 1 <= len(ids) <= contract.MAX_NEW_TOKENS or any(t in contract.EOS for t in ids[:-1]):
            raise ValueError(f"{c['id']}: speculative output breaks the EOS/budget contract")
        session = engine.new_session()
        own = [session.prefill_top1(c["prompt_token_ids"])]
        for s in range(0, len(ids) - 1, contract.BLOCK):
            own.extend(session.verify_top1(ids[s:min(s + contract.BLOCK, len(ids) - 1)]))
        hits = sum(a == b for a, b in zip(own, ids))
        matched, total = matched + hits, total + len(ids)
        st = gen["stats"]
        rows.append({"id": c["id"], "tokens": len(ids), "self_matched": hits,
                     "mean_accept": round((st["accepted"] + st["rounds"]) / max(1, st["rounds"]), 3),
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    return {"matched": matched, "total": total, "agreement": matched / max(1, total),
            "passed": matched >= SELF_THRESHOLD * total, "cases": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model")
    ap.add_argument("--draft")
    ap.add_argument("--negative-control", action="store_true")
    args = ap.parse_args()
    from .engine import Engine
    model_dir, draft_dir = default_dirs(args)
    identity = contract.model_identity(model_dir, draft_dir)
    data, wl_sha = contract.workload()
    if contract.sha256(ORACLE) != ORACLE_SHA256:
        raise ValueError("FP32 oracle differs from the frozen receipt")
    oracle = json.loads(ORACLE.read_text())
    if oracle["workload_sha256"] != wl_sha:
        raise ValueError("oracle was frozen on another workload")
    commit = source_commit()
    engine = Engine(model_dir, draft_dir)
    if engine.weight_dtypes != {"bfloat16"} and not args.negative_control:
        print(f"declared weight dtypes {sorted(engine.weight_dtypes)}", flush=True)
    t0 = time.perf_counter()
    preds = gate.teacher_forced(engine, data["cases"], oracle["cases"])
    if args.negative_control:
        preds = {k: [(t + 1) % contract.VOCAB for t in v] for k, v in preds.items()}
    numeric = gate.score(oracle["cases"], preds)
    consistency = None if args.negative_control else speculative_consistency(engine, data["cases"])
    peak = engine.mx.get_peak_memory()
    if source_commit() != commit:
        raise ValueError("candidate source changed during the gate")
    ok = (not numeric["passed"]) if args.negative_control else (numeric["passed"] and consistency["passed"])
    result = {"schema": "enginetailor.qwen35_dlite.gate.v1", "source_commit": commit, "identity": identity,
              "workload_sha256": wl_sha, "oracle_sha256": ORACLE_SHA256, "negative_control": args.negative_control,
              "numeric": {k: v for k, v in numeric.items() if k != "cases"},
              "numeric_cases": [{k: r[k] for k in ("id", "matched", "total")} for r in numeric["cases"]],
              "speculative_consistency": consistency, "peak_memory_bytes": peak,
              "weight_dtypes": sorted(engine.weight_dtypes), "seconds": round(time.perf_counter() - t0, 1)}
    print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
    print(("CONTROL" if args.negative_control else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
