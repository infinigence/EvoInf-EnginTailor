"""Trusted DSpark collection adapter over the shared semantic collector.

Reuse the existing receipt/pair/review protocol. The frozen originals' request
records their producing collector hash; the new request binds this adapter hash.
This adapter cannot create or progressively replace the frozen originals.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import semantic_compare as semantic
from enginetailor.models.minicpm.dspark_contract import (
    ORIGINAL_SHA256, ORIGINAL_WORKER_SHA256, draft_identity)

HISTORICAL_FROZEN_REFERENCE = semantic.frozen_reference
DRAFT_PATH = None


def frozen_reference(path, expected):
    recorded = json.loads((path / "request.json").read_text())
    if (recorded.get("worker_sha256") != ORIGINAL_WORKER_SHA256
            or semantic.sha256(path / "original.json") != ORIGINAL_SHA256):
        raise ValueError("DSpark experiment's immutable original collector/output mismatch")
    return HISTORICAL_FROZEN_REFERENCE(path, {**expected, "worker_sha256": ORIGINAL_WORKER_SHA256})


def run_worker(source, role, variant, output, snapshot, timeout):
    if role != "candidate":
        raise ValueError("DSpark adapter may only reuse, never regenerate, frozen originals")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ENGINETAILOR_", "PYTHONPATH", "PYTORCH_", "MLX_"))}
    env.update(ENGINETAILOR_MODEL_DIR=str(snapshot), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1")
    argv = [sys.executable, str(Path(__file__).resolve()), "--worker", role, "--variant", variant,
            "--output", str(output), "--runtime", "minicpm-mlx", "--suite", str(semantic.SUITE),
            "--draft-snapshot", str(DRAFT_PATH)]
    with (output / f"{role}.log").open("x") as stream:
        subprocess.run(argv, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)


def minicpm_worker(args, source):
    # semantic.worker installs the candidate cwd before this import. Remove
    # the trusted package namespace imported only for immutable constants.
    for name in list(sys.modules):
        if name == "enginetailor" or name.startswith("enginetailor."):
            del sys.modules[name]
    from enginetailor.models.minicpm import engine as runtime
    if not Path(runtime.__file__).resolve().is_relative_to(source):
        raise ValueError("DSpark runtime import escaped candidate source")
    if args.variant not in {"dspark-on", "dspark-off"}:
        raise ValueError("DSpark semantic selection must be explicit ON or OFF")
    request = json.loads((args.output / "request.json").read_text())
    inputs = json.loads((args.output / "inputs.json").read_text())
    commit = semantic.clean_commit(source)
    if commit != request["candidate_commit"]:
        raise ValueError("candidate commit moved")
    snapshot = Path(request["snapshot"]["path"])
    if semantic.snapshot_identity(snapshot) != request["snapshot"]:
        raise ValueError("target checkpoint differs from request")
    identity = draft_identity(DRAFT_PATH)
    tokenizer = semantic.evidence_tokenizer(snapshot)
    if args.variant == "dspark-on":
        from enginetailor.models.minicpm import dspark
        if not Path(dspark.__file__).resolve().is_relative_to(source):
            raise ValueError("drafter runtime escaped candidate source")
        runner = dspark.DSparkEngine(snapshot, DRAFT_PATH, variant="candidate", block_size=7, lookup=False)
        if runner.target_engine.weight_dtypes != {"bfloat16"} or runner.draft.weight_dtypes != {"bfloat16"}:
            raise ValueError("actual target/drafter precision mismatch")
    else:
        runner = runtime.Engine(snapshot, variant="candidate")
    result = {"schema": semantic.SCHEMA, "role": "candidate", "source_commit": commit,
              "variant": args.variant, "draft": identity,
              "snapshot_sha256": request["snapshot"]["manifest_sha256"],
              "inputs_sha256": semantic.sha256(args.output / "inputs.json"), "answers": []}
    try:
        for case in inputs["cases"]:
            if args.variant == "dspark-on":
                generated = runner.generate(case["prompt_token_ids"], max_new_tokens=256,
                                            eos_token_ids=inputs["eos_token_ids"])
                tokens, stats = generated["token_ids"], generated["stats"]
            else:
                tokens = semantic.greedy_answer(runner.new_session(), case["prompt_token_ids"], inputs["eos_token_ids"])
                stats = {"proposal_calls": 0, "proposed_tokens": 0, "accepted_proposals": 0,
                         "verify_calls": 0}
            text = tokenizer.decode(tokens, skip_special_tokens=False)
            row = {**case, "text": text, "raw_text": text, "token_ids": tokens,
                   "generated_tokens": len(tokens),
                   "finish_reason": "eos" if tokens[-1] in inputs["eos_token_ids"] else "length",
                   "replacement_characters": text.count("\ufffd"), "dspark_stats": stats,
                   "unexpected_controls": sum(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)}
            semantic.validate_answer(row, case, set(inputs["eos_token_ids"]))
            result["answers"].append(row)
            semantic.save_json(args.output / "candidate.json", result)
            print(f"candidate/{case['id']}: {row['finish_reason']} {text}", flush=True)
    finally:
        runner.close()
    if semantic.clean_commit(source) != commit:
        raise ValueError("candidate source changed during collection")


def main(argv=None):
    global DRAFT_PATH
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--draft-snapshot", type=Path, default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--prepare-reference", action="store_true")
    args, rest = parser.parse_known_args(argv)
    if args.prepare_reference:
        raise ValueError("the DSpark adapter cannot create or replace frozen originals")
    if not args.draft_snapshot:
        raise ValueError("explicit official BF16 draft snapshot is required")
    DRAFT_PATH = Path(args.draft_snapshot).resolve(strict=True)
    identity = draft_identity(DRAFT_PATH)
    # Parser/runtime labels and raw native special-token handling are unchanged.
    if not ("--worker" in rest or "--check-review" in rest) and not semantic.reference_directory(None):
        if "--reference" not in rest:
            raise ValueError("this experiment requires its frozen original reference")
    semantic.SCRIPT = Path(__file__).resolve()
    semantic.frozen_reference = frozen_reference
    semantic.run_worker = run_worker
    semantic.minicpm_worker = minicpm_worker
    code = semantic.main(rest)
    if "--check-review" in rest and code == 0:
        output_parser = argparse.ArgumentParser(add_help=False)
        output_parser.add_argument("--output", type=Path, required=True)
        output, _ = output_parser.parse_known_args(rest)
        result = json.loads((output.output / "candidate.json").read_text())
        if result.get("draft") != identity:
            raise ValueError("recorded official drafter identity differs from qualification request")
        if result.get("variant") == "dspark-on" and not sum(
                row.get("dspark_stats", {}).get("proposal_calls", 0) for row in result["answers"]):
            raise ValueError("semantic ON collection has no actual drafting counters")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
