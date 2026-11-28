"""Review the measured M4 generation Interface against immutable originals.

Reuse semantic_compare's receipt, prompt, decoding and full-pair review checks.
The historical original collector remains byte-pinned and untouched; this
adapter cannot create or progressively replace the campaign's original answers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import semantic_compare as semantic
from enginetailor.models.mlx.bench_realqa import runtime_module, selected_api, selected_stream

ORIGINAL_WORKER_SHA256 = "1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497"
HISTORICAL_FROZEN_REFERENCE = semantic.frozen_reference


def frozen_reference(path, expected):
    recorded = json.loads((path / "request.json").read_text())
    if recorded.get("worker_sha256") != ORIGINAL_WORKER_SHA256:
        raise ValueError("frozen original collector differs from reviewed historical bytes")
    return HISTORICAL_FROZEN_REFERENCE(path, {**expected, "worker_sha256": ORIGINAL_WORKER_SHA256})


def worker(args):
    if args.worker != "candidate" or args.variant != "fusion" or semantic.RUNTIME != "mlx-m4":
        raise ValueError("realqa adapter only collects selected standalone fusion candidates")
    source = Path.cwd().resolve()
    request = json.loads((args.output / "request.json").read_text())
    inputs = json.loads((args.output / "inputs.json").read_text())
    commit = semantic.clean_commit(source)
    if commit != request["candidate_commit"]:
        raise ValueError("semantic source moved")
    snapshot = Path(request["snapshot"]["path"])
    if semantic.snapshot_identity(snapshot) != request["snapshot"]:
        raise ValueError("semantic snapshot moved")
    from enginetailor.models.mlx.snapshot import resolve_snapshot, load_tokenizer
    snap = resolve_snapshot(semantic.MODEL, semantic.REVISION)
    tokenizer = load_tokenizer(snap)
    runtime = runtime_module(source)
    runner = runtime.MlxRunner(snap, variant="fusion")
    result = {"schema": semantic.SCHEMA, "role": "candidate", "source_commit": commit,
        "variant": "fusion", "snapshot_sha256": request["snapshot"]["manifest_sha256"],
        "inputs_sha256": semantic.sha256(args.output / "inputs.json"),
        "selected_api": selected_api(runner), "answers": []}
    try:
        if set(runner.weight_dtypes) != {"bfloat16"}:
            raise ValueError("semantic selected runner requires BF16")
        for case in inputs["cases"]:
            tokens = list(selected_stream(runner, case["prompt_token_ids"], inputs["eos_token_ids"]))
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            row = {**case, "text": text, "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
                "token_ids": tokens, "generated_tokens": len(tokens),
                "finish_reason": "eos" if tokens[-1] in inputs["eos_token_ids"] else "length",
                "replacement_characters": text.count("\ufffd"),
                "unexpected_controls": sum(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)}
            semantic.validate_answer(row, case, set(inputs["eos_token_ids"]))
            result["answers"].append(row)
            semantic.save_json(args.output / "candidate.json", result)
            print(f"candidate/{case['id']}: {row['finish_reason']} {text}", flush=True)
    finally:
        runner.close()
    if semantic.clean_commit(source) != commit:
        raise ValueError("semantic source changed during collection")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--prepare-reference" in argv:
        raise ValueError("realqa adapter cannot replace frozen originals")
    if "--worker" not in argv and "--reference" not in argv and not semantic.reference_directory(None):
        raise ValueError("realqa comparison requires the experiment's frozen originals")
    patched = {"SCRIPT": Path(__file__).resolve(), "frozen_reference": frozen_reference, "worker": worker}
    previous = {name: getattr(semantic, name) for name in patched}
    for name, value in patched.items():
        setattr(semantic, name, value)
    try:
        code = semantic.main(argv)
    finally:
        for name, value in previous.items():
            setattr(semantic, name, value)
    if code == 0 and "--check-review" in argv:
        import argparse
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--output", type=Path, required=True)
        args, _ = parser.parse_known_args(argv)
        reviewer = json.loads((args.output / "review.json").read_text()).get("reviewer", {})
        if (not reviewer.get("name", "").strip() or reviewer.get("kind") not in {"agent", "human"}
                or len(reviewer.get("method", "").strip()) < 16):
            raise ValueError("every realqa round requires an identified full-answer reviewer, including identical outputs")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
