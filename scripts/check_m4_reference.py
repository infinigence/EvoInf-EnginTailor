"""Independently compare all real-question trajectories of old and extracted oracle."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path


def main():
    from enginetailor.models.mlx import gate_questions as original, gate_m4 as extracted
    from enginetailor.models.mlx import snapshot
    from enginetailor.models.qwen3.model import Qwen3 as Old
    from enginetailor.models.mlx.m4.reference import Qwen3 as New

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snap = snapshot.resolve_snapshot(extracted.MlxWorkload().model, extracted.MlxWorkload().revision)
    tokenizer = snapshot.load_tokenizer(snap)
    before = original._reference_questions(snap, tokenizer, original.load_suite())
    after = extracted._reference_questions(snap, tokenizer, extracted.load_suite())
    def rows(references):
        return [{"id": row.case.id, "prompt_ids": row.prompt_ids, "tokens": row.tokens}
                for row in references]
    passed = rows(before) == rows(after)
    result = {"status": "PASS" if passed else "FAIL", "snapshot_sha256": snap.manifest_sha256,
              "suite_sha256": original.SUITE_SHA256,
              "original_source_sha256": hashlib.sha256(Path(inspect.getfile(Old)).read_bytes()).hexdigest(),
              "extracted_source_sha256": hashlib.sha256(Path(inspect.getfile(New)).read_bytes()).hexdigest(),
              "original": rows(before), "extracted": rows(after)}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("REFERENCE PARITY " + result["status"], flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
