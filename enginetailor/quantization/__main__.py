"""Command-line entry point for quantization contract validation and fetching."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from enginetailor.quantization import (
    ensure_artifact_snapshot,
    evaluate_quality,
    load_quality_contract,
    load_quant_artifact,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="validate training-free quantization deployment inputs"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--artifact", type=Path, required=True)
    validate.add_argument("--quality", type=Path, required=True)

    fetch = subparsers.add_parser("fetch")
    fetch.add_argument("--artifact", type=Path, required=True)
    fetch.add_argument("--cache-dir", type=Path)

    quality = subparsers.add_parser("quality")
    quality.add_argument("--contract", type=Path, required=True)
    quality.add_argument("--observations", type=Path, required=True)
    return parser


def _render(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            artifact = load_quant_artifact(args.artifact)
            quality = load_quality_contract(args.quality)
            _render(
                {
                    "artifact_id": artifact.artifact_id,
                    "artifact_format": artifact.format,
                    "quality_profile": quality.profile,
                    "training_free": artifact.method.training_free,
                }
            )
        elif args.command == "fetch":
            artifact = load_quant_artifact(args.artifact)
            receipt = ensure_artifact_snapshot(
                artifact,
                cache_dir=args.cache_dir,
            )
            _render(
                {
                    "repo_id": receipt.repo_id,
                    "requested_revision": receipt.requested_revision,
                    "path": str(receipt.path),
                    "manifest_sha256": receipt.manifest_sha256,
                    "downloaded": receipt.downloaded,
                    "files": [asdict(item) for item in receipt.files],
                }
            )
        else:
            contract = load_quality_contract(args.contract)
            observations = json.loads(args.observations.read_text())
            verdict = evaluate_quality(contract, observations)
            _render(
                {
                    "accepted": verdict.accepted,
                    "failures": [asdict(item) for item in verdict.failures],
                }
            )
            if not verdict.accepted:
                return 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"quantization contract: FAIL — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
