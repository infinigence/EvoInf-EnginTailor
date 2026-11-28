"""Complete round32 answer review against the experiment's public212 originals.

The original corpus is the unoptimized MLX public selection. The independent
MPS trajectory corpus serves numerical checks only and cannot replace it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.mlx.agent_text_protocol import GATE_MODULE, PROTOCOL, canonical_hash, round_case_ids
from orchestrate.semantic_compare import clean_commit, sha256

SCHEMA = "enginetailor.text_agent_semantic.v2"
POLICY = "Read every full original/candidate answer in the fixed round32 cohort selected from public212 originals; compare claims, omissions, contradictions, refusals, readability and damaging truncation. Preserve baseline mistakes in absolute scoring; no candidate regression or uncertainty is acceptable. Phasefull212 review is separate and is not implied by this round review."


def load_pins(root):
    contract = json.loads((Path(root) / ".task-contract.json").read_text())
    if contract["acceptance"]["gate_module"] != GATE_MODULE:
        raise ValueError("wrong text-agent acceptance authority")
    pins = contract["acceptance"]["text_agent"]
    if pins["protocol_sha256"] != canonical_hash(PROTOCOL):
        raise ValueError("text-agent protocol changed after dispatch")
    resolved = {}
    for name in ("manifest", "reference", "numerical", *(["oracle_review"] if "oracle_review" in pins else [])):
        path = CONTROL_ROOT / pins[name]["path"]
        bound = path if name in {"manifest", "oracle_review"} else path / "receipt.json"
        if not bound.resolve(strict=True).is_relative_to(CONTROL_ROOT) or bound.is_symlink():
            raise ValueError("experiment evidence escaped the trusted control checkout")
        if sha256(bound) != pins[name]["sha256"]:
            raise ValueError(f"frozen text-agent {name} evidence changed")
        resolved[name] = path
    return contract, pins, resolved


def answer_payload(row):
    return {key: row[key] for key in ("token_ids", "text", "raw_text", "finish_reason")}


def make_pairs(original_rows, candidate_rows):
    selected = round_case_ids([row["id"] for row in original_rows])
    if [row["id"] for row in candidate_rows] != selected or any(row.get("error") for row in original_rows):
        raise ValueError("semantic review requires full public212 originals and the exact ordered candidate32 cohort")
    originals = {row["id"]: row for row in original_rows}
    result = []
    for candidate in candidate_rows:
        original = originals[candidate["id"]]
        if original.get("error") or candidate.get("error"):
            raise ValueError("failed or unsupported requests cannot become semantic passes")
        if original["prompt_ids"] != candidate["prompt_ids"]:
            raise ValueError("original and candidate prompt token IDs differ")
        result.append({"id": original["id"], "original": original, "candidate": candidate,
            "identical": answer_payload(original) == answer_payload(candidate)})
    return result


def validate_review(review, pairs, pairs_sha256):
    if (review.get("schema") != SCHEMA or review.get("policy") != POLICY
            or review.get("pairs_sha256") != pairs_sha256):
        raise ValueError("review is not bound to the exact full answer pairs and policy")
    reviewer = review.get("reviewer", {})
    if (reviewer.get("kind") not in {"agent", "human"} or not reviewer.get("name", "").strip()
            or len(reviewer.get("method", "").strip()) < 16):
        raise ValueError("all answers require an identified reviewer and method")
    rows = review.get("cases", [])
    if [r.get("id") for r in rows] != [p["id"] for p in pairs]:
        raise ValueError("review must cover every answer exactly once in order")
    for row, pair in zip(rows, pairs):
        expected = "identical" if pair["identical"] else "equivalent"
        if row.get("status") != expected or row.get("complete_answers_read") is not True:
            raise ValueError(f"{pair['id']}: incomplete, uncertain or regressed semantic review")
        if len(row.get("reason", "").strip()) < 24:
            raise ValueError("semantic review needs substantive case-specific reasoning")
        for role in ("original", "candidate"):
            scoring = pair[role]["scoring"]
            automatic = scoring.get("status")
            assessment = row.get(role + "_task_status")
            if assessment not in {"passed", "failed"}:
                raise ValueError("absolute task quality must be scored separately, including baseline errors")
            if automatic in {"pass", "passed", "fail", "failed"}:
                correct = "passed" if automatic in {"pass", "passed"} else "failed"
                if assessment != correct:
                    raise ValueError("review cannot override an exact task score")
            if automatic == "needs_review":
                rubric = row.get(role + "_rubric", [])
                if ([r.get("criterion") for r in rubric] != scoring["criteria"]
                        or any(r.get("status") not in {"passed", "failed"}
                        or len(r.get("reason", "").strip()) < 16 for r in rubric)):
                    raise ValueError("absolute rubric task quality requires itemized review")
                critical = row.get(role + "_critical_failures", [])
                if ([r.get("criterion") for r in critical] != scoring["critical_failures"]
                        or any(type(r.get("present")) is not bool or len(r.get("reason", "").strip()) < 16
                               for r in critical)):
                    raise ValueError("rubric review must assess every critical failure")
                rubric_passed = all(r["status"] == "passed" for r in rubric) and not any(r["present"] for r in critical)
                if (assessment == "passed") != rubric_passed:
                    raise ValueError("absolute task result differs from its rubric judgments")
            if not pair["identical"]:
                text, excerpt = pair[role]["text"], row.get(role + "_excerpt", "")
                if not excerpt.strip() or excerpt not in text or len(excerpt.strip()) < min(16, len(text.strip())):
                    raise ValueError("changed answers need excerpts from both complete outputs")
        if not pair["identical"] and len(row.get("introduced_change", "").strip()) < 16:
            raise ValueError("changed-answer review needs a change explanation")


def checked_collections(root, candidate_path, reference_path=None, *, expected_commit=None):
    from enginetailor.models.mlx import agent_text_eval as runner
    contract, pins, paths = load_pins(root)
    if reference_path is not None and Path(reference_path).resolve() != paths["reference"].resolve():
        raise ValueError("semantic reference differs from the dispatch pin")
    original = runner.load_collection(paths["reference"])
    candidate = runner.load_collection(candidate_path)
    # The collector's complete receipt validator supplies artifact hashes. The
    # authority additionally checks its role, exact source and experiment pins.
    original_binding = original["manifest"]["binding"]
    candidate_binding = candidate["manifest"]["binding"]
    if (original_binding["role"] != "behavioral_reference"
            or original_binding["selection"] != "public"
            or candidate_binding["role"] != "candidate"
            or candidate_binding["selection"] != "fusion"
            or candidate_binding["source"]["commit"] != (expected_commit or clean_commit(Path(root)))):
        raise ValueError("semantic collection source or explicit reference/candidate selection differs")
    materialized = runner.load_materialized(paths["manifest"].parent)
    full_ids = [row["id"] for row in materialized["requests"]]
    selected = round_case_ids(full_ids)
    if (pins.get("round_case_ids") != selected
            or original_binding["case_ids"] != full_ids or [row["id"] for row in original["rows"]] != full_ids
            or candidate_binding["case_ids"] != selected or [row["id"] for row in candidate["rows"]] != selected):
        raise ValueError("semantic evidence must bind full public212 originals and fixed round32 candidates")
    for binding in (original_binding, candidate_binding):
        if (binding["materialized"] != materialized["binding"]
                or binding["collector_sha256"] != sha256(Path(runner.__file__))):
            raise ValueError("semantic collector or materialized input binding differs")
    if original_binding["snapshot"] != candidate_binding["snapshot"]:
        raise ValueError("semantic original/candidate checkpoint differs")
    return pins, original, candidate


def check_review(root, output, *, reference=None, expected_commit=None):
    output = Path(output)
    pins, original, candidate = checked_collections(root, output / "candidate", reference, expected_commit=expected_commit)
    pairs = make_pairs(original["rows"], candidate["rows"])
    expected = {"schema": SCHEMA, "policy": POLICY, "pins": pins, "cases": pairs}
    if json.loads((output / "pairs.json").read_text()) != expected:
        raise ValueError("full answer pairs changed or do not match the collected outputs")
    validate_review(json.loads((output / "review.json").read_text()), pairs, sha256(output / "pairs.json"))
    return {"candidate_receipt_sha256": sha256(output / "candidate" / "receipt.json"),
            "pairs_sha256": sha256(output / "pairs.json"), "review_sha256": sha256(output / "review.json")}


def prepare_pairs(root, output, *, expected_commit=None):
    output = Path(output)
    pins, original, candidate = checked_collections(root, output / "candidate", expected_commit=expected_commit)
    pairs = make_pairs(original["rows"], candidate["rows"])
    value = {"schema": SCHEMA, "policy": POLICY, "pins": pins, "cases": pairs}
    with (output / "pairs.json").open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    review = {"schema": SCHEMA, "policy": POLICY, "pairs_sha256": sha256(output / "pairs.json"),
              "reviewer": {"name": "", "kind": "agent", "method": ""},
              "cases": [{"id": pair["id"], "status": "pending", "complete_answers_read": False,
                         "reason": "", "original_task_status": "pending", "candidate_task_status": "pending"}
                        for pair in pairs]}
    with (output / "review.json").open("x") as stream:
        json.dump(review, stream, ensure_ascii=False, indent=2)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--check-review", action="store_true")
    # verify.sh supplies these shared arguments; their values remain checked.
    parser.add_argument("--baseline")
    parser.add_argument("--expected-commit", help="explicit dispatch-base source when preparing base-semantic")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--baseline-variant", default="public")
    parser.add_argument("--candidate-variant", default="fusion")
    args = parser.parse_args(argv)
    try:
        if args.baseline_variant != "public" or args.candidate_variant != "fusion":
            raise ValueError("text-agent review requires public originals and fusion candidates")
        pins, original, candidate = checked_collections(args.candidate_worktree, args.output / "candidate", args.reference,
            expected_commit=args.expected_commit)
        binding = original["manifest"]["binding"]
        if args.baseline and args.baseline != binding["source"]["commit"]:
            raise ValueError("original source differs from the semantic baseline pin")
        if args.snapshot:
            from enginetailor.models.mlx.snapshot import snapshot_manifest
            if snapshot_manifest(args.snapshot)[0] != binding["snapshot"]["manifest_sha256"]:
                raise ValueError("checkpoint differs from the semantic snapshot pin")
        if args.check_review:
            check_review(args.candidate_worktree, args.output, reference=args.reference, expected_commit=args.expected_commit)
            print("SEMANTIC REVIEW ACCEPTED: full output provenance and recorded review validated")
        else:
            prepare_pairs(args.candidate_worktree, args.output, expected_commit=args.expected_commit)
            print("SEMANTIC REVIEW PENDING: review every complete pair before gate admission")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"SEMANTIC EVIDENCE REJECTED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
