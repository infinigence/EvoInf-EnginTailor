"""Trusted CPU comparison of complete Clef decisions and their agent review."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from .contract import MAX_INPUT, option_ids, read_json, sha256, validate_probabilities

SEMANTIC_FIELDS = ("id", "status", "encoded", "logits", "probabilities", "systemone")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def semantic(row):
    return {key: row[key] for key in SEMANTIC_FIELDS}


def semantic_hash(rows):
    return hashlib.sha256(canonical([semantic(row) for row in rows])).hexdigest()


def read_rows(path):
    rows = [read_json(line) for line in Path(path).read_text().splitlines()]
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("coverage: duplicate case ID")
    return rows


def scoring_options(question):
    if question["type"] == "noul":
        return ["false", "true"]
    if question["type"] == "choice":
        return list(question["criteria"])
    return option_ids(question)


def top_label(question, probabilities):
    return max(scoring_options(question), key=probabilities.__getitem__)


def expected_answer(question, probabilities):
    kind = question["type"]
    if kind == "noul":
        return {"type": kind, "noul": round(probabilities["true"], 4)}
    options = scoring_options(question)
    if kind == "choice":
        choice = max(options, key=probabilities.__getitem__)
        return {"type": kind, "choice": choice, "confidence": round(probabilities[choice], 4),
                "probabilities": {key: round(probabilities[key], 4) for key in options}}
    return {"type": kind, "score": round(sum(i * probabilities[key] for i, key in enumerate(options)), 4),
            "confidence": round(max(probabilities[key] for key in options), 4),
            "legend": dict(zip(options, question["criteria"])),
            "probabilities": {key: round(probabilities[key], 4) for key in options}}


def validate_output(case, original, row):
    if original.get("status") != "ok" or row.get("status") != "ok":
        raise ValueError(f"coverage: execution error for {case['id']}")
    if canonical(row.get("encoded")) != canonical(original.get("encoded")):
        raise ValueError(f"input identity: encoded request differs for {case['id']}")
    encoded = row["encoded"]
    if not 0 < len(encoded["input_ids"]) <= MAX_INPUT or encoded.get("media") is not None:
        raise ValueError("input identity: invalid text input length or media")
    if any(type(token) is not int or token < 0 for token in encoded["input_ids"]):
        raise ValueError("input identity: token IDs must be nonnegative integers")
    questions = case["record"]["questions"]
    if [q["question_id"] for q in encoded["questions"]] != list(questions):
        raise ValueError("input identity: question order differs")
    if len(row.get("logits", [])) != len(questions):
        raise ValueError("shape: logit question count differs")
    for (qid, question), enc, logits in zip(questions.items(), encoded["questions"], row["logits"]):
        if type(enc.get("question_type")) is not int or enc["question_type"] != {"noul": 0, "choice": 1, "score": 2}[question["type"]]:
            raise ValueError("input identity: question type differs")
        if enc["option_ids"] != option_ids(question) or len(logits) != len(enc["option_ids"]):
            raise ValueError(f"shape: option order or logit shape differs for {qid}")
        if len(enc.get("option_spans", [])) != len(enc["option_ids"]):
            raise ValueError("input identity: option span count differs")
        for span in [enc.get("question_span"), *enc["option_spans"]]:
            if not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span) or not 0 <= span[0] < span[1] <= len(encoded["input_ids"]):
                raise ValueError("input identity: invalid question or option span")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in logits):
            raise ValueError(f"shape: nonfinite or nonnumeric logits for {qid}")
    validate_probabilities(case["record"], row["probabilities"])
    for (qid, question), logits in zip(questions.items(), row["logits"]):
        exponentials = [math.exp(value - max(logits)) for value in logits]
        total = sum(exponentials)
        if any(abs(row["probabilities"][qid][key] - value / total) > 1e-6
               for key, value in zip(option_ids(question), exponentials)):
            raise ValueError("probability: vector is inconsistent with recorded logits")
    response = row["systemone"]
    expected = {qid: expected_answer(q, row["probabilities"][qid]) for qid, q in questions.items()}
    if canonical(response["answers"]) != canonical(expected) or canonical(response["usage"]) != canonical({"input_tokens": len(encoded["input_ids"]), "output_tokens": 0}):
        raise ValueError("serialization: SystemOne differs from complete raw probabilities")
    if response["model"] != original["systemone"]["model"]:
        raise ValueError("serialization: model identity differs")


def correctness(raw_gold, question, probabilities):
    selected = top_label(question, probabilities)
    if isinstance(raw_gold, str):
        return int(selected == raw_gold), "rule_label"
    gold = raw_gold.get("probabilities", raw_gold)
    return int(gold[selected] == max(gold.values())), "teacher_distribution" if "probabilities" in raw_gold else "known_distribution"


def compare(cases, labels, original, candidate):
    expected_ids = [case["id"] for case in cases]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("coverage: invalid trusted request inventory")
    if [r["id"] for r in original] != expected_ids or [r["id"] for r in candidate] != expected_ids:
        raise ValueError("coverage: missing, extra, duplicated or reordered case IDs")
    if set(labels) != set(expected_ids):
        raise ValueError("coverage: evaluator metadata inventory differs")
    groups = defaultdict(lambda: {"count": 0, "agree": 0})
    quality = defaultdict(lambda: {"count": 0, "stock_correct": 0, "candidate_correct": 0})
    total_error = 0.0
    max_error = 0.0
    probability_count = 0
    decisions = 0
    high_margin_disagreements = []
    rule_regressions = []
    case_summaries = []
    for case, stock, result in zip(cases, original, candidate):
        validate_output(case, stock, stock)
        validate_output(case, stock, result)
        metadata = labels[case["id"]]
        gold = metadata.get("gold", metadata)
        local = []
        for qid, question in case["record"]["questions"].items():
            a, b = stock["probabilities"][qid], result["probabilities"][qid]
            errors = [abs(a[key] - b[key]) for key in option_ids(question)]
            max_error = max(max_error, max(errors))
            total_error += sum(errors)
            probability_count += len(errors)
            a_top, b_top = top_label(question, a), top_label(question, b)
            agreement = int(a_top == b_top)
            ranked = sorted(a.values(), reverse=True)
            margin = ranked[0] - ranked[1] if len(ranked) > 1 else 1.0
            if margin >= .01 and not agreement:
                high_margin_disagreements.append([case["id"], qid])
            a_correct, kind = correctness(gold[qid], question, a)
            b_correct, _ = correctness(gold[qid], question, b)
            if kind == "rule_label" and a_correct and not b_correct:
                rule_regressions.append([case["id"], qid])
            language = metadata.get("language", "en" if kind == "teacher_distribution" else case["id"].rsplit("-", 1)[-1])
            category = metadata.get("category", metadata.get("workflow", "probability"))
            for key in ("overall", "language/" + language, "type/" + question["type"]):
                groups[key]["count"] += 1
                groups[key]["agree"] += agreement
            for key in ((case["suite"], kind, "category", category), (case["suite"], kind, "language", language),
                        (case["suite"], kind, "type", question["type"])):
                quality[key]["count"] += 1
                quality[key]["stock_correct"] += a_correct
                quality[key]["candidate_correct"] += b_correct
            decisions += 1
            local.append({"question": qid, "type": question["type"], "stock_label": a_top,
                          "candidate_label": b_top, "stock_margin": margin, "max_abs": max(errors),
                          "mean_abs": sum(errors) / len(errors), "label_kind": kind,
                          "stock_correct": a_correct, "candidate_correct": b_correct})
        case_summaries.append({"id": case["id"], "decisions": local})
    mean_error = total_error / probability_count
    failures = []
    if max_error > 1e-3:
        failures.append("probability: maximum absolute error exceeds 1e-3")
    if mean_error > 1e-4:
        failures.append("probability: mean absolute error exceeds 1e-4")
    for key, counts in groups.items():
        percentage = 99 if key == "overall" else 98
        if counts["agree"] * 100 < counts["count"] * percentage:
            failures.append(f"top-label: {key} agreement below {percentage}%")
    if high_margin_disagreements:
        failures.append("top-label: confident stock decision changed")
    if rule_regressions:
        failures.append("quality: a correct deterministic decision became wrong")
    for key, values in quality.items():
        if key[2] == "category" and values["candidate_correct"] < values["stock_correct"]:
            failures.append("quality: group correct count decreased: " + repr(key))
    return {"passed": not failures, "failures": failures, "requests": len(cases), "decisions": decisions,
            "probability_entries": probability_count, "max_abs": max_error, "mean_abs": mean_error,
            "fidelity_groups": dict(groups), "quality_groups": [{"group": list(k), **v} for k, v in quality.items()],
            "high_margin_disagreements": high_margin_disagreements, "rule_regressions": rule_regressions,
            "cases": case_summaries}


def validate_review(path, *, candidate_commit, pairs_path, candidate_hash, original_hash, cases, evidence_bindings=None):
    review = read_json(Path(path).read_text())
    expected = {"schema": "enginetailor.clef_review.v1", "candidate_commit": candidate_commit,
                "pairs_sha256": sha256(pairs_path), "semantic_output_sha256": candidate_hash,
                "original_manifest_sha256": original_hash}
    if evidence_bindings is not None:
        expected["evidence_bindings"] = evidence_bindings
    if any(review.get(key) != value for key, value in expected.items()):
        raise ValueError("review: source or evidence binding differs")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip() or not isinstance(review.get("method"), str) or len(review["method"].strip()) < 40:
        raise ValueError("review: reviewer and method are required")
    verdicts = review.get("cases", [])
    if sorted(r.get("id", "") for r in verdicts) != sorted(c["id"] for c in cases):
        raise ValueError("review: every case must appear exactly once")
    for row in verdicts:
        if row.get("verdict") != "equivalent" or not isinstance(row.get("reason"), str) or len(row["reason"].strip()) < 20:
            raise ValueError("review: missing, uncertain or regressed case verdict")
    if review.get("category_quality_verdict") != "no_substantive_regression" or not isinstance(review.get("category_quality_reason"), str) or not review["category_quality_reason"].strip():
        raise ValueError("review: category quality comparison is missing or blocking")
    return review
