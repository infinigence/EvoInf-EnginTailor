"""Build a deterministic Clef validation pack for the public CPU gates.

The pack mirrors the layout produced by
targets/clef-flash9b-4bit-m1pro-text-b1-4k/delivery/build_validation_pack.py
but is generated from synthetic data so the public target tests run on any
checkout without campaign data or model weights. It satisfies the adapter's
inventory contract: 542 cases, 2386 total questions, 8 distinct timing cases.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "enginetailor.clef_validation_pack.v1"
SUITE_COUNT = 542
DECISION_COUNT = 2386
MODEL = "mlx-community/clef-flash-4bit"
REVISION = "b5adbe2c3a95200d4bf04a0727c8ec457157d5e1"
REFERENCE_SHA256 = "852223c944819a32fad5cf798d9d1dff30419820eaf5ad1f10cb9698afec97d5"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _questions(case_index, count):
    questions = {}
    for q in range(count):
        # Vary the high-probability option so corruption controls find a sensitive vector.
        high_option = str((case_index + q) % 2)
        questions[f"q{q}"] = {
            "type": "score",
            "instructions": f"Rate fixture case {case_index} question {q}.",
            "criteria": ["low", "high"],
        }
    return questions


def _probabilities(case_index, q_index):
    high = 0.7 + ((case_index + q_index) % 3) * 0.05
    low = 1.0 - high
    return {"0": round(low, 6), "1": round(high, 6)}


def _encoded(case_index, q_count, n_tokens=6):
    input_ids = [100 + i for i in range(n_tokens)]
    questions = []
    for q in range(q_count):
        questions.append({
            "question_id": f"q{q}",
            "question_type": 2,
            "option_ids": ["0", "1"],
            "question_span": [1, 3],
            "option_spans": [[3, 4], [4, 5]],
        })
    return {"input_ids": input_ids, "questions": questions, "media": None}


def _logits(case_index, q_index):
    p = _probabilities(case_index, q_index)
    return [math.log(p["0"]), math.log(p["1"])]


def _systemone_answers(case_index, q_count):
    answers = {}
    for q in range(q_count):
        p = _probabilities(case_index, q)
        score = round(0 * p["0"] + 1 * p["1"], 4)
        answers[f"q{q}"] = {
            "type": "score",
            "score": score,
            "confidence": round(max(p.values()), 4),
            "legend": {"0": "low", "1": "high"},
            "probabilities": {"0": p["0"], "1": p["1"]},
        }
    return answers


def _systemone(case_index, q_count, n_tokens=6):
    return {
        "answers": _systemone_answers(case_index, q_count),
        "usage": {"input_tokens": n_tokens, "output_tokens": 0},
        "model": MODEL,
    }


def case_question_counts():
    base = DECISION_COUNT // SUITE_COUNT
    extra = DECISION_COUNT % SUITE_COUNT
    return [base + 1 if i < extra else base for i in range(SUITE_COUNT)]


def timing_case_indices():
    # Spread timing cases across the suite; each must have at least 2 questions.
    return [0, 1, 2, 3, 4, 5, 6, 7]


def case_row(case_index, q_count):
    return {
        "id": f"fixture-{case_index:03d}-en",
        "record": {
            "state": {"inventory": [{"sku": f"sku-{case_index}", "on_hand": case_index}]},
            "questions": _questions(case_index, q_count),
        },
    }


def original_row(case_index, q_count):
    return {
        "id": f"fixture-{case_index:03d}-en",
        "status": "ok",
        "encoded": _encoded(case_index, q_count),
        "logits": [_logits(case_index, q) for q in range(q_count)],
        "probabilities": {f"q{q}": _probabilities(case_index, q) for q in range(q_count)},
        "systemone": _systemone(case_index, q_count),
    }


def build_pack(pack_root):
    pack_root = Path(pack_root).resolve()
    pack_root.mkdir(parents=True, exist_ok=False)
    counts = case_question_counts()
    cases = [case_row(i, counts[i]) for i in range(SUITE_COUNT)]
    originals = [original_row(i, counts[i]) for i in range(SUITE_COUNT)]

    original_dir = pack_root / "original"
    original_dir.mkdir()
    identity = {
        "model": MODEL,
        "revision": REVISION,
        "files": {"config.json": "f" * 64},
        "backbone_weight_keys": ["backbone.weight"],
        "head_weight_keys": ["head.weight"],
        "versions": {"mlx": "0.0.0"},
        "backend": "mlx",
        "head_dtype": "float32",
        "reference_sha256": REFERENCE_SHA256,
        "callables": {
            "model": "enginetailor.models.clef_flash.reference.ClefMLX",
            "backbone": "enginetailor.models.clef_flash.reference.Backbone",
            "text_model": "enginetailor.models.clef_flash.reference.TextModel",
            "joint_head": "enginetailor.models.clef_flash.reference.JointHead",
        },
    }
    save(original_dir / "identity.json", identity)
    (original_dir / "outputs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in originals)
    )
    save(original_dir / "manifest.json", {
        "schema": "enginetailor.clef_original_manifest.v1",
        "source_commit": "ad8bb2c74018db8e20784148fbfc7883962912ed",
        "requests": SUITE_COUNT,
        "errors": 0,
        "files": {
            "identity.json": sha256(original_dir / "identity.json"),
            "outputs.jsonl": sha256(original_dir / "outputs.jsonl"),
        },
    })

    evaluation = pack_root / "evaluation"
    evaluation.mkdir()
    (evaluation / "main.requests.jsonl").write_text(
        "".join(json.dumps({"id": c["id"], "record": c["record"]}, ensure_ascii=False, allow_nan=False) + "\n" for c in cases)
    )
    labels = {
        c["id"]: {
            "gold": {qid: "1" for qid in c["record"]["questions"]},
            "language": "en",
            "category": "fixture",
        }
        for c in cases
    }
    save(evaluation / "main.labels.json", labels)
    save(evaluation / "MANIFEST.json", {
        "schema": "enginetailor.clef_evaluation_manifest.v1",
        "files": {
            "main.requests.jsonl": sha256(evaluation / "main.requests.jsonl"),
            "main.labels.json": sha256(evaluation / "main.labels.json"),
        },
    })

    timing_cases = [
        {"id": cases[i]["id"], "stratum": f"stratum-{i}", "total_tokens": len(originals[i]["encoded"]["input_ids"])}
        for i in timing_case_indices()
    ]
    save(pack_root / "timing-suite.json", {"cases": timing_cases})
    save(pack_root / "environment.json", {
        "python_sha256": "0" * 64,
        "python_version": "fixture",
        "hardware": "fixture",
        "packages": {},
    })

    files = {
        p.relative_to(pack_root).as_posix(): sha256(p)
        for p in sorted(pack_root.rglob("*"))
        if p.is_file()
    }
    manifest = {
        "schema": SCHEMA,
        "source_data": {"fixture": "tests/fixtures/clef.py"},
        "files": files,
    }
    save(pack_root / "manifest.json", manifest)
    return sha256(pack_root / "manifest.json")
