"""Validate the unchanged native originals and all exported text-agent evidence."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from orchestrate import target_agent_text as public
from orchestrate.target_agent_text_protocol import (
    PAIRS, PERFORMANCE_IDS, PROTOCOL, canonical_hash, decide_pairs,
    numerical_decision, round_case_ids,
)
from orchestrate.target_agent_text_consumer import file_digest, memory_observations, normalized_rows
from .target_publish import PublishError

SEED = "060c58b20e40faffe3f70b4c220f21a8d85c6b08"
CAMPAIGN = "qwen3-m4-text-agent-12h-20261010-s04"
PREFIX = "campaigns/" + CAMPAIGN
PINS = {
    "manifest": {"path": "campaigns/qwen3-m4-text-agent-12h-20261010-s03/preparation/materialized/manifest.json",
                 "sha256": "3a6d96a30edce59162e07c793c1379a2183fc90de1d67e38effcd82b3fc0a1d4"},
    "reference": {"path": "campaigns/qwen3-m4-text-agent-12h-20261010-s03/originals/behavioral",
                  "sha256": "c1f9adb1e81496c6deb9df566493d5e6f78cd475bd7dba043281b5e4df03776e"},
    "numerical": {"path": PREFIX + "/originals/numerical",
                  "sha256": "abeb6cac3cb9814fffc54cbce112af123a7d34e3cea6a53e1358461a2929612c"},
    "oracle_review": {"path": PREFIX + "/preparation/oracle-proof/review.json",
                      "sha256": "5a2a49f22f33966e73d29aafe929170ecfebce498326d36d092494a88c70940f"},
}
ORIGINAL_QUALITY = {"passed": 15, "failed": 196, "uncertain": 1, "total": 212}
QUALITY_AUDIT = "campaigns/qwen3-m4-text-agent-12h-20261010-s03/preparation/BEHAVIORAL212-COMPLETE-AUDIT.json"
QUALITY_AUDIT_SHA256 = "8d2d8ab4bb2fe6d04e7806cbeb9a3b3c00620aa2b6eaae859043ccb0ab60b5ed"


def native_corpus(repo, spec=None):
    """Use the existing native/lifetime validators; never translate originals."""
    from enginetailor.models.mlx import agent_text_eval as runner, gate_agent_text as gate
    from .existing_source import committed
    repo = Path(repo).resolve(strict=True)
    paths = {name: repo / descriptor["path"] for name, descriptor in PINS.items()}
    for name, descriptor in PINS.items():
        path = paths[name] if name in {"manifest", "oracle_review"} else paths[name] / "receipt.json"
        committed(repo, path.relative_to(repo).as_posix(), descriptor["sha256"])
    materialized = runner.load_materialized(paths["manifest"].parent)
    original = runner.load_collection(paths["reference"])
    numerical = gate.load_numerical_collection(paths["numerical"])
    full_ids = [r["id"] for r in materialized["requests"]]
    cohort = round_case_ids(full_ids)
    for data, role, ids in ((original, "behavioral_reference", full_ids),
                            (numerical, "numerical_reference", cohort)):
        gate.validate_collection(data, source=SEED, role=role, materialized=materialized, ids=ids)
    if original["manifest"]["binding"]["snapshot"] != numerical["manifest"]["binding"]["snapshot"]:
        raise PublishError("native behavioral/numerical checkpoint bindings differ")
    approval = gate.validate_oracle_approval(numerical, paths, control_root=repo)
    originals = {r["id"]: r for r in original["rows"]}
    audit = json.loads(committed(repo, QUALITY_AUDIT, QUALITY_AUDIT_SHA256))
    absolute = {}
    for descriptor in audit["review_batches"]:
        batch = json.loads(committed(repo, descriptor["path"], descriptor["sha256"]))
        for row in batch["reviews"]:
            path = paths["reference"] / runner._case_filename(row["id"])
            if (row["id"] in absolute or row["id"] not in originals
                    or row["original_record_path"] != path.relative_to(repo).as_posix()
                    or row["original_record_sha256"] != file_digest(path)
                    or row.get("reviewed_full_decoded_output") is not True):
                raise PublishError("frozen original absolute-quality review changed")
            absolute[row["id"]] = {"pass": "passed", "fail": "failed", "uncertain": "uncertain"}[row["verdict"]]
    if (set(absolute) != set(full_ids) or {status: list(absolute.values()).count(status)
            for status in ("passed", "failed", "uncertain")} != {k: v for k, v in ORIGINAL_QUALITY.items() if k != "total"}):
        raise PublishError("frozen original quality denominator changed")
    if any(r["prompt_ids"] != originals[r["id"]]["prompt_ids"] for r in numerical["rows"]):
        raise PublishError("native oracle prompts differ from behavioral originals")
    bundle = {"schema": public.BUNDLE_SCHEMA,
        "materialized": {k: materialized[k] for k in ("manifest", "requests", "binding")},
        "prepared": {r["id"]: {k: r[k] for k in ("rendered_prompt", "prompt_ids")} for r in original["rows"]},
        "numerical": {r["id"]: r["token_ids"] for r in numerical["rows"]},
        "eos_token_ids": original["manifest"]["binding"]["eos_token_ids"]}
    if spec is not None:
        public.validate_spec(spec)
        if (spec.get("text_agent_reference") != PINS or spec["text_agent_inputs"] != bundle
                or spec["delivery"]["semantic_reference"] != PINS["reference"]["path"]
                or spec["delivery"]["semantic_receipt_sha256"] != PINS["reference"]["sha256"]
                or spec["delivery"]["checkpoint"]["manifest_sha256"] != original["manifest"]["binding"]["snapshot"]["manifest_sha256"]):
            raise PublishError("public spec substitutes native inputs, original receipts or checkpoint")
    return {"materialized": materialized, "original": original, "numerical": numerical,
            "bundle": bundle, "oracle_review": approval, "original_absolute_cases": absolute}


def expected_identity(spec, manifest_sha256):
    return {"source_commit": spec["source_commit"], "delivery_source_commit": spec["delivery_source_commit"],
        "manifest_sha256": manifest_sha256,
        "snapshot_sha256": spec["delivery"]["checkpoint"]["manifest_sha256"],
        "selected_variant": spec["selected_variant"],
        "eos_token_ids": spec["text_agent_inputs"]["eos_token_ids"],
        **spec["delivery"]["qualification_review"]}


def bound_collection(data, spec, manifest_sha256, native, *, environment=None, teacher=False):
    binding = data["binding"]
    if any(binding.get(k) != v for k, v in expected_identity(spec, manifest_sha256).items()):
        raise PublishError("public source, API, checkpoint, input or protocol binding differs")
    observed = binding.get("environment", {})
    baseline = native["original"]["manifest"]["binding"]
    runtime_environment = observed.get("environment", {})
    device = runtime_environment.get("mlx_device", {})
    if (binding.get("environment_sha256") != canonical_hash(observed)
            or observed.get("status") != "PASS"
            or observed.get("snapshot_sha256") != binding["snapshot_sha256"]
            or observed.get("hardware") != spec["delivery"]["hardware"]
            or observed.get("versions") != baseline["versions"]
            or observed.get("python") != baseline["environment"]["python"]
            or runtime_environment.get("python") != observed["python"]
            or runtime_environment.get("platform") != baseline["environment"]["platform"]
            or runtime_environment.get("packages") != observed["versions"]
            or runtime_environment.get("mlx_variant") != "fusion"
            or {"device_name": device.get("device_name"), "memory_bytes": device.get("memory_size")}
                != spec["delivery"]["hardware"]
            or (environment is not None and observed != environment)):
        raise PublishError("public execution environment is stale or inconsistent")
    bundle = native["bundle"]
    requests = {r["id"]: r for r in bundle["materialized"]["requests"]}
    metadata = {r["id"]: r for r in bundle["materialized"]["manifest"]["rows"]}
    for row in data["rows"] + data["warmup_rows"]:
        case_id = row["id"]
        if (row.get("request") != requests[case_id] or row.get("metadata") != metadata[case_id]
                or any(row.get(k) != v for k, v in bundle["prepared"][case_id].items())
                or row.get("selected_api") != binding["selected_api"]
                or set(row.get("runtime_weight_dtypes", {})) != {"bfloat16"}
                or type(row["runtime_weight_dtypes"]["bfloat16"]) is not int
                or row["runtime_weight_dtypes"]["bfloat16"] <= 0
                or row.get("scoring") != {"status": "deferred", "authority": "native suite controller after collection"}
                or row["timing"].get("boundary") != "native request start through selected-stream drain, synchronization and full text decoding"):
            raise PublishError("public selected request, prompt, precision or boundary changed")
        if teacher and row.get("reference_token_ids") != bundle["numerical"][case_id]:
            raise PublishError("public teacher forcing changed its original trajectory")
        memory_observations(row)
    return observed


def validate_evidence(folder, spec, commit, manifest_sha256, native):
    """Recompute numerical, control and qualify decisions from all raw occurrences."""
    folder = Path(folder)
    ids = [r["id"] for r in native["materialized"]["requests"]]
    cohort = round_case_ids(ids)
    infer = public.load_collection(folder / "answers.collection", ids)
    environment = bound_collection(infer, spec, manifest_sha256, native)
    answer_file = json.loads((folder / "answers.json").read_text())
    if answer_file != {"binding": infer["binding"], "answers": infer["rows"]}:
        raise PublishError("public infer output differs from its sealed raw collection")
    numerical = public.load_collection(folder / "benchmark/numerical", cohort, teacher=True)
    bound_collection(numerical, spec, manifest_sha256, native, environment=environment, teacher=True)
    quality = numerical_decision(numerical["rows"], cohort)
    control = numerical_decision(numerical["rows"], cohort, corrupt=True)
    if (not quality["passed"] or not control["control_passed"]
            or json.loads((folder / "benchmark/gate.json").read_text()) != quality
            or json.loads((folder / "benchmark/control.json").read_text()) != control):
        raise PublishError("public numerical/control evidence is red or cannot be reproduced")
    draw = folder / "benchmark/draw"
    receipt = json.loads((draw / "receipt.json").read_text())
    request = json.loads((draw / "request.json").read_text())
    if (receipt.get("status") != "completed" or receipt.get("binding") != infer["binding"]
            or request != {"protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
                           "mode": "qualify", "same_source": True}
            or set(receipt.get("artifacts", {})) != {"request.json", "summary.json"}
            or set(receipt.get("arm_receipts", {})) != {f"arm{i:02d}" for i in range(12)}):
        raise PublishError("public draw lacks its exact twelve-arm qualification contract")
    for name, sha in receipt["artifacts"].items():
        if file_digest(draw / name) != sha:
            raise PublishError("public draw artifact changed")
    accepted = {r["id"]: r for r in infer["rows"]}
    arms, occurrences = [], []
    for pair, order in enumerate(PAIRS):
        for position, letter in enumerate(order):
            index = len(arms)
            arm_path = draw / f"arm{index:02d}"
            if file_digest(arm_path / "receipt.json") != receipt["arm_receipts"][arm_path.name]:
                raise PublishError("public arm receipt changed")
            data = public.load_collection(arm_path, PERFORMANCE_IDS, warmup=True)
            bound_collection(data, spec, manifest_sha256, native, environment=environment)
            for phase, rows in (("warmup", data["warmup_rows"]), ("measured", data["rows"])):
                for row in rows:
                    if any(row[key] != accepted[row["id"]][key] for key in public.PAYLOAD_KEYS):
                        raise PublishError("public benchmark output has no exact full-answer review join")
                    occurrences.append({"arm": index, "phase": phase, "id": row["id"],
                        "answer_sha256": canonical_hash({k: row[k] for k in public.PAYLOAD_KEYS})})
            arms.append({"pair": pair, "position": position, "role": "base" if letter == "A" else "candidate",
                         "rows": normalized_rows(data)})
    decision = decide_pairs(arms)
    if json.loads((draw / "summary.json").read_text()) != decision or not decision["guardrails_passed"]:
        raise PublishError("public qualify draw is red or cannot be reproduced")
    from enginetailor.models.mlx import agent_text_eval as runner
    scorer = runner._suite()
    pairs = []
    for original, candidate in zip(native["original"]["rows"], infer["rows"]):
        candidate = copy.deepcopy(candidate)
        candidate["scoring"] = scorer.grade(native["materialized"]["keys"][candidate["id"]]["scoring"], candidate["text"])
        pairs.append({"id": original["id"], "original": original, "candidate": candidate,
            "original_task_status": native["original_absolute_cases"][original["id"]],
            "identical": all(original[k] == candidate[k] for k in public.PAYLOAD_KEYS)})
    return {"status": "review_required", "target_commit": commit, "manifest_sha256": manifest_sha256,
        "pairs_sha256": canonical_hash(pairs), "pairs": pairs, "occurrences": occurrences,
        "occurrences_sha256": canonical_hash(occurrences), "numerical": quality,
        "control": control, "paired": decision, "original_absolute_quality": ORIGINAL_QUALITY,
        "full_lifetime_reserved_peak_bytes": None,
        "source_commit": spec["source_commit"], "delivery_source_commit": spec["delivery_source_commit"],
        "reference_receipt_sha256": PINS["reference"]["sha256"],
        "numerical_receipt_sha256": PINS["numerical"]["sha256"],
        "answers_sha256": file_digest(folder / "answers.json")}


def review_answers(evidence, review):
    """Require identified full212 review; baseline quality remains descriptive."""
    keys = ("target_commit", "manifest_sha256", "source_commit", "delivery_source_commit",
            "reference_receipt_sha256", "numerical_receipt_sha256", "answers_sha256",
            "pairs_sha256", "occurrences_sha256")
    if (review.get("schema") != public.REVIEW_SCHEMA
            or any(review.get(k) != evidence[k] for k in keys)
            or review.get("original_absolute_quality") != ORIGINAL_QUALITY):
        raise PublishError("full212 review is stale or changes the baseline quality denominator")
    reviewer = review.get("reviewer", {})
    if (reviewer.get("kind") not in {"agent", "human"} or not reviewer.get("name", "").strip()
            or len(reviewer.get("method", "").strip()) < 16):
        raise PublishError("full212 review requires an identified reader and method")
    cases = review.get("cases", [])
    pairs = evidence["pairs"]
    if len(pairs) != 212 or [r.get("id") for r in cases] != [r["id"] for r in pairs]:
        raise PublishError("review must include every complete original/public pair exactly once")
    for case, pair in zip(cases, pairs):
        if case.get("original_task_status") != pair["original_task_status"]:
            raise PublishError("review cannot relabel frozen original absolute quality")
        if (case.get("status") != ("identical" if pair["identical"] else "equivalent")
                or case.get("complete_answers_read") is not True or len(case.get("reason", "").strip()) < 24):
            raise PublishError("unreviewed, uncertain or regressed full answer blocks qualification")
        for role in ("original", "candidate"):
            score = pair[role]["scoring"]
            assessment = case.get(role + "_task_status")
            if assessment not in {"passed", "failed", "uncertain"}:
                raise PublishError("absolute quality assessment is missing")
            automatic = {"pass": "passed", "passed": "passed", "fail": "failed", "failed": "failed"}.get(score["status"])
            if automatic and assessment != automatic:
                raise PublishError("absolute review cannot override a native exact task score")
            if not automatic:
                if len(case.get(role + "_task_reason", "").strip()) < 24:
                    raise PublishError("rubric or uncertain absolute score requires its own reason")
            if score["status"] == "needs_review":
                rubric = case.get(role + "_rubric", [])
                critical = case.get(role + "_critical_failures", [])
                if ([r.get("criterion") for r in rubric] != score["criteria"]
                        or any(r.get("status") not in {"passed", "failed", "uncertain"}
                               or len(r.get("reason", "").strip()) < 16 for r in rubric)
                        or [r.get("criterion") for r in critical] != score["critical_failures"]
                        or any((r.get("present") is not None and type(r["present"]) is not bool)
                               or "present" not in r or len(r.get("reason", "").strip()) < 16 for r in critical)):
                    raise PublishError("absolute rubric review must assess every criterion and critical failure")
                failed = any(r["status"] == "failed" for r in rubric) or any(r["present"] is True for r in critical)
                certain = all(r["status"] == "passed" for r in rubric) and all(r["present"] is False for r in critical)
                if assessment != ("failed" if failed else "passed" if certain else "uncertain"):
                    raise PublishError("absolute quality differs from the recorded rubric judgments")
            if not pair["identical"]:
                excerpt = case.get(role + "_excerpt", "")
                if not excerpt.strip() or excerpt not in pair[role]["text"]:
                    raise PublishError("changed answers require excerpts from both complete outputs")
        if pair["identical"] and case["original_task_status"] != case["candidate_task_status"]:
            raise PublishError("identical output cannot change absolute task assessment")
        if not pair["identical"] and len(case.get("introduced_change", "").strip()) < 16:
            raise PublishError("changed answer lacks an explicit semantic change assessment")
    return {**evidence, "status": "PASS", "review": review,
            "candidate_absolute_quality": {status: sum(c["candidate_task_status"] == status for c in cases)
                                           for status in ("passed", "failed", "uncertain")}}
