"""Validate declared workload coverage without claiming measured acceptance."""

from __future__ import annotations

import json
import math
from typing import Any

STANDARD_INPUT_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
METRICS = {"prefill", "ttft", "tpot", "request_latency", "peak_memory"}


class WorkloadCoverageError(ValueError):
    """A workload declaration is incomplete or inconsistent."""


def _object(value: Any, field: str, required: set[str], optional: set[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise WorkloadCoverageError(f"{field} must be an object")
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing or unknown:
        raise WorkloadCoverageError(f"{field} fields missing={sorted(missing)}, unknown={sorted(unknown)}")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkloadCoverageError(f"{field} must be a nonempty string")
    return value.strip()


def _integer(value: Any, field: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise WorkloadCoverageError(f"{field} must be an integer >= {minimum}")
    return value


def _list(value: Any, field: str, *, allow_empty: bool = False) -> list:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise WorkloadCoverageError(f"{field} must be a {'possibly empty ' if allow_empty else 'nonempty '}list")
    return value


def _unique(values: list, field: str) -> None:
    if len(values) != len(set(values)):
        raise WorkloadCoverageError(f"{field} contains duplicates")


def _json_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise WorkloadCoverageError(f"workload_coverage contains duplicate key {key!r}")
        result[key] = value
    return result


def compile_workload_coverage(
    front_matter: dict[str, str], *, required: bool = False,
) -> dict[str, Any] | None:
    """Return the normalized policy-1 matrix, or preserve absent historical policy."""
    fields = {"workload_coverage_policy_version", "workload_coverage"}
    present = fields & front_matter.keys()
    if not present and not required:
        return None
    if present != fields:
        raise WorkloadCoverageError("workload coverage requires workload_coverage_policy_version and workload_coverage")
    if front_matter["workload_coverage_policy_version"].strip() != "1":
        raise WorkloadCoverageError("workload_coverage_policy_version must be 1")
    try:
        raw = json.loads(front_matter["workload_coverage"], object_pairs_hook=_json_object)
    except (ValueError, TypeError) as exc:
        raise WorkloadCoverageError(f"workload_coverage must be valid JSON: {exc}") from exc
    common = {"kind", "scope", "production_source", "metrics", "cases"}
    if not isinstance(raw, dict) or raw.get("kind") not in ("text", "non_text"):
        raise WorkloadCoverageError("workload_coverage.kind must be text or non_text")
    text_target = raw["kind"] == "text"
    kind_fields = {"supported_input_lengths", "excluded_lengths"} if text_target else {"non_text_reason", "axes"}
    _object(raw, "workload_coverage", common | kind_fields, {"evaluation_case_ids", "aggregation"})
    per_case_only = "aggregation" in raw
    if per_case_only:
        aggregation = _object(raw["aggregation"], "aggregation", {"kind", "reason", "evidence"})
        if aggregation["kind"] != "per_case_only":
            raise WorkloadCoverageError("aggregation.kind must be per_case_only")
    result = {key: raw[key] for key in ("kind", "scope", "production_source")}
    for key in ("scope", "production_source"):
        result[key] = _text(raw[key], key)
    metrics = _object(raw["metrics"], "metrics", METRICS)
    result["metrics"] = {}
    for key, spec in metrics.items():
        _object(spec, f"metrics.{key}", set(), {"protocol", "not_applicable"})
        if len(spec) != 1:
            raise WorkloadCoverageError(f"metrics.{key} needs exactly protocol or not_applicable")
        result["metrics"][key] = {name: _text(value, f"metrics.{key}.{name}") for name, value in spec.items()}
    if not text_target:
        result["non_text_reason"] = _text(raw["non_text_reason"], "non_text_reason")
        axes = raw["axes"]
        if not isinstance(axes, dict) or not axes:
            raise WorkloadCoverageError("axes must be a nonempty object")
        result["axes"] = {_text(key, "axis name"): _text(value, f"axes.{key}") for key, value in axes.items()}

    case_fields = {"id", "role", "weight", "input_suite", "correctness_protocol", "regression_rule", "batch", "concurrency", "cache_state"}
    shape_fields = {"input_tokens", "output_tokens", "max_context_tokens"} if text_target else {"shape"}
    cases = []
    for case in _list(raw["cases"], "cases"):
        _object(case, "case", case_fields | shape_fields)
        normalized = {key: _text(case[key], f"case.{key}") for key in case_fields - {"weight", "batch", "concurrency"}}
        role = normalized["role"]
        if role not in {"primary", "guard"}:
            raise WorkloadCoverageError("case.role must be primary or guard")
        weight = case["weight"]
        if type(weight) not in {int, float} or not 0 <= weight <= 1:
            raise WorkloadCoverageError("case.weight must be finite and nonnegative")
        if (role == "primary" and weight <= 0) or (role == "guard" and weight != 0):
            raise WorkloadCoverageError("primary weights must be positive and guard weights must be zero")
        if per_case_only and role != "guard":
            raise WorkloadCoverageError("per_case_only aggregation requires every case to be a zero-weight guard")
        normalized["weight"] = weight
        for key in ("batch", "concurrency"):
            normalized[key] = _integer(case[key], f"case.{key}")
        if text_target:
            for key in shape_fields:
                normalized[key] = _integer(case[key], f"case.{key}", 0 if key == "output_tokens" else 1)
            if normalized["input_tokens"] + normalized["output_tokens"] > normalized["max_context_tokens"]:
                raise WorkloadCoverageError("case exceeds max_context_tokens capacity")
        else:
            shape = case["shape"]
            if not isinstance(shape, dict) or not shape or set(shape) != set(result["axes"]):
                raise WorkloadCoverageError("case.shape must specify every declared non_text axis")
            normalized["shape"] = {
                key: _text(value, f"shape.{key}") if isinstance(value, str) else _integer(value, f"shape.{key}")
                for key, value in shape.items()
            }
        cases.append(normalized)
    ids = [case["id"] for case in cases]
    _unique(ids, "case ids")
    if per_case_only:
        # No production distribution is known: every case is reported on its own and no aggregate is formed.
        result["aggregation"] = {"kind": "per_case_only",
                                 "reason": _text(raw["aggregation"]["reason"], "aggregation.reason"),
                                 "evidence": _text(raw["aggregation"]["evidence"], "aggregation.evidence")}
    else:
        primary_weight = math.fsum(case["weight"] for case in cases if case["role"] == "primary")
        if not math.isclose(primary_weight, 1, rel_tol=0, abs_tol=1e-9):
            raise WorkloadCoverageError("primary case weights must sum to 1")
    result["cases"] = cases
    if text_target:
        supported = [_integer(value, "supported_input_lengths") for value in _list(raw["supported_input_lengths"], "supported_input_lengths")]
        _unique(supported, "supported_input_lengths")
        if set(supported) != {case["input_tokens"] for case in cases}:
            raise WorkloadCoverageError("supported_input_lengths must exactly match declared case input lengths")
        excluded = []
        for entry in _list(raw["excluded_lengths"], "excluded_lengths", allow_empty=True):
            _object(entry, "excluded length", {"input_tokens", "reason", "evidence"})
            excluded.append({"input_tokens": _integer(entry["input_tokens"], "excluded input_tokens"),
                             "reason": _text(entry["reason"], "exclusion reason"),
                             "evidence": _text(entry["evidence"], "exclusion evidence")})
        excluded_lengths = [entry["input_tokens"] for entry in excluded]
        _unique(excluded_lengths, "excluded_lengths")
        if set(supported) & set(excluded_lengths):
            raise WorkloadCoverageError("supported and excluded lengths overlap")
        missing = set(STANDARD_INPUT_LENGTHS) - set(supported) - set(excluded_lengths)
        if missing:
            raise WorkloadCoverageError(f"standard input lengths have no case or exclusion: {sorted(missing)}")
        result["supported_input_lengths"] = supported
        result["excluded_lengths"] = excluded
    evaluation = [_text(value, "evaluation_case_ids") for value in _list(raw.get("evaluation_case_ids", ids), "evaluation_case_ids")]
    _unique(evaluation, "evaluation_case_ids")
    if not set(evaluation) <= set(ids):
        raise WorkloadCoverageError("evaluation_case_ids must be declared case ids")
    if set(evaluation) != set(ids) and (
        front_matter.get("integration_policy", "").strip().lower() != "archive_only"
        or front_matter.get("task_intent", "").strip().lower() == "final_qualification"
    ):
        raise WorkloadCoverageError("a coverage subset is screening only and requires archive_only; qualification requires every case")
    result["evaluation_case_ids"] = evaluation
    result["qualification_case_ids"] = ids
    return result
