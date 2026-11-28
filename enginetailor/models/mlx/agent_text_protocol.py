"""Fixed round32 quality scope and prospective perf8 decisions.

These CPU validators never run a model. Absolute task scores are descriptive;
they cannot replace numerical agreement or the recorded full-answer review.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics

TARGET_ID = "qwen3-06b-m4-bf16-text-agent32-v1"
GATE_MODULE = "enginetailor.models.mlx.gate_agent_text"
METRIC = "text_agent_perf8_geomean_complete_response_ms"
LIMIT = 17179869184
PHASE_CASE_COUNT = 212
ROUND_SELECTION = {
    "clarify": ("short", "natural"), "edit": ("short", "natural"),
    "extract": ("short", "natural"), "rewrite": ("short", "natural"),
    "tool_recovery": ("short", "natural"), "tool_select": ("short", "natural"),
    "synthesis": ("short", "natural"),
    "summary": ("2k", "middle"), "aggregate": ("2k", "front"), "conflict": ("2k", "end"),
    "memory": ("8k", "middle"), "temporal_abstention": ("8k", "front"), "untrusted_text": ("8k", "end"),
    "semantic_retrieval": ("32k", "middle"), "join": ("32k", "front"), "policy": ("32k", "end"),
}
COHORT32 = frozenset(f"{family}-{language}--{length}--{position}"
    for family, (length, position) in ROUND_SELECTION.items() for language in ("zh", "en"))
PERFORMANCE_IDS = tuple(
    f"{family}-{language}--{length}--{position}"
    for family, length, position in (("synthesis", "short", "natural"),
        ("summary", "2k", "middle"), ("memory", "8k", "middle"),
        ("semantic_retrieval", "32k", "middle"))
    for language in ("zh", "en")
)
PAIRS = ("AB", "BA", "AB", "BA", "AB", "BA")
PROTOCOL = {
    "schema": "enginetailor.text_agent_pair.v2",
    "target_id": TARGET_ID,
    "quality_scope": "round32: one fixed case per seed,16families x zh/en; independent frozen PyTorch/MPS BF16 trajectories and complete-answer review against the matching cases from frozen public212 originals",
    "round_selection": {family: {"length": length, "position": position}
                        for family, (length, position) in ROUND_SELECTION.items()},
    "round_order": "filter the immutable full212 manifest order by the fixed cohort; never select by observed results",
    "phase_scope": "public originals cover all212; separate candidate212 phase reports do not confer full212 per-round admission; optional phase numerical212 reports are separate from required numerical32",
    "numerical_acceptance": "overall, each language and each length>=98%; per-case agreement reported without a separate per-case threshold",
    "selections": {"behavioral_reference": "public", "numerical_reference": "PyTorch/MPS", "performance_base": "fusion", "candidate": "fusion"},
    "performance_ids": list(PERFORMANCE_IDS), "pairs": list(PAIRS),
    "primary": "native selected stream request start through complete text decode and final synchronization; excludes model load and tokenization",
    "generation": "greedy/no_think; pinned per-request output limit and EOS; fresh KV; BF16/fusion",
    "arm": "fresh process; all perf8 warmup requests in fixed order, then all perf8 measured requests in the same order",
    "aggregate": "equal-weight geometric mean of perf8 case complete-response latencies",
    "acceptance": "all six paired aggregate candidate/base ratios strictly below1; every case E2E and every length-stratum TTFT/TPOT median ratio<=1.03",
    "sign_test": "one-sided p=1/64 assumes independent exchangeable pair signs under the null; fixed counterbalanced order",
    "calibration": "all six A/A aggregate ratios in[1/1.03,1.03] and all guardrails; no gain claim",
    "independent": "supervisor repeats the same12arms and all guards against the same immutable pair",
    "resource_policy": "MLX active allocator peak<=16GiB and each observed same-snapshot active+cache<=16GiB at preparation/before/after; active/cache/peak require nonnegative integers; missing observations fail; full-lifetime reserved peak unknown; never add an active peak to a cache observation from another time",
    "memory_report_scope": "draw maxima summarize preparation and measured-request before/after snapshots; warmup snapshots are checked separately; full-lifetime reserved peak is unknown",
    "no_redraw": True, "effect_size_floor": None,
    "claim_scope": "performance only on fixed perf8, contained in round32; phasefull212 quality and timing reports are separate descriptive evidence",
}


def round_case_ids(manifest_ids):
    """Select the approved cohort in the original complete materialization order."""
    manifest_ids = list(manifest_ids)
    if len(manifest_ids) != PHASE_CASE_COUNT or len(set(manifest_ids)) != PHASE_CASE_COUNT:
        raise ValueError("round32 selection requires the complete unique ordered212 materialization")
    selected = [case_id for case_id in manifest_ids if case_id in COHORT32]
    if len(selected) != 32 or set(selected) != COHORT32 or not set(PERFORMANCE_IDS) <= set(selected):
        raise ValueError("materialization lacks the exact approved round32 cohort or perf8 cases")
    return selected


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("timing must be a finite positive number")
    return float(value)


def geomean(values):
    values = list(values)
    if not values:
        raise ValueError("cannot aggregate empty observations")
    return math.exp(statistics.mean(math.log(positive(value)) for value in values))


def numerical_decision(rows, expected_ids, *, corrupt=False):
    """Score the recorded selected stream against the SAME reference trajectory."""
    if ([r["id"] for r in rows] != list(expected_ids) or len(expected_ids) != 32
            or set(expected_ids) != COHORT32):
        raise ValueError("numerical evidence must cover the exact ordered round32 cohort")
    groups = {}
    cases = []
    for row in rows:
        reference, predictions = row["reference_token_ids"], row["token_ids"]
        if (row.get("error") or not reference or len(predictions) != len(reference)
                or any(type(t) is not int or t < 0 or t >= 151936 for t in reference + predictions)):
            raise ValueError("incomplete or invalid teacher-forced trajectory")
        if corrupt:
            predictions = [(token + 1) % 151936 for token in predictions]
        agree, total = sum(a == b for a, b in zip(reference, predictions)), len(reference)
        case = {"id": row["id"], "agree": agree, "total": total,
                "passed": agree / total >= .98}
        cases.append(case)
        seed, length, _position = row["id"].split("--")
        language = seed.rsplit("-", 1)[1]
        for group in ("all", "language:" + language, "length:" + length):
            prior = groups.setdefault(group, {"agree": 0, "total": 0})
            prior["agree"] += agree
            prior["total"] += total
    required = {"all", "language:zh", "language:en", "length:short", "length:2k", "length:8k", "length:32k"}
    if set(groups) != required:
        raise ValueError("numerical coverage omits a required language or length")
    for row in groups.values():
        row["passed"] = row["agree"] / row["total"] >= .98
    return {"cases": cases, "groups": groups,
            "passed": all(row["passed"] for row in groups.values()),
            "control_passed": not any(row["passed"] for row in groups.values())}


def decide_pairs(arms):
    """Decide exactly12 complete ordered arms; no trimming or optional stopping."""
    if len(arms) != 12:
        raise ValueError("paired draw requires exactly twelve complete arms")
    pair_ratios, scores = [], {"base": [], "candidate": []}
    case_ratios = {case: [] for case in PERFORMANCE_IDS}
    phase_ratios = {f"{phase}:{length}": [] for phase in ("ttft_ms", "tpot_ms")
                    for length in ("short", "2k", "8k", "32k")}
    pairs = []
    for pair_id, order in enumerate(PAIRS):
        selected = {}
        for position, letter in enumerate(order):
            arm = arms[2 * pair_id + position]
            role = "base" if letter == "A" else "candidate"
            if (arm.get("pair") != pair_id or arm.get("position") != position
                    or arm.get("role") != role or [row["id"] for row in arm["rows"]] != list(PERFORMANCE_IDS)):
                raise ValueError("arm order or fixed performance scope changed")
            rows = arm["rows"]
            for row in rows:
                peak = row["peak_memory_bytes"]
                observed_total = row.get("max_observed_active_plus_cache_bytes")
                if (type(peak) is not int or not 0 <= peak <= LIMIT
                        or type(observed_total) is not int or not 0 <= observed_total <= LIMIT or row.get("error")
                        or not row.get("token_ids") or row.get("finish_reason") not in {"eos", "length"}):
                    raise ValueError("performance arm has a failed/incomplete request or invalid resource observation")
                timing = row["timing"]
                positive(timing["e2e_ms"])
                positive(timing["ttft_ms"])
                visible = row["visible_tokens"]
                if type(visible) is not int or visible < 1:
                    raise ValueError("TTFT needs a visible output token")
                if visible < 2:
                    if timing["tpot_ms"] is not None:
                        raise ValueError("TPOT must be null below two visible tokens")
                else:
                    positive(timing["tpot_ms"])
            selected[role] = rows
        pair_scores = {role: geomean(row["timing"]["e2e_ms"] for row in rows)
                       for role, rows in selected.items()}
        ratio = pair_scores["candidate"] / pair_scores["base"]
        pair_ratios.append(ratio)
        for role, value in pair_scores.items():
            scores[role].append(value)
        for base, candidate in zip(selected["base"], selected["candidate"]):
            case_ratios[base["id"]].append(candidate["timing"]["e2e_ms"] / base["timing"]["e2e_ms"])
        for phase in ("ttft_ms", "tpot_ms"):
            for length in ("short", "2k", "8k", "32k"):
                values = []
                for base, candidate in zip(selected["base"], selected["candidate"]):
                    if base["id"].split("--")[1] != length:
                        continue
                    a, b = base["timing"][phase], candidate["timing"][phase]
                    if (a is None) != (b is None):
                        raise ValueError("paired output work has incompatible TPOT coverage")
                    if a is not None:
                        values.append(b / a)
                phase_ratios[f"{phase}:{length}"].append(geomean(values) if values else None)
        pairs.append({"pair": pair_id, "order": order, "scores_ms": pair_scores, "candidate_base_ratio": ratio})
    guards = {key: statistics.median(values) for key, values in case_ratios.items()}
    for key, values in phase_ratios.items():
        if all(value is None for value in values):
            guards[key] = None
        elif any(value is None for value in values):
            raise ValueError("TPOT coverage changed between pairs")
        else:
            guards[key] = statistics.median(values)
    guard_passed = all(value <= 1.03 for value in guards.values() if value is not None)
    primary = {role: geomean(values) for role, values in scores.items()}
    return {"protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
            "pairs": pairs, "pair_ratios": pair_ratios, "guard_ratios": guards,
            "guardrails_passed": guard_passed, "primary_values_ms": primary,
            "candidate_base_ratio": primary["candidate"] / primary["base"],
            "peak_memory_bytes": max(row["peak_memory_bytes"] for arm in arms for row in arm["rows"]),
            "max_observed_active_plus_cache_bytes": max(row["max_observed_active_plus_cache_bytes"]
                                                       for arm in arms for row in arm["rows"]),
            "full_lifetime_reserved_peak_bytes": None,
            "gain_passed": guard_passed and all(ratio < 1 for ratio in pair_ratios),
            "calibration_passed": guard_passed and all(1 / 1.03 <= ratio <= 1.03 for ratio in pair_ratios),
            "sign_test_one_sided_p": 1 / 64 if all(ratio < 1 for ratio in pair_ratios) else None}
