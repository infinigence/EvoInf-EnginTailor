"""Read-only, evidence-driven campaign advisory engine (CONTINUE / PIVOT / DIAGNOSE / STOP).

This module synthesizes deterministic campaign facts — budget consumption,
sliding-window marginal ROI, direction/memory coverage, and an optional
attainable headroom ledger — into a structured advisory brief for the owner
and manager.

Hard boundaries:
  * Strictly read-only: never mutates ``campaign_state.json``, never merges,
    never alters gates or thresholds, and never promotes a worker claim to
    acceptance.
  * Conservative under missing evidence: when hardware attribution or noise
    calibration is absent, it flags the blind spot (``DIAGNOSE``) instead of
    claiming saturation.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Any

from . import coverage, events, iteration
from . import state as _state

SCHEMA = "enginetailor.campaign.advisory.v1"

RECOMMENDATIONS = ("CONTINUE", "PIVOT", "DIAGNOSE", "STOP")


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _relative_gain_pct(metric_delta: dict[str, Any] | None) -> float | None:
    if not isinstance(metric_delta, dict):
        return None
    before = _safe_float(metric_delta.get("before"))
    after = _safe_float(metric_delta.get("after"))
    if before is None or after is None or before <= 0:
        return None
    direction = str(metric_delta.get("direction") or "lower").strip().lower()
    if direction == "higher":
        return ((after - before) / before) * 100.0
    return ((before - after) / before) * 100.0


def parse_headroom(path: Path) -> dict[str, Any]:
    """Normalize either a ``roofline`` headroom ledger or a ``headroom report --json`` export."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"headroom file {path} must contain a JSON object")

    schema = str(raw.get("schema") or "")
    if schema == "enginetailor.headroom.ledger.v1":
        ref = _safe_float(raw.get("reference_ms")) or 0.0
        floor = _safe_float(raw.get("physical_floor_ms"))
        kernel_ex = _safe_float(raw.get("kernel_excess_ms")) or 0.0
        idle_ms = _safe_float(raw.get("idle_overhead_ms")) or 0.0
        unattr_ms = _safe_float(raw.get("unattributed_ms")) or 0.0
        constraint_tax_pct = _safe_float(raw.get("constraint_tax_pct"))
        gpu_busy_pct = _safe_float(raw.get("gpu_busy_pct"))
        attainable_pct = (
            _safe_float(raw.get("attainable_pct"))
            if raw.get("attainable_pct") is not None
            else ((floor / ref * 100.0) if (floor is not None and ref > 0) else None)
        )
        recoverable_ms = max(0.0, kernel_ex) + max(0.0, idle_ms)
        recoverable_pct = (recoverable_ms / ref * 100.0) if ref > 0 else None
        unattr_pct = (abs(unattr_ms) / ref * 100.0) if ref > 0 else None
        return {
            "source_path": str(path),
            "source_schema": schema,
            "unit": str(raw.get("unit") or "step"),
            "reference_ms": ref,
            "physical_floor_ms": floor,
            "kernel_excess_ms": kernel_ex,
            "idle_overhead_ms": idle_ms,
            "unattributed_ms": unattr_ms,
            "unattributed_pct": round(unattr_pct, 2) if unattr_pct is not None else None,
            "attainable_pct": round(attainable_pct, 2) if attainable_pct is not None else None,
            "recoverable_pct": round(recoverable_pct, 2) if recoverable_pct is not None else None,
            "gpu_busy_pct": round(gpu_busy_pct, 2) if gpu_busy_pct is not None else None,
            "constraint_tax_pct": (
                round(constraint_tax_pct, 2) if constraint_tax_pct is not None else None
            ),
            "constraint_note": raw.get("constraint_note"),
            "has_floor_model": floor is not None and floor > 0,
            "top_levers": list(raw.get("top_levers") or [])[:5],
        }

    # Fallback: `python -m enginetailor headroom report --json` shape.
    wf = raw.get("waterfall")
    if isinstance(wf, dict) and isinstance(wf.get("rows"), list):
        ref = _safe_float(wf.get("reference_cycle_ms")) or 0.0
        by_bucket = {
            str(r.get("bucket")): (_safe_float(r.get("ms")) or 0.0)
            for r in wf["rows"]
            if isinstance(r, dict)
        }
        floor = by_bucket.get("floor")
        kernel_ex = by_bucket.get("gpu_above_floor", 0.0)
        idle_ms = sum(
            max(0.0, by_bucket.get(k, 0.0))
            for k in ("host_late", "submit_latency", "queued_stall", "unjoined", "idle_unclassified")
        )
        unattr_ms = by_bucket.get("residual", 0.0)
        gpu_busy_ms = by_bucket.get("gpu_busy")
        if gpu_busy_ms is None and floor is not None:
            gpu_busy_ms = floor + kernel_ex
        gpu_busy_pct = (gpu_busy_ms / ref * 100.0) if (gpu_busy_ms is not None and ref > 0) else None
        attainable_pct = (floor / ref * 100.0) if (floor is not None and ref > 0) else None
        recoverable_ms = max(0.0, kernel_ex) + max(0.0, idle_ms)
        recoverable_pct = (recoverable_ms / ref * 100.0) if ref > 0 else None
        unattr_pct = (abs(unattr_ms) / ref * 100.0) if ref > 0 else None
        levers = []
        raw_levers = raw.get("levers")
        if isinstance(raw_levers, list):
            for item in raw_levers[:5]:
                if isinstance(item, dict):
                    levers.append({
                        "name": str(item.get("name") or item.get("kind") or "lever"),
                        "share_pct": round((_safe_float(item.get("share")) or 0.0) * 100.0, 2),
                        "recoverable_ms": _safe_float(item.get("ms")),
                    })
        return {
            "source_path": str(path),
            "source_schema": "enginetailor.headroom.report",
            "unit": str((raw.get("work") or {}).get("unit") or "cycle"),
            "reference_ms": round(ref, 4),
            "physical_floor_ms": round(floor, 4) if floor is not None else None,
            "kernel_excess_ms": round(kernel_ex, 4),
            "idle_overhead_ms": round(idle_ms, 4),
            "unattributed_ms": round(unattr_ms, 4),
            "unattributed_pct": round(unattr_pct, 2) if unattr_pct is not None else None,
            "attainable_pct": round(attainable_pct, 2) if attainable_pct is not None else None,
            "recoverable_pct": round(recoverable_pct, 2) if recoverable_pct is not None else None,
            "gpu_busy_pct": round(gpu_busy_pct, 2) if gpu_busy_pct is not None else None,
            "constraint_tax_pct": None,
            "constraint_note": None,
            "has_floor_model": floor is not None and floor > 0,
            "top_levers": levers,
        }

    raise ValueError(
        f"unrecognized headroom JSON schema in {path} "
        "(expected enginetailor.headroom.ledger.v1 or enginetailor headroom report --json)"
    )


def _auto_discover_headroom(name: str) -> Path | None:
    cdir = _state.campaign_dir(name)
    for rel in (
        Path("evidence") / "headroom_ledger.json",
        Path("headroom_ledger.json"),
    ):
        cand = cdir / rel
        if cand.is_file():
            return cand
    return None


def _extract_task_outcomes(
    st: _state.CampaignState,
    all_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect ordered per-task terminal outcomes from canonical events + state."""
    by_slug: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for ev in all_events:
        slug = str(ev.get("slug") or "")
        if not slug or slug == "-":
            continue
        etype = str(ev.get("type") or "")
        if etype not in {"merged", "archived", "verify_pass", "verify_fail", "task_done", "worker_timeout"}:
            continue
        rec = by_slug.get(slug)
        if rec is None:
            task_meta = st.tasks.get(slug) or {}
            rec = {
                "slug": slug,
                "change_class": str(task_meta.get("change_class") or "candidate"),
                "verdict": "UNKNOWN",
                "merged": False,
                "archived": False,
                "verify_green": None,
                "gain_pct": None,
                "metric_name": None,
                "last_ts": ev.get("ts"),
            }
            by_slug[slug] = rec
            order.append(slug)
        rec["last_ts"] = ev.get("ts") or rec["last_ts"]
        verdict = str(ev.get("verdict") or "UNKNOWN")
        if verdict != "UNKNOWN":
            rec["verdict"] = verdict
        if etype == "verify_pass":
            rec["verify_green"] = True
        elif etype == "verify_fail":
            rec["verify_green"] = False
        elif etype == "merged":
            rec["merged"] = True
            rec["archived"] = True
        elif etype == "archived":
            rec["archived"] = True
        gain = _relative_gain_pct(ev.get("metric_delta"))
        if gain is not None:
            rec["gain_pct"] = round(gain, 3)
            rec["metric_name"] = str((ev.get("metric_delta") or {}).get("name") or "")

    # Only retain tasks that reached a terminal outcome or explicit verification/archive.
    outcomes = []
    for slug in order:
        rec = by_slug[slug]
        task_status = (st.tasks.get(slug) or {}).get("status")
        if (
            rec["merged"]
            or rec["archived"]
            or rec["verify_green"] is not None
            or task_status in _state.TERMINAL_STATES
        ):
            outcomes.append(rec)
    return outcomes


def summarize_forecast_calibration(name: str) -> dict[str, Any]:
    """Compare prospective experiment plans against attributed reviews (read-only, fail-safe)."""
    cdir = _state.campaign_dir(name)
    plans_dir = cdir / "planning" / "plans"
    reviews_dir = cdir / "planning" / "reviews"
    empty = {
        "paired_count": 0,
        "supported_count": 0,
        "falsified_count": 0,
        "inconclusive_count": 0,
        "mean_expected_pct": None,
        "mean_observed_pct": None,
        "mean_bias_pct": None,
        "over_optimistic_streak": 0,
    }
    if not plans_dir.is_dir() or not reviews_dir.is_dir():
        return empty

    plans: dict[str, dict[str, Any]] = {}
    for path in sorted(plans_dir.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            slug = str(doc.get("task_slug") or path.stem)
            plans[slug] = doc
        except (OSError, json.JSONDecodeError, TypeError):
            continue

    paired: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for path in sorted(reviews_dir.glob("*.json")):
        try:
            rev = json.loads(path.read_text(encoding="utf-8"))
            slug = str(rev.get("task_slug") or path.stem)
            plan = plans.get(slug)
            if plan is None:
                continue
            mtime = path.stat().st_mtime
            paired.append((mtime, plan, rev))
        except (OSError, json.JSONDecodeError, TypeError):
            continue

    if not paired:
        return empty

    paired.sort(key=lambda item: (item[0], str(item[2].get("task_slug") or "")))
    expected_vals: list[float] = []
    observed_vals: list[float] = []
    biases: list[float] = []
    supported = falsified = inconclusive = 0
    over_optimistic_flags: list[bool] = []

    for _, plan, rev in paired:
        exp = _safe_float(plan.get("expected_gain_percent"))
        obs = _safe_float(rev.get("observed_gain_percent"))
        conc = str(rev.get("conclusion") or "").strip().lower()
        if conc == "supported":
            supported += 1
        elif conc == "falsified":
            falsified += 1
        elif conc == "inconclusive":
            inconclusive += 1
        if exp is not None:
            expected_vals.append(exp)
        if obs is not None:
            observed_vals.append(obs)
        if exp is not None and obs is not None:
            biases.append(exp - obs)
        is_over_opt = bool(
            exp is not None
            and exp >= 2.0
            and (obs is None or obs <= 0.5 or conc in {"falsified", "inconclusive"})
        )
        over_optimistic_flags.append(is_over_opt)

    streak = 0
    for flag in reversed(over_optimistic_flags):
        if flag:
            streak += 1
        else:
            break

    return {
        "paired_count": len(paired),
        "supported_count": supported,
        "falsified_count": falsified,
        "inconclusive_count": inconclusive,
        "mean_expected_pct": round(statistics.mean(expected_vals), 2) if expected_vals else None,
        "mean_observed_pct": round(statistics.mean(observed_vals), 2) if observed_vals else None,
        "mean_bias_pct": round(statistics.mean(biases), 2) if biases else None,
        "over_optimistic_streak": streak,
    }


def analyze_campaign(
    name: str | coverage.Assessment,
    *,
    headroom_path: Path | None = None,
    noise_floor_pct: float | None = None,
    roi_floor_pct: float = 3.0,
    saturation_pct: float = 85.0,
    window: int = 5,
    now_utc: _dt.datetime | None = None,
) -> dict[str, Any]:
    """Produce a deterministic, read-only advisory report for campaign ``name``."""
    if window < 1:
        raise ValueError("window must be >= 1")
    if roi_floor_pct < 0:
        raise ValueError("roi_floor_pct must be >= 0")
    if not (0.0 < saturation_pct <= 100.0):
        raise ValueError("saturation_pct must be in (0, 100]")
    if noise_floor_pct is not None and noise_floor_pct < 0:
        raise ValueError("noise_floor_pct must be >= 0")

    if isinstance(name, coverage.Assessment):
        assessment = name
        name = assessment.state.name
    else:
        assessment = coverage.assess(_state.load(name))
    st = assessment.state
    cov = assessment.summary
    all_events = events.read_all(name)

    now = now_utc or _dt.datetime.now(_dt.timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    win_start, win_end = st.wall_window()
    total_wall_h = max(1e-6, (win_end - win_start).total_seconds() / 3600.0)
    elapsed_h = min(total_wall_h, max(0.0, (now - win_start).total_seconds() / 3600.0))
    remaining_h = max(0.0, (win_end - now).total_seconds() / 3600.0)
    wall_used_pct = min(100.0, (elapsed_h / total_wall_h) * 100.0)

    max_tasks = int(st.budget.get("max_tasks", 20))
    dispatched = int(st.counters.get("dispatched", 0))
    consecutive_stops = int(st.counters.get("consecutive_stops", 0))
    max_consecutive_stops = int(st.budget.get("max_consecutive_stops", 3))
    stop_cond = iteration.campaign_stop_condition(st, now_utc=now)

    outcomes = _extract_task_outcomes(st, all_events)
    candidate_outcomes = [o for o in outcomes if o["change_class"] != "measurement"]
    eval_outcomes = candidate_outcomes or outcomes
    recent = eval_outcomes[-window:]

    total_wins = sum(1 for o in eval_outcomes if o["verdict"] == "WIN" and o["merged"])
    total_enables = sum(1 for o in eval_outcomes if o["verdict"] == "ENABLE" and o["merged"])
    recent_positive = [o for o in recent if o["merged"] and o["verdict"] in {"WIN", "ENABLE"}]
    recent_gains = [o["gain_pct"] for o in recent if o["gain_pct"] is not None]
    recent_positive_gains = [o["gain_pct"] for o in recent_positive if o["gain_pct"] is not None]

    hit_rate = (len(recent_positive) / len(recent)) if recent else None
    recent_max_gain = max(recent_positive_gains) if recent_positive_gains else (
        max(recent_gains) if recent_gains else None
    )
    recent_median_gain = statistics.median(recent_gains) if recent_gains else None

    resolved_headroom = headroom_path or _auto_discover_headroom(name)
    headroom = parse_headroom(resolved_headroom) if resolved_headroom is not None else None
    forecast_cal = summarize_forecast_calibration(name)

    parked_or_blocked = sorted(
        did
        for did, rec in st.directions.items()
        if rec.get("status") in {"parked", "blocked"}
    )

    # --- Decision ladder (transparent, ordered, strictly advisory) ------------
    reasons: list[str] = []
    next_actions: list[str] = []
    suggested_skills: list[str] = []
    warnings: list[str] = []

    effective_bar = max(roi_floor_pct, (2.0 * noise_floor_pct) if noise_floor_pct is not None else 0.0)

    def _add_skill(skill: str) -> None:
        if skill not in suggested_skills:
            suggested_skills.append(skill)

    # Pre-check common diagnostic warnings
    if headroom is None:
        warnings.append(
            "No headroom ledger attached (--headroom); hardware saturation cannot be proven from events alone."
        )
    if noise_floor_pct is None:
        warnings.append(
            "No A/A noise floor (--noise-floor-pct) supplied; small gains (<2%) may be indistinguishable from host drift."
        )
    if forecast_cal["over_optimistic_streak"] >= 3:
        warnings.append(
            f"Forecast calibration alert: last {forecast_cal['over_optimistic_streak']} paired plan/reviews "
            f"predicted >=2.0% gain but realized <=0.5% or non-supported (mean bias={forecast_cal['mean_bias_pct']} pp)."
        )

    recommendation = "CONTINUE"
    confidence = "medium"

    if st.status == "escalated":
        recommendation = "DIAGNOSE"
        confidence = "high"
        reasons.append("Campaign is currently in 'escalated' status due to an integrity or infrastructure blocker.")
        next_actions.append("Inspect the latest escalated event and resolve the underlying infrastructure/guard blocker before resuming.")
        _add_skill("enginetailor-campaign-advisory")

    elif st.status in {"complete", "complete_with_skips", "done"}:
        recommendation = "STOP"
        confidence = "high"
        reasons.append(f"Campaign has already reached terminal scientific status '{st.status}'.")
        next_actions.append("Proceed to exact-tip final qualification / deliver-target if not yet published.")
        _add_skill("enginetailor-campaign-advisory")

    elif (
        headroom is not None
        and headroom["unattributed_pct"] is not None
        and headroom["unattributed_pct"] > 25.0
    ):
        recommendation = "DIAGNOSE"
        confidence = "high"
        reasons.append(
            f"Unattributed time in headroom ledger is {headroom['unattributed_pct']:.1f}% (>25%); "
            "cost attribution is incomplete."
        )
        next_actions.append(
            "Run a bounded diagnostic/profile capture to close the unattributed gap before dispatching further kernel edits."
        )
        _add_skill("enginetailor-attainable-roofline")
        _add_skill("enginetailor-profiling")

    elif (
        headroom is not None
        and not headroom["has_floor_model"]
        and headroom["gpu_busy_pct"] is not None
        and headroom["gpu_busy_pct"] >= 95.0
    ):
        recommendation = "DIAGNOSE"
        confidence = "high"
        reasons.append(
            f"GPU busy is {headroom['gpu_busy_pct']:.1f}% without a per-class attainable floor model; "
            "high GPU-busy alone can hide low bandwidth/ALU efficiency (false saturation)."
        )
        next_actions.append(
            "Calibrate a shape-aware / dispatch-aware attainable roofline and kernel-level counters (ncu or Metal ablation) before deciding to stop."
        )
        _add_skill("enginetailor-attainable-roofline")

    elif (
        forecast_cal["over_optimistic_streak"] >= 3
        and (headroom is None or consecutive_stops >= 2)
    ):
        recommendation = "DIAGNOSE"
        confidence = "high"
        reasons.append(
            f"Manager forecasts have been systematically over-optimistic for {forecast_cal['over_optimistic_streak']} "
            f"consecutive trials (mean_expected={forecast_cal['mean_expected_pct']}%, "
            f"mean_observed={forecast_cal['mean_observed_pct']}%)."
        )
        next_actions.append(
            "Pause speculative tuning and re-anchor cost attribution with a bounded profiling / attainable-roofline diagnostic before dispatching another optimization."
        )
        _add_skill("enginetailor-attainable-roofline")
        _add_skill("enginetailor-profiling")

    elif (
        headroom is None
        and (st.status == "replan_required" or consecutive_stops >= max(2, max_consecutive_stops - 1))
    ):
        recommendation = "DIAGNOSE"
        confidence = "medium"
        reasons.append(
            f"Campaign hit {consecutive_stops} consecutive stops (status={st.status}) with no attached headroom ledger."
        )
        next_actions.append(
            "Run a read-only attainable roofline / headroom capture first to prove whether actionable headroom remains before replanning."
        )
        _add_skill("enginetailor-attainable-roofline")
        _add_skill("enginetailor-campaign-advisory")

    elif (
        headroom is not None
        and headroom["constraint_tax_pct"] is not None
        and headroom["constraint_tax_pct"] >= 20.0
        and (
            (headroom["attainable_pct"] is not None and headroom["attainable_pct"] >= saturation_pct)
            or (
                len(recent) >= 3
                and len(recent_positive) == 0
                and consecutive_stops >= 2
            )
            or (headroom["recoverable_pct"] is not None and headroom["recoverable_pct"] <= effective_bar * 1.5)
        )
    ):
        recommendation = "PIVOT"
        confidence = "high"
        reasons.append(
            f"Current constraint is near its attainable ceiling "
            f"(attainable={headroom['attainable_pct']}%, recoverable={headroom['recoverable_pct']}%), "
            f"while declared constraint tax is {headroom['constraint_tax_pct']:.1f}% (>=20%)."
        )
        if headroom.get("constraint_note"):
            reasons.append(f"Constraint note: {headroom['constraint_note']}")
        next_actions.append(
            "Stop spending budget on minor tweaks under the current constraint; draft an Owner Constraint-Pivot Proposal "
            "(e.g. keep default bit-exact + add opt-in acceleration with human review pack, or relax BF16 -> quantized with Δppl gate, or enable MTP/sparse stage)."
        )
        if not cov["active_tasks"] and st.status in {"running", "replan_required"}:
            next_actions.append(
                f"Run exact-tip final qualification and close this stage cleanly via `python -m enginetailor campaign stop-early --name {name} --reason ... --evidence-path ...`."
            )
        _add_skill("enginetailor-campaign-advisory")

    elif assessment.ready_to_close:
        recommendation = "STOP"
        confidence = "high"
        reasons.append("All registered directions and snapshotted recipes are closed with no active tasks.")
        next_actions.append(
            f"Submit frontier synthesis and close scientifically via `python -m enginetailor campaign close-frontier --name {name} --summary ... --evidence-path ...`."
        )
        _add_skill("enginetailor-campaign-advisory")

    elif (
        headroom is not None
        and headroom["has_floor_model"]
        and (
            (headroom["attainable_pct"] is not None and headroom["attainable_pct"] >= saturation_pct)
            or (headroom["recoverable_pct"] is not None and headroom["recoverable_pct"] <= effective_bar)
        )
        and (
            len(recent) == 0
            or recent_max_gain is None
            or recent_max_gain < effective_bar
            or len(recent_positive) == 0
        )
    ):
        recommendation = "STOP"
        confidence = "high"
        reasons.append(
            f"Tip is near its attainable hardware floor "
            f"(attainable={headroom['attainable_pct']:.1f}% vs {saturation_pct:.0f}% bar, "
            f"recoverable={headroom['recoverable_pct']:.1f}% vs {effective_bar:.1f}% effective ROI bar)."
        )
        if recent:
            reasons.append(
                f"Last {len(recent)} tasks yielded {len(recent_positive)} merged positive outcome(s) "
                f"(max gain={recent_max_gain if recent_max_gain is not None else 'n/a'}%)."
            )
        next_actions.append(
            "Further optimization under the current contract has diminishing returns; run exact-tip final qualification, write the frontier synthesis, and end cleanly with `stop-early` or `close-frontier`."
        )
        _add_skill("enginetailor-campaign-advisory")

    elif (
        len(recent) >= min(3, window)
        and len(recent_positive) == 0
        and consecutive_stops >= max_consecutive_stops
        and (headroom is None or (headroom["recoverable_pct"] is not None and headroom["recoverable_pct"] <= effective_bar * 2.0))
    ):
        recommendation = "STOP"
        confidence = "medium"
        reasons.append(
            f"Diminishing returns detected: 0 merged wins/enables in the last {len(recent)} tasks "
            f"and consecutive_stops={consecutive_stops} (>= {max_consecutive_stops})."
        )
        next_actions.append(
            "Avoid burning remaining wall clock on speculative retries; either run an attainable-roofline check for a pivot or qualify the exact tip and invoke `stop-early`."
        )
        _add_skill("enginetailor-campaign-advisory")

    elif (
        st.status in {"running", "replan_required"}
        and not cov["active_tasks"]
        and (remaining_h <= 2.5 or dispatched >= max_tasks)
    ):
        recommendation = "STOP"
        confidence = "high"
        reasons.append(
            f"Remaining budget is too small for a new optimization+verification cycle "
            f"(wall_remaining={remaining_h:.2f}h, tasks_remaining={max(0, max_tasks - dispatched)})."
        )
        next_actions.append(
            f"Do not idle to the wall: run exact-tip final qualification now if budget permits, then execute `python -m enginetailor campaign stop-early --name {name} --reason ... --evidence-path ...`."
        )
        _add_skill("enginetailor-campaign-advisory")

    else:
        recommendation = "CONTINUE"
        confidence = "high" if headroom is not None else "medium"
        if headroom is not None and headroom["recoverable_pct"] is not None:
            reasons.append(
                f"Actionable headroom remains: {headroom['recoverable_pct']:.1f}% recoverable "
                f"(kernel_excess={headroom['kernel_excess_ms']:.2f}ms, idle={headroom['idle_overhead_ms']:.2f}ms "
                f"out of {headroom['reference_ms']:.2f}ms)."
            )
            if headroom["idle_overhead_ms"] > headroom["kernel_excess_ms"] and headroom["idle_overhead_ms"] > 0:
                next_actions.append(
                    "Idle/host overhead exceeds kernel excess: prioritize host scheduling, graph/compile scope, or pipeline overlap before custom leaf kernels."
                )
                _add_skill("enginetailor-launch-graph")
            else:
                next_actions.append(
                    "Kernel time above floor dominates: target the top roofline-bearing op class with a bounded single-lever experiment."
                )
                _add_skill("enginetailor-hillclimb")
        else:
            reasons.append(
                f"Budget and open directions remain (unresolved_directions={len(cov['directions_unresolved'])}, "
                f"wall_remaining={remaining_h:.2f}h, tasks_remaining={max(0, max_tasks - dispatched)})."
            )
            next_actions.append(
                "Continue bounded optimization on the highest-headroom ready direction; attach a measured headroom ledger (--headroom) at the next milestone to sharpen stop/pivot detection."
            )
            _add_skill("enginetailor-hillclimb")
            _add_skill("enginetailor-attainable-roofline")

        if st.status == "stopped_incomplete":
            next_actions.append(
                "Note: current stage is already `stopped_incomplete`; continuing requires an owner-authorized continuation stage (`cli continue`)."
            )
            _add_skill("enginetailor-campaign-advisory")

    return {
        "schema": SCHEMA,
        "campaign": st.name,
        "status": st.status,
        "recommendation": recommendation,
        "confidence": confidence,
        "thresholds": {
            "roi_floor_pct": roi_floor_pct,
            "noise_floor_pct": noise_floor_pct,
            "effective_bar_pct": round(effective_bar, 2),
            "saturation_pct": saturation_pct,
            "window": window,
        },
        "budget": {
            "wall_total_h": round(total_wall_h, 2),
            "wall_elapsed_h": round(elapsed_h, 2),
            "wall_remaining_h": round(remaining_h, 2),
            "wall_used_pct": round(wall_used_pct, 1),
            "tasks_dispatched": dispatched,
            "tasks_max": max_tasks,
            "tasks_remaining": max(0, max_tasks - dispatched),
            "consecutive_stops": consecutive_stops,
            "max_consecutive_stops": max_consecutive_stops,
            "pending_stop_condition": stop_cond,
        },
        "roi": {
            "total_evaluated_tasks": len(eval_outcomes),
            "total_merged_wins": total_wins,
            "total_merged_enables": total_enables,
            "window_size": len(recent),
            "recent_positive_count": len(recent_positive),
            "recent_hit_rate": round(hit_rate, 3) if hit_rate is not None else None,
            "recent_max_gain_pct": round(recent_max_gain, 3) if recent_max_gain is not None else None,
            "recent_median_gain_pct": round(recent_median_gain, 3) if recent_median_gain is not None else None,
            "recent_tasks": recent,
        },
        "coverage": {
            "directions_closed": cov["directions_closed"],
            "directions_total": cov["directions_total"],
            "directions_unresolved_count": len(cov["directions_unresolved"]),
            "parked_or_blocked": parked_or_blocked,
            "memory_closed": cov["memory_closed"],
            "memory_total": cov["memory_total"],
            "memory_unresolved_count": len(cov["memory_unresolved"]),
            "active_tasks": cov["active_tasks"],
            "frontier_closed": cov["frontier_closed"],
            "completion_blocker_count": len(assessment.blockers),
        },
        "headroom": headroom,
        "forecast_calibration": forecast_cal,
        "reasons": reasons,
        "next_actions": next_actions,
        "suggested_skills": suggested_skills,
        "warnings": warnings,
    }


def render_markdown(report: dict[str, Any], *, lang: str = "zh") -> str:
    """Render a compact, decision-ready Markdown brief for the user/owner."""
    rec = report["recommendation"]
    badge = {"CONTINUE": "🟢 CONTINUE", "PIVOT": "🟡 PIVOT", "DIAGNOSE": "🟠 DIAGNOSE", "STOP": "🔴 STOP"}.get(
        rec, rec
    )
    b = report["budget"]
    r = report["roi"]
    c = report["coverage"]
    h = report["headroom"]

    zh = lang.lower().startswith("zh")
    lines: list[str] = []
    if zh:
        lines.append(f"# Campaign 主动优化建议：{report['campaign']}")
        lines.append("")
        lines.append(f"- **建议动作**：**{badge}**（置信度：`{report['confidence']}`，当前状态：`{report['status']}`）")
        lines.append(
            f"- **预算进度**：已用时间 `{b['wall_elapsed_h']:.2f}h / {b['wall_total_h']:.2f}h`（剩余 `{b['wall_remaining_h']:.2f}h`），"
            f"任务 `{b['tasks_dispatched']} / {b['tasks_max']}`，连续 STOP `{b['consecutive_stops']} / {b['max_consecutive_stops']}`"
        )
        hit_str = f"{r['recent_hit_rate'] * 100:.0f}%" if r["recent_hit_rate"] is not None else "n/a"
        max_g = f"{r['recent_max_gain_pct']:.2f}%" if r["recent_max_gain_pct"] is not None else "n/a"
        lines.append(
            f"- **近期边际收益（近 {r['window_size']} 轮）**：合入正向 `{r['recent_positive_count']}/{r['window_size']}`（命中率 `{hit_str}`），"
            f"最大记录增益 `{max_g}`（累计合入 WIN={r['total_merged_wins']} / ENABLE={r['total_merged_enables']}）"
        )
        lines.append(
            f"- **覆盖率**：Directions `{c['directions_closed']}/{c['directions_total']}`（未闭环 `{c['directions_unresolved_count']}`），"
            f"Recipes `{c['memory_closed']}/{c['memory_total']}`，运行中任务 `{len(c['active_tasks'])}`"
        )
    else:
        lines.append(f"# Campaign Advisory Brief: {report['campaign']}")
        lines.append("")
        lines.append(f"- **Recommendation**: **{badge}** (confidence: `{report['confidence']}`, status: `{report['status']}`)")
        lines.append(
            f"- **Budget**: wall `{b['wall_elapsed_h']:.2f}h / {b['wall_total_h']:.2f}h` (`{b['wall_remaining_h']:.2f}h` left), "
            f"tasks `{b['tasks_dispatched']} / {b['tasks_max']}`, consecutive stops `{b['consecutive_stops']} / {b['max_consecutive_stops']}`"
        )
        hit_str = f"{r['recent_hit_rate'] * 100:.0f}%" if r["recent_hit_rate"] is not None else "n/a"
        max_g = f"{r['recent_max_gain_pct']:.2f}%" if r["recent_max_gain_pct"] is not None else "n/a"
        lines.append(
            f"- **Recent ROI (last {r['window_size']} tasks)**: merged positive `{r['recent_positive_count']}/{r['window_size']}` (`{hit_str}`), "
            f"max recorded gain `{max_g}` (total merged WIN={r['total_merged_wins']} / ENABLE={r['total_merged_enables']})"
        )
        lines.append(
            f"- **Coverage**: directions `{c['directions_closed']}/{c['directions_total']}` ({c['directions_unresolved_count']} open), "
            f"recipes `{c['memory_closed']}/{c['memory_total']}`, active tasks `{len(c['active_tasks'])}`"
        )

    if h is not None:
        lines.append("")
        lines.append("## 硬件可达余量分解" if zh else "## Attainable Headroom Breakdown")
        lines.append("")
        lines.append(
            f"| reference ({h['unit']}) | physical floor | attainable % | kernel excess | idle overhead | unattributed | constraint tax |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        floor_s = f"{h['physical_floor_ms']:.2f} ms" if h["physical_floor_ms"] is not None else "—"
        att_s = f"{h['attainable_pct']:.1f}%" if h["attainable_pct"] is not None else "—"
        ctax_s = f"{h['constraint_tax_pct']:.1f}%" if h["constraint_tax_pct"] is not None else "—"
        lines.append(
            f"| {h['reference_ms']:.2f} ms | {floor_s} | {att_s} | "
            f"{h['kernel_excess_ms']:.2f} ms | {h['idle_overhead_ms']:.2f} ms | "
            f"{h['unattributed_ms']:.2f} ms | {ctax_s} |"
        )
        if h["top_levers"]:
            lines.append("")
            lines.append("**Top Levers:**")
            for lv in h["top_levers"]:
                rec_ms = lv.get("recoverable_ms")
                rec_str = f"{rec_ms:.2f} ms" if rec_ms is not None else "—"
                lines.append(f"- `{lv.get('name')}`: share `{lv.get('share_pct', '—')}%`, recoverable `{rec_str}`")

    lines.append("")
    lines.append("## 判断依据" if zh else "## Reasons")
    for item in report["reasons"]:
        lines.append(f"- {item}")

    lines.append("")
    lines.append("## 建议下一步动作" if zh else "## Recommended Next Actions")
    for item in report["next_actions"]:
        lines.append(f"- {item}")

    if report["suggested_skills"]:
        lines.append("")
        label = "## 推荐查阅的 Skills" if zh else "## Relevant Skills"
        lines.append(label)
        lines.append("- " + ", ".join(f"`{s}`" for s in report["suggested_skills"]))

    if report["warnings"]:
        lines.append("")
        lines.append("## 观测提醒" if zh else "## Caveats")
        for w in report["warnings"]:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def compact_summary(
    name: str | coverage.Assessment,
    *,
    now_utc: _dt.datetime | None = None,
) -> dict[str, Any]:
    """Fail-safe compact advisory snippet for ``status --manager-json``."""
    try:
        report = analyze_campaign(name, now_utc=now_utc)
        name = report["campaign"]
        h = report.get("headroom") or {}
        cal = report.get("forecast_calibration") or {}
        cdir = _state.campaign_dir(name)
        advisory_md = cdir / "ADVISORY.md"
        return {
            "recommendation": report["recommendation"],
            "confidence": report["confidence"],
            "attainable_pct": h.get("attainable_pct"),
            "recoverable_pct": h.get("recoverable_pct"),
            "recent_hit_rate": report["roi"]["recent_hit_rate"],
            "over_optimistic_streak": cal.get("over_optimistic_streak", 0),
            "top_reason": report["reasons"][0] if report["reasons"] else "",
            "advisory_file": (
                f"campaigns/{name}/ADVISORY.md" if advisory_md.is_file() else None
            ),
        }
    except Exception as exc:  # advisory must never break status or control loops
        return {"recommendation": "UNKNOWN", "error": str(exc)[:200]}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_advisory_brief(
    name: str,
    *,
    trigger: str,
    lang: str = "zh",
    now_utc: _dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Best-effort write ``campaigns/<name>/ADVISORY.md`` and ``advisory.json``."""
    try:
        report = analyze_campaign(name, now_utc=now_utc)
        report["trigger"] = trigger
        cdir = _state.campaign_dir(name)
        md_path = cdir / "ADVISORY.md"
        json_path = cdir / "advisory.json"
        _atomic_write_text(md_path, render_markdown(report, lang=lang))
        _atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return report
    except Exception:
        return None
