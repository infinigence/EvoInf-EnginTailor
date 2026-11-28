"""``RESULT.md`` -> compact summary the supervisor turns into an event.

The worker writes ``RESULT.md`` at the top of its worktree.  We parse a small,
documented front-matter block (see ``templates/RESULT.schema.md``) and fall
back to scanning the markdown body for the usual markers when a field is
missing — a worker that only prints ``VERDICT: WIN`` and ``GATE PASS`` in prose
still collects sanely.

Deliberately dependency-free: no PyYAML.  Front-matter is a leading ``---``
fenced block of ``key: value`` lines.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_BOOL_TRUE = {"true", "yes", "1", "on"}
_BOOL_FALSE = {"false", "no", "0", "off"}
_VERDICTS = ("WIN", "ENABLE", "STOP", "FAIL", "UNKNOWN")
_TASK_DONE = re.compile(r"TASK-DONE\s+([A-Za-z0-9][A-Za-z0-9._-]*)\Z")


def _to_bool(v: str) -> bool | None:
    s = str(v).strip().lower()
    if s in _BOOL_TRUE:
        return True
    if s in _BOOL_FALSE:
        return False
    return None


def _to_float(v: Any) -> float | None:
    try:
        return float(str(v).strip().split()[0])
    except (ValueError, IndexError):
        return None


def _strip_inline_comment(value: str) -> str:
    """Strip a YAML-style comment without eating ``#`` inside quotes."""
    quote = ""
    escaped = False
    for index, character in enumerate(value):
        if escaped:
            escaped = False
            continue
        if character == "\\" and quote:
            escaped = True
            continue
        if quote:
            if character == quote:
                quote = ""
            continue
        if character in ("'", '"'):
            quote = character
            continue
        if character == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()
    return value.rstrip()


def parse_front_matter(text: str) -> dict[str, str]:
    """Return the leading scalar ``key: value`` front matter as a dict.

    This is deliberately not a general YAML parser. It supports the flat scalar
    contract used by TASK.md and RESULT.md, including quoted values and inline
    comments.
    """
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*(\n|$)", text, re.DOTALL)
    if not m:
        return {}
    fm: dict[str, str] = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, val = line.partition(":")
        val = _strip_inline_comment(val.strip())
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        fm[key.strip().lower()] = val
    return fm


def _infer_verdict(fm: dict[str, str], body: str) -> str:
    v = fm.get("verdict", "").upper().strip()
    if v in _VERDICTS:
        return v
    up = body.upper()
    m = re.search(r"VERDICT[:=]\s*(WIN|ENABLE|STOP|FAIL|MERGED-PARTIAL|MERGED)", up)
    if m:
        raw = m.group(1)
        if raw.startswith("MERGED"):
            return "WIN"
        return raw
    # Weak fallbacks from common phrasing.
    if "MERGED-PARTIAL" in up or "MERGE PARTIAL" in up:
        return "WIN"
    return "UNKNOWN"


def _infer_gate(fm: dict[str, str], body: str) -> str:
    """Resolve the worker-recorded gate outcome.

    Prefer the explicit top-level ``gate:`` key. When workers report dual-flag
    runs they often omit that key and write ``gate_flag_off`` / ``gate_flag_on``
    instead — treat those as the gate record so ENABLE merges are not archived
    over a front-matter near-miss while verify is green.
    """
    g = fm.get("gate", "").upper().strip()
    if g in ("PASS", "FAIL", "N/A", "NA"):
        return "n/a" if g in ("N/A", "NA") else g

    # Dual-flag / alias keys used by standalone-operator RESULT templates.
    alias_keys = (
        "gate_flag_on",
        "gate_flag_off",
        "gate_on",
        "gate_off",
    )
    alias_vals = [fm.get(k, "").upper().strip() for k in alias_keys if k in fm]
    if any(v == "FAIL" for v in alias_vals):
        return "FAIL"
    if any(v == "PASS" for v in alias_vals):
        return "PASS"

    up = body.upper()
    if "GATE PASS" in up:
        return "PASS"
    if "GATE FAIL" in up:
        return "FAIL"
    return "n/a"


def collect(result_path: str | Path) -> dict[str, Any]:
    """Parse a RESULT.md into a compact summary dict (event-shaped fields)."""
    p = Path(result_path)
    if not p.exists():
        return {"present": False}
    text = p.read_text(errors="replace")
    fm = parse_front_matter(text)
    # Body excludes the front-matter block so prose scans don't re-read it.
    body = re.sub(r"\A\s*---\s*\n.*?\n---\s*(\n|$)", "", text, flags=re.DOTALL)

    verdict = _infer_verdict(fm, body)
    gate = _infer_gate(fm, body)

    default_on = _to_bool(fm.get("default_on", "")) if "default_on" in fm else None
    win_bar_met = _to_bool(fm.get("win_bar_met", "")) if "win_bar_met" in fm else None
    strategic = _to_bool(fm.get("strategic_merge", "")) if "strategic_merge" in fm else None
    sla_target = _to_float(fm.get("sla_target")) if "sla_target" in fm else None

    regressions = fm.get("regressions", "").strip()
    # "none"/"no"/"" all mean no regression.
    has_regression = bool(regressions) and regressions.lower() not in (
        "none",
        "no",
        "n/a",
        "-",
    )

    metric_delta = None
    if fm.get("metric_name"):
        direction = fm.get("metric_direction", "lower").strip().lower()
        metric_delta = {
            "name": fm["metric_name"],
            "before": _to_float(fm.get("metric_before")),
            "after": _to_float(fm.get("metric_after")),
            "direction": direction,
        }

    summary = fm.get("summary", "").strip()
    if not summary:
        summary = _first_summary_line(body)

    # Completion is an exact final-line protocol, not a keyword scan. A stale
    # report can mention TASK-DONE in prose, and an inherited report can carry
    # another task's marker; expose the marker slug so the supervisor can bind
    # it to the dispatched task before verification or merge.
    final_line = next(
        (line.strip() for line in reversed(body.splitlines()) if line.strip()),
        "",
    )
    task_done_match = _TASK_DONE.fullmatch(final_line)
    task_done_slug = task_done_match.group(1) if task_done_match else None
    task_done = task_done_slug is not None
    direction_evidence = [
        value.strip()
        for value in fm.get("direction_evidence", "").replace(";", ",").split(",")
        if value.strip()
    ]

    return {
        "present": True,
        "slug": fm.get("slug", "").strip() or None,
        "verdict": verdict,
        "gate": gate,
        "default_on": default_on,
        "win_bar_met": win_bar_met,
        "strategic_merge": strategic,
        "sla_target": sla_target,
        "regressions": regressions or "none",
        "has_regression": has_regression,
        "metric_delta": metric_delta,
        "metric_level": fm.get("metric_level", "").upper().strip() or None,
        "cell": fm.get("cell", "").strip() or None,
        "gate_module": fm.get("gate_module", "").strip() or None,
        "precision": fm.get("precision", "bf16").lower().strip(),
        "fp8_baseline_attr": fm.get("fp8_baseline_attr", "").strip() or None,
        "direction_id": fm.get("direction_id", "").strip() or None,
        "direction_outcome": (
            fm.get("direction_outcome", "").upper().strip() or None
        ),
        "direction_reason_code": (
            fm.get("direction_reason_code", "").upper().strip() or None
        ),
        "direction_reason": fm.get("direction_reason", "").strip() or None,
        "direction_evidence": direction_evidence,
        "direction_reopen_trigger": (
            fm.get("direction_reopen_trigger", "").strip() or None
        ),
        "summary": summary,
        "task_done": task_done,
        "task_done_slug": task_done_slug,
        "front_matter": fm,
    }


def _first_summary_line(body: str) -> str:
    """Best-effort one-liner: first non-heading, non-empty prose line, capped."""
    for line in body.splitlines():
        s = line.strip().lstrip("#-* ").strip()
        if s and not s.startswith("|") and not s.startswith("```"):
            return s[:240]
    return ""
