#!/usr/bin/env python3
"""Append-only progress ledger for enginetailor vs production anchors.

    python3 scripts/progress_record.py append --file docs/progress.jsonl <<'JSON'
    { ... one run object ... }
    JSON

    python3 scripts/progress_record.py render \
        --jsonl docs/progress.jsonl --out docs/PROGRESS.md

    python3 scripts/progress_record.py parse-gate < gate.log
    python3 scripts/progress_record.py parse-sglang < sglang.log
    python3 scripts/progress_record.py parse-vllm < vllm.log
    python3 scripts/progress_record.py parse-matrix < matrix.log
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = REPO / "docs" / "progress.jsonl"
DEFAULT_MD = REPO / "docs" / "PROGRESS.md"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


def cmd_append(args: argparse.Namespace) -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        print("progress_record.append: empty stdin", file=sys.stderr)
        return 1
    obj = json.loads(raw)
    obj.setdefault("ts", _now())
    # Persist analytical MFU / Effective-BW estimates on every row so the
    # ledger stays self-describing outside the WebUI.
    try:
        from enginetailor.perf_metrics import enrich_run
    except ImportError:
        # Allow running as a script without package install by adding repo root.
        import sys as _sys
        from pathlib import Path as _Path
        _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
        from enginetailor.perf_metrics import enrich_run
    obj = enrich_run(obj)
    path = Path(args.file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"appended -> {path}")
    return 0


def parse_gate(text: str) -> dict[str, Any]:
    """Extract gate verdict + decode ms/tok from enginetailor.models.qwen3.gate stdout."""
    out: dict[str, Any] = {"stack": "enginetailor"}
    m = re.search(
        r"graph decode\s+([0-9.]+)\s+ms/tok.*?([0-9.]+)\s+tok/s",
        text,
        re.S,
    )
    if m:
        out["ms_tok"] = float(m.group(1))
        out["tok_s"] = float(m.group(2))
    m = re.search(r"top-1 agreement\s+(\d+)/(\d+)\s+=\s+([0-9.]+)%", text)
    if m:
        out["top1_agree"] = int(m.group(1))
        out["top1_total"] = int(m.group(2))
        out["top1"] = float(m.group(3)) / 100.0
    if "GATE PASS" in text:
        out["gate"] = "PASS"
    elif "GATE FAIL" in text:
        out["gate"] = "FAIL"
    else:
        out["gate"] = "UNKNOWN"
    m = re.search(r"gpu\s+(.+?)\s+(\d+)\s+GiB\s+(sm_\d+)", text)
    if m:
        out["gpu"] = m.group(1).strip()
        out["gpu_gib"] = int(m.group(2))
        out["sm"] = m.group(3)
    m = re.search(r"torch\s+(\S+)", text)
    if m:
        out["torch"] = m.group(1)
    return out


def parse_sglang(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"stack": "sglang", "gate": "n/a"}
    # Prefer the Benchmark block's Decode median (after Warmup).
    blocks = text.split("Benchmark ...")
    body = blocks[-1] if len(blocks) > 1 else text
    m = re.search(
        r"Decode\.\s+median latency:\s+([0-9.]+)\s+s,\s+median throughput:\s+([0-9.]+)\s+token/s",
        body,
    )
    if m:
        out["ms_tok"] = float(m.group(1)) * 1e3
        out["tok_s"] = float(m.group(2))
    m = re.search(r"sglang\s+(\d+\.\d+\.\d+)", text)
    if m:
        out["version"] = m.group(1)
    return out


def parse_vllm(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"stack": "vllm", "gate": "n/a"}
    m = re.search(
        r"vLLM:\s+([0-9.]+)\s+ms/tok\s+\(([0-9.]+)\s+tok/s\)\s+over\s+(\d+)\s+tokens",
        text,
    )
    if m:
        out["ms_tok"] = float(m.group(1))
        out["tok_s"] = float(m.group(2))
        out["n_tokens"] = int(m.group(3))
    m = re.search(r"### vLLM\s+(\S+)|vllm\s+(\d+\.\d+\.\d+)", text, re.I)
    if m:
        out["version"] = m.group(1) or m.group(2)
    return out


def parse_matrix(text: str) -> list[dict[str, Any]]:
    """Extract RESULT_JSON lines or enginetailor.models.qwen3.bench_matrix JSON rows."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("RESULT_JSON "):
            rows.append(json.loads(line.removeprefix("RESULT_JSON ")))
            continue
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
            rows.extend(obj["rows"])
    if rows:
        return rows

    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
            return obj["rows"]
    return []


def cmd_parse(args: argparse.Namespace) -> int:
    text = sys.stdin.read()
    fn = {"gate": parse_gate, "sglang": parse_sglang, "vllm": parse_vllm, "matrix": parse_matrix}[args.kind]
    print(json.dumps(fn(text), ensure_ascii=False))
    return 0


def _fmt_ms(row: dict[str, Any]) -> str:
    if "ms_tok" not in row:
        return "—"
    return f"{row['ms_tok']:.2f}"


def _fmt_vs(row: dict[str, Any], anchor_ms: float | None) -> str:
    if anchor_ms is None or "ms_tok" not in row or row["ms_tok"] <= 0:
        return "—"
    return f"{row['ms_tok'] / anchor_ms:.2f}×"


def _shape_key(row: dict[str, Any]) -> tuple[int, int, int, str]:
    return (
        int(row.get("batch", 1)),
        int(row.get("input_len", row.get("anchor_in", 0))),
        int(row.get("output_len", row.get("anchor_out", 0))),
        str(row.get("metric", "decode_ms_step")),
    )


def _shape_label(row: dict[str, Any]) -> str:
    metric = row.get("metric", "decode")
    b, i, o, _ = _shape_key(row)
    if metric == "prefill_ms":
        return f"prefill B={b} in={i}"
    return f"decode B={b} in={i} out={o}"


def _fmt_metric(row: dict[str, Any]) -> str:
    if row.get("status"):
        return str(row["status"])
    if row.get("metric") == "prefill_ms":
        return f"{row['ms']:.2f} ms" if "ms" in row else "—"
    if "ms_step" in row:
        return f"{row['ms_step']:.2f} ms/step"
    return f"{row['ms_tok']:.2f} ms/tok" if "ms_tok" in row else "—"


def _metric_value(row: dict[str, Any]) -> float | None:
    if row.get("metric") == "prefill_ms":
        value = row.get("ms")
    elif "ms_step" in row:
        value = row.get("ms_step")
    else:
        value = row.get("ms_tok")
    return float(value) if isinstance(value, (int, float)) else None


def _is_matrix_row(row: dict[str, Any]) -> bool:
    return "input_len" in row or "ms_step" in row or row.get("metric") == "prefill_ms"


def _short_ts(run: dict[str, Any]) -> str:
    ts = str(run.get("ts") or "?")
    if re.match(r"^\d{8}T\d{6}Z$", ts):
        return f"{ts[:8]} {ts[9:13]}Z"
    return ts[:10]


def _row_note(text: Any) -> str:
    return str(text or "").replace("|", "/")


def _shape_sort_key(label: str) -> tuple[int, int, int, str]:
    m = re.search(r"B=(\d+) in=(\d+)(?: out=(\d+))?", label)
    if not m:
        return (999999, 999999, 999999, label)
    metric_order = 0 if label.startswith("prefill") else 1
    return (int(m.group(2)), metric_order, int(m.group(1)), m.group(3) or "0")


def _latest_matrix_by_shape(runs: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    latest: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        for row in run.get("rows", []):
            if not _is_matrix_row(row) or row.get("status") or _metric_value(row) is None:
                continue
            shape = _shape_label(row)
            stack = str(row.get("stack", "?"))
            config = str(row.get("config", "default"))
            key = stack if stack != "enginetailor" else f"enginetailor:{config}"
            enriched = dict(row)
            enriched["_ts"] = run.get("ts", "?")
            enriched["_git"] = run.get("git", "?")
            latest.setdefault(shape, {})[key] = enriched
    return latest


def _coverage_status(cells: dict[str, dict[str, Any]]) -> str:
    has_enginetailor = any(key.startswith("enginetailor:") for key in cells)
    has_sglang = "sglang" in cells
    has_vllm = "vllm" in cells
    if has_enginetailor and has_sglang and has_vllm:
        return "covered"
    missing = []
    if not has_enginetailor:
        missing.append("enginetailor")
    if not has_sglang:
        missing.append("SGLang")
    if not has_vllm:
        missing.append("vLLM")
    return "missing " + "/".join(missing)


def render_markdown(runs: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# PROGRESS — enginetailor vs production anchors")
    lines.append("")
    lines.append(
        "Append-only optimization ladder. Every enginetailor update that claims a"
    )
    lines.append(
        "latency win should re-run `scripts/bench_progress.sh` and land a new row"
    )
    lines.append(
        "in [`progress.jsonl`](progress.jsonl). This file is regenerated from that"
    )
    lines.append("ledger — do not hand-edit the tables.")
    lines.append("")
    lines.append("## How to re-measure")
    lines.append("")
    lines.append("```bash")
    lines.append("conda activate enginetailor")
    lines.append("# full ladder (enginetailor configs + SGLang + vLLM):")
    lines.append("scripts/bench_progress.sh")
    lines.append("# after a kernel-only change (skip external anchors):")
    lines.append("scripts/bench_progress.sh --enginetailor-only")
    lines.append("# refresh production anchors only:")
    lines.append("scripts/bench_progress.sh --anchors-only")
    lines.append("# multi-shape matrix (enginetailor + anchors):")
    lines.append("scripts/bench_progress.sh --matrix")
    lines.append("# quick execution check:")
    lines.append("ENGINETAILOR_PROGRESS_BATCHES=1 ENGINETAILOR_PROGRESS_SHAPES=64:4 ENGINETAILOR_PREFILL_LENS=64 \\")
    lines.append("  ENGINETAILOR_PROGRESS_REPEATS=1 ENGINETAILOR_PROGRESS_WARMUP=1 \\")
    lines.append("  ENGINETAILOR_SGLANG_EXTRA_ARGS='--cuda-graph-bs-decode 1 --cuda-graph-bs-prefill 64' \\")
    lines.append("  scripts/bench_progress.sh --matrix --dry-run")
    lines.append("```")
    lines.append("")
    lines.append("Shape (default): Qwen3-4B, batch=1, gate `@128` for enginetailor,")
    lines.append("external anchors `input=64 / output=256`, bf16, same GPU.")
    lines.append("Matrix mode adds explicit per-row `batch/input_len/output_len` metadata.")
    lines.append("")
    lines.append("## Latest snapshot")
    lines.append("")

    if not runs:
        lines.append("_No runs recorded yet._")
        lines.append("")
        return "\n".join(lines) + "\n"

    latest = runs[-1]
    lines.append(
        f"**{latest.get('ts', '?')}** · git `{latest.get('git', '?')}` · "
        f"`{latest.get('hw', '?')}` · model `{latest.get('model', '?')}`"
    )
    if latest.get("note"):
        lines.append("")
        lines.append(f"Note: {latest['note']}")
    lines.append("")

    matrix_rows = [r for r in latest.get("rows", []) if _is_matrix_row(r)]
    if matrix_rows:
        lines.append("| shape | stack | config | metric | tok/s | gate | version |")
        lines.append("|---|---|---|---:|---:|---|---|")
        for r in sorted(matrix_rows, key=_shape_key):
            lines.append(
                "| {shape} | {stack} | {cfg} | {metric} | {tok} | {gate} | {ver} |".format(
                    shape=_shape_label(r),
                    stack=r.get("stack", "?"),
                    cfg=r.get("config", "default"),
                    metric=_fmt_metric(r),
                    tok=f"{r['tok_s']:.1f}" if "tok_s" in r else "—",
                    gate=r.get("gate", "—"),
                    ver=r.get("version", r.get("torch", "—")),
                )
            )
        lines.append("")
    else:
        # Pick best (lowest) external ms as the comparison anchor for the snapshot.
        anchor_ms = None
        for r in latest.get("rows", []):
            if r.get("stack") in ("sglang", "vllm") and "ms_tok" in r:
                anchor_ms = r["ms_tok"] if anchor_ms is None else min(anchor_ms, r["ms_tok"])

        lines.append("| stack | config | ms/tok | tok/s | vs best anchor | gate | version |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for r in latest.get("rows", []):
            lines.append(
                "| {stack} | {cfg} | {ms} | {tok} | {vs} | {gate} | {ver} |".format(
                    stack=r.get("stack", "?"),
                    cfg=r.get("config", "default"),
                    ms=_fmt_ms(r),
                    tok=f"{r['tok_s']:.1f}" if "tok_s" in r else "—",
                    vs=_fmt_vs(r, anchor_ms),
                    gate=r.get("gate", "—"),
                    ver=r.get("version", r.get("torch", "—")),
                )
            )
        lines.append("")

    lines.append("## History (all runs)")
    lines.append("")
    lines.append(
        "| date | git | enginetailor sdpa | enginetailor fi_norm | enginetailor fi_both | vLLM | SGLang | note |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")

    def _pick(rows: list[dict[str, Any]], stack: str, config: str | None = None) -> str:
        for r in rows:
            if r.get("stack") != stack:
                continue
            if config is not None and r.get("config") != config:
                continue
            if "ms_tok" in r:
                return f"{r['ms_tok']:.2f}"
        return "—"

    for run in reversed(runs):
        rows = run.get("rows", [])
        date = _short_ts(run)
        shape = run.get("shape", {})
        shape_note = "matrix" if shape.get("matrix") else "single"
        lines.append(
            "| {date} | `{git}` | {sdpa} | {fin} | {fib} | {vllm} | {sgl} | {note} ({shape}) |".format(
                date=date,
                git=(run.get("git") or "?")[:8],
                sdpa=_pick(rows, "enginetailor", "sdpa"),
                fin=_pick(rows, "enginetailor", "fi_norm"),
                fib=_pick(rows, "enginetailor", "fi_both"),
                vllm=_pick(rows, "vllm"),
                sgl=_pick(rows, "sglang"),
                note=_row_note(run.get("note")),
                shape=shape_note,
            )
        )
    lines.append("")
    matrix_runs = [run for run in runs if any(_is_matrix_row(r) for r in run.get("rows", []))]
    if matrix_runs:
        current = _latest_matrix_by_shape(runs)
        if current:
            lines.append("## Current shape coverage")
            lines.append("")
            lines.append(
                "Latest successful row per shape/stack. Decode is ms/step; prefill is total TTFT/prefill ms."
            )
            lines.append("")
            lines.append("| shape | enginetailor | SGLang | vLLM | best | status |")
            lines.append("|---|---:|---:|---:|---|---|")
            for shape in sorted(current, key=_shape_sort_key):
                cells = current[shape]
                enginetailor_rows = {k: v for k, v in cells.items() if k.startswith("enginetailor:")}
                enginetailor_key = min(enginetailor_rows, key=lambda k: _metric_value(enginetailor_rows[k]) or float("inf")) if enginetailor_rows else None
                candidates = {
                    "enginetailor": enginetailor_rows[enginetailor_key] if enginetailor_key else None,
                    "SGLang": cells.get("sglang"),
                    "vLLM": cells.get("vllm"),
                }
                measured = {name: row for name, row in candidates.items() if row is not None}
                best = min(measured, key=lambda name: _metric_value(measured[name]) or float("inf")) if measured else "—"
                lines.append(
                    "| {shape} | {enginetailor} | {sgl} | {vllm} | {best} | {status} |".format(
                        shape=shape,
                        enginetailor=_fmt_metric(candidates["enginetailor"]) if candidates["enginetailor"] else "—",
                        sgl=_fmt_metric(candidates["SGLang"]) if candidates["SGLang"] else "—",
                        vllm=_fmt_metric(candidates["vLLM"]) if candidates["vLLM"] else "—",
                        best=best,
                        status=_coverage_status(cells),
                    )
                )
            lines.append("")

        lines.append("## Matrix history (all shape rows)")
        lines.append("")
        lines.append(
            "This table is the stable shape-by-shape ledger for optimization progress. "
            "Rows are append-only through `docs/progress.jsonl`; `gate=not-run` means "
            "the timing harness did not itself run the acceptance gate for that row."
        )
        lines.append("")
        lines.append("| date | git | note | shape | stack | config | metric | tok/s | gate | version |")
        lines.append("|---|---|---|---|---|---|---:|---:|---|---|")
        for run in reversed(matrix_runs):
            rows = [r for r in run.get("rows", []) if _is_matrix_row(r)]
            for r in sorted(rows, key=_shape_key):
                lines.append(
                    "| {date} | `{git}` | {note} | {shape} | {stack} | {cfg} | {metric} | {tok} | {gate} | {ver} |".format(
                        date=_short_ts(run),
                        git=(run.get("git") or "?")[:8],
                        note=_row_note(run.get("note")),
                        shape=_shape_label(r),
                        stack=r.get("stack", "?"),
                        cfg=r.get("config", "default"),
                        metric=_fmt_metric(r),
                        tok=f"{r['tok_s']:.1f}" if "tok_s" in r else "—",
                        gate=r.get("gate", "—"),
                        ver=r.get("version", r.get("torch", "—")),
                    )
                )
        lines.append("")
    lines.append("## Checklist (after each enginetailor update)")
    lines.append("")
    lines.append("- [ ] `python -m enginetailor.models.qwen3.gate 128` PASS on the candidate config")
    lines.append("- [ ] `python -m enginetailor.models.qwen3.gate --negative-control` → CONTROL PASS")
    lines.append("- [ ] `scripts/bench_progress.sh --enginetailor-only` (or full) appended a row")
    lines.append("- [ ] `scripts/bench_progress.sh --matrix` for shape-sensitive claims")
    lines.append("- [ ] Latest snapshot shows ms/tok vs SGLang/vLLM (target: close the gap)")
    lines.append("- [ ] EXPERIENCE.md line if this was a dispatched task outcome")
    lines.append("")
    lines.append("Raw ledger: [`progress.jsonl`](progress.jsonl). Calibration context:")
    lines.append("[`CALIBRATION.md`](CALIBRATION.md).")
    lines.append("")
    return "\n".join(lines)


def cmd_render(args: argparse.Namespace) -> int:
    runs = _load_jsonl(Path(args.jsonl))
    md = render_markdown(runs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"rendered {len(runs)} runs -> {out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("append", help="append one JSON run object from stdin")
    a.add_argument("--file", default=str(DEFAULT_JSONL))
    a.set_defaults(func=cmd_append)

    r = sub.add_parser("render", help="regenerate PROGRESS.md from jsonl")
    r.add_argument("--jsonl", default=str(DEFAULT_JSONL))
    r.add_argument("--out", default=str(DEFAULT_MD))
    r.set_defaults(func=cmd_render)

    g = sub.add_parser("parse-gate", help="parse gate stdout -> JSON row")
    g.set_defaults(func=cmd_parse, kind="gate")
    s = sub.add_parser("parse-sglang", help="parse sglang bench stdout -> JSON row")
    s.set_defaults(func=cmd_parse, kind="sglang")
    v = sub.add_parser("parse-vllm", help="parse vllm bench stdout -> JSON row")
    v.set_defaults(func=cmd_parse, kind="vllm")
    m = sub.add_parser("parse-matrix", help="parse RESULT_JSON / bench_matrix rows -> JSON list")
    m.set_defaults(func=cmd_parse, kind="matrix")

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
