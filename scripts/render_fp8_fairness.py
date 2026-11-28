#!/usr/bin/env python3
"""Render dual scoreboards from bench_fp8_fairness JSONL rows."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _cell_key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["batch"]), int(row["input_len"])


def _stack_label(row: dict[str, Any]) -> str:
    stack = row.get("stack", "?")
    if stack == "enginetailor":
        gemm = str(row.get("prefill_gemm") or row.get("config") or "bf16").lower()
        if "fp8" in gemm:
            return "enginetailor fp8"
        if gemm == "auto":
            return "enginetailor auto"
        return "enginetailor bf16"
    if stack == "sglang":
        q = row.get("quantization")
        if q:
            return f"SGLang {q}"
        return "SGLang bf16"
    return stack


def _median_ms(rows: list[dict[str, Any]]) -> float | None:
    vals = [float(r["ms"]) for r in rows if r.get("ms") is not None]
    if not vals:
        return None
    return statistics.median(vals)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, float]]:
    buckets: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        if row.get("metric") != "prefill_ms":
            continue
        label = _stack_label(row)
        buckets[_cell_key(row)][label].append(row)
    out: dict[tuple[int, int], dict[str, float]] = {}
    for cell, by_label in buckets.items():
        out[cell] = {}
        for label, group in by_label.items():
            med = _median_ms(group)
            if med is not None:
                out[cell][label] = med
    return out


def _ratio(a: float | None, b: float | None) -> str:
    if a is None or b is None or b == 0:
        return "—"
    return f"{a / b:.3f}×"


def render_markdown(
    agg: dict[tuple[int, int], dict[str, float]],
    *,
    git: str,
    sglang_ver: str,
    date: str,
) -> str:
    cells = sorted(agg.keys(), key=lambda c: (c[0], c[1]))
    lines = [
        f"# FP8 fairness scoreboard ({date})",
        "",
        f"git={git}  SGLang={sglang_ver}",
        "",
        "Prefill wall ms (median). **Fair board** = bf16 vs bf16; **Best-of board** = fp8 vs fp8.",
        "",
        "## Fair board (enginetailor bf16 vs SGLang bf16)",
        "",
        "| cell | enginetailor bf16 | SGLang bf16 | enginetailor/SGLang |",
        "|------|-----------|-------------|-------------|",
    ]
    for batch, t in cells:
        row = agg[(batch, t)]
        enginetailor = row.get("enginetailor bf16")
        sg = row.get("SGLang bf16")
        enginetailor_s = f"{enginetailor:.2f} ms" if enginetailor is not None else "—"
        sg_s = f"{sg:.2f} ms" if sg is not None else "—"
        ratio_s = f"{_ratio(enginetailor, sg)} (enginetailor/SGLang)" if enginetailor is not None and sg is not None else "—"
        lines.append(f"| B={batch}, T={t} | {enginetailor_s} | {sg_s} | {ratio_s} |")

    lines.extend(
        [
            "",
            "## Best-of board (enginetailor fp8 vs SGLang fp8)",
            "",
            "| cell | enginetailor fp8 | SGLang fp8 | enginetailor/SGLang | verdict |",
            "|------|----------|------------|-------------|---------|",
        ]
    )
    for batch, t in cells:
        row = agg[(batch, t)]
        enginetailor = row.get("enginetailor fp8")
        sg = row.get("SGLang fp8")
        if enginetailor is not None and sg is not None:
            ratio = enginetailor / sg
            verdict = "enginetailor ahead" if ratio < 1.0 else ("parity" if abs(ratio - 1.0) < 0.02 else "SGLang ahead")
            lines.append(
                f"| B={batch}, T={t} | {enginetailor:.2f} ms | {sg:.2f} ms | "
                f"{ratio:.3f}× | {verdict} |"
            )
        else:
            lines.append(f"| B={batch}, T={t} | — | — | — | pending |")

    lines.extend(
        [
            "",
            "## Notes",
            "",
        "- SGLang fp8 = `--quantization fp8` on bf16 Qwen3-4B (W8A8 dynamic on Linear GEMMs; mixed precision elsewhere).",
        "- enginetailor fp8 = `ENGINETAILOR_PREFILL_GEMM=fp8` (4 projection GEMMs only; k/v bf16).",
        "- Do **not** mix bf16 enginetailor vs fp8 SGLang (or vice versa) in primary claims.",
        "- If enginetailor fp8 is **slower** than enginetailor bf16 on the same cell, treat enginetailor fp8 rows as **invalid** "
        "(wrong conda env — need `enginetailor` substrate with sgl_kernel; see scripts/check_fp8_env.py).",
        "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--git", default="unknown")
    ap.add_argument("--sglang-ver", default="?")
    ap.add_argument("--date", default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = load_rows(args.jsonl)
    agg = aggregate(rows)
    md = render_markdown(
        agg,
        git=args.git,
        sglang_ver=args.sglang_ver,
        date=args.date or "unknown",
    )
    if args.out:
        args.out.write_text(md)
        print(f"wrote {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
