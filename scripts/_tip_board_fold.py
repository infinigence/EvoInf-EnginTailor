#!/usr/bin/env python3
"""Fold helper for scripts/tip_board.sh — parse bench JSON, emit rows + table.

Not a competing bench: it only reshapes the canonical benches' JSON into the
tip-board contract (docs/METRIC-CONTRACT.md §2/§4). Three subcommands:

  ppg      : read one enginetailor.models.qwen3.bench_pp_tg --json blob (env JF), emit rows JSONL.
  batched  : read one bench_batched_prefill --json blob (env JF), emit rows JSONL.
  decode   : read one bench_distinct_decode --json blob (env JF), emit rows JSONL.
  finalize : fold ROWS_JSONL -> RESULTS_JSON (array) + TABLE_MD (markdown).

VERDICT: ENABLE — pure reshaping; no numerics of its own.
"""
from __future__ import annotations

import json
import os
import sys


def _load_json_blob(path: str) -> dict:
    """The benches print progress lines then one JSON line. Grab the JSON."""
    blob = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "rows" in obj:
                blob = obj  # keep last valid one
    if blob is None:
        raise SystemExit(f"_tip_board_fold: no JSON blob with 'rows' in {path}")
    return blob


def emit_ppg() -> None:
    jf = os.environ["JF"]
    role = os.environ.get("ROLE", "primary")
    dt = os.environ.get("DT", "bf16")
    level = os.environ.get("LEVEL", "")
    cell = os.environ.get("CELL", "")
    blob = _load_json_blob(jf)
    for r in blob.get("rows", []):
        if r.get("error"):
            continue
        mode = r.get("mode", "?")
        if mode == "pp" or r.get("metric") == "prefill_ms":
            ms = r.get("ms")
            metric = f"pp{r.get('depth', r.get('input_len', '?'))}"
        else:
            ms = r.get("ms_step", r.get("ms_tok"))
            metric = f"tg{r.get('depth', r.get('input_len', '?'))}"
        # decode is bf16 on tip; label pp rows by the requested dtype.
        dtype = dt if mode == "pp" else "bf16"
        out = {
            "level": level, "cell": cell, "role": role,
            "engine": r.get("stack", "enginetailor"),
            "metric": metric, "mode": mode, "dtype": dtype,
            "depth": r.get("depth", r.get("input_len")),
            "batch": r.get("batch", 1),
            "ms": ms, "tok_s": r.get("tok_s"),
            "config": r.get("config"),
            "json_file": os.path.basename(jf),
        }
        print(json.dumps(out, ensure_ascii=False))


def emit_batched() -> None:
    jf = os.environ["JF"]
    role = os.environ.get("ROLE", "primary")
    dt = os.environ.get("DT", "bf16")
    level = os.environ.get("LEVEL", "")
    cell = os.environ.get("CELL", "")
    blob = _load_json_blob(jf)
    for r in blob.get("rows", []):
        b = r.get("batch")
        ln = r.get("input_len")
        out = {
            "level": level, "cell": cell, "role": role,
            "engine": r.get("stack", "enginetailor"),
            "metric": f"b{b}x{ln}",
            "mode": "batched_pp",
            "dtype": r.get("prefill_gemm", dt),
            "depth": ln, "batch": b,
            "ms": r.get("ms"), "tok_s": r.get("tok_s"),
            "config": r.get("config"),
            "prompts_distinct": r.get("prompts_distinct"),
            "identical_batch": r.get("identical_batch"),
            "json_file": os.path.basename(jf),
        }
        print(json.dumps(out, ensure_ascii=False))


def emit_decode() -> None:
    jf = os.environ["JF"]
    role = os.environ.get("ROLE", "primary")
    level = os.environ.get("LEVEL", "")
    cell = os.environ.get("CELL", "")
    blob = _load_json_blob(jf)
    for r in blob.get("rows", []):
        b = r.get("batch")
        inp = r.get("input_len")
        out_len = r.get("output_len")
        out = {
            "level": level, "cell": cell, "role": role,
            "engine": "enginetailor",
            "metric": f"decode_b{b}_in{inp}_out{out_len}",
            "mode": "batched_decode", "dtype": "bf16",
            "depth": inp, "batch": b,
            "ms": r.get("ms_step"), "tok_s": r.get("tok_s"),
            "prompts_distinct": r.get("prompts_distinct"),
            "identical_batch": r.get("identical_batch"),
            "json_file": os.path.basename(jf),
        }
        print(json.dumps(out, ensure_ascii=False))


def finalize() -> None:
    rows_path = os.environ["ROWS_JSONL"]
    rows = []
    with open(rows_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    meta = {
        "ts": os.environ.get("TS"),
        "git": os.environ.get("GIT_SHA"),
        "gpu_id": os.environ.get("GPU_ID"),
        "level": os.environ.get("LEVEL"),
        "cell": os.environ.get("CELL"),
        "dtype": os.environ.get("DTYPE"),
    }
    result = {"meta": meta, "rows": rows}
    with open(os.environ["RESULTS_JSON"], "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # markdown table
    lines = [
        f"# tip-board {meta['level']} · cell {meta['cell']} · {meta['ts']} · git {meta['git']}",
        "",
        "| role | engine | metric | dtype | ms | tok/s | notes |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        if r.get("metric") == "gate":
            lines.append(
                f"| {r.get('role','gate')} | enginetailor | gate | - | - | - | **{r.get('gate','?')}** |"
            )
            continue
        ms = r.get("ms")
        tps = r.get("tok_s")
        ms_s = f"{ms:.3f}" if isinstance(ms, (int, float)) else "?"
        tps_s = f"{tps:.1f}" if isinstance(tps, (int, float)) else "?"
        notes = []
        if r.get("prompts_distinct") is not None:
            notes.append("distinct" if r["prompts_distinct"] else "IDENTICAL-batch")
        if r.get("config"):
            notes.append(str(r["config"]))
        lines.append(
            f"| {r.get('role','')} | {r.get('engine','')} | {r.get('metric','')} "
            f"| {r.get('dtype','')} | {ms_s} | {tps_s} | {' '.join(notes)} |"
        )
    lines.append("")
    with open(os.environ["TABLE_MD"], "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: _tip_board_fold.py {ppg|batched|decode|finalize}", file=sys.stderr)
        return 2
    cmd = sys.argv[1]
    if cmd == "ppg":
        emit_ppg()
    elif cmd == "batched":
        emit_batched()
    elif cmd == "decode":
        emit_decode()
    elif cmd == "finalize":
        finalize()
    else:
        print(f"unknown subcommand {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
