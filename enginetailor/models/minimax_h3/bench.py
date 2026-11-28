"""Fresh-process latency bench for the MiniMax-H3 lane, with an A/A twin.

Every repeat is one fresh h3 process through ``runner.run_cell`` (GPU lock held, pinned env).
The page cache is warmed once per cell with a discarded run before its measured block.
``--twin`` measures two arms of the same build interleaved AB/BA, so the drift between
identical arms is the noise floor any later claim must clear.

Primary metric ``suite_generate_s`` = sum over cells of the median fresh-process wall time
(``/usr/bin/time`` real). Per-stage medians come from ``--profile``.

    python -m enginetailor.models.minimax_h3.bench --out runs/<slug>/bench --repeats 3 --twin
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from enginetailor.models.minimax_h3 import build as build_mod
from enginetailor.models.minimax_h3 import contracts, gate, runner

STAGES = ("text_encoder", "dit_load", "denoise", "dit_total", "audio_vae", "video_vae", "vision_encoder")


def thermal_state() -> str:
    try:
        return subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def stage_split(record: dict) -> dict[str, dict]:
    out = {}
    for item in record["profile"]:
        if item["stage"] in STAGES:
            out[item["stage"]] = {"wall_s": item["wall_s"], "root_gpu_s": item.get("root_gpu_s")}
    return out


def summarize(samples: list[dict]) -> dict:
    walls = [s["real_s"] for s in samples]
    stages = {}
    for stage in STAGES:
        values = [s["stages"][stage]["wall_s"] for s in samples if stage in s["stages"]]
        gpu = [s["stages"][stage]["root_gpu_s"] for s in samples
               if stage in s["stages"] and s["stages"][stage]["root_gpu_s"] is not None]
        if values:
            stages[stage] = {"wall_median_s": statistics.median(values),
                             "gpu_median_s": statistics.median(gpu) if gpu else None}
    return {"median_s": statistics.median(walls), "samples_s": walls,
            "min_s": min(walls), "max_s": max(walls),
            "peak_footprint_max_gib": max(s["peak_footprint_bytes"] for s in samples) / 2**30,
            "stages": stages}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", default="upstream", choices=("upstream",))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--twin", action="store_true")
    parser.add_argument("--cells", nargs="*", default=None)
    parser.add_argument("--build", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    capture = gate.load_capture()
    record = build_mod.build(args.build or out / "build")
    build_mod.verify(record)
    cells = args.cells or contracts.cell_ids()
    arms = ("A", "B") if args.twin else ("A",)
    log = {"schema": "minimax-h3-bench/v1", "arm": args.arm, "twin": args.twin, "repeats": args.repeats,
           "build": {k: record[k] for k in ("source_digest", "binary_sha256", "compiler")},
           "thermal_start": thermal_state(), "started_unix": time.time(), "order": [], "runs": []}
    for cell_id in cells:
        warm = runner.run_cell(record, cell_id, out / "runs" / cell_id / "warm")
        log["order"].append(f"{cell_id}:warm")
        if not gate.judge_cell(warm, capture["cells"][cell_id])["exact"]:
            raise SystemExit(f"BENCH FAIL: warm-up of {cell_id} does not match the frozen capture")
        for repeat in range(args.repeats):
            order = arms if repeat % 2 == 0 else tuple(reversed(arms))
            for arm in order:
                rec = runner.run_cell(record, cell_id, out / "runs" / cell_id / f"{arm}{repeat}")
                verdict = gate.judge_cell(rec, capture["cells"][cell_id])
                sample = {"cell": cell_id, "arm": arm, "repeat": repeat, "real_s": rec["real_s"],
                          "peak_footprint_bytes": rec["peak_footprint_bytes"], "exact": verdict["exact"],
                          "stages": stage_split(rec)}
                log["runs"].append(sample)
                log["order"].append(f"{cell_id}:{arm}{repeat}")
                print(json.dumps({k: sample[k] for k in ("cell", "arm", "repeat", "real_s", "exact")}), flush=True)
                (out / "bench.json").write_text(json.dumps(log, indent=1))
    log["thermal_end"] = thermal_state()
    summary = {}
    for arm in arms:
        per_cell = {c: summarize([r for r in log["runs"] if r["cell"] == c and r["arm"] == arm]) for c in cells}
        summary[arm] = {"cells": per_cell, "suite_generate_s": sum(v["median_s"] for v in per_cell.values())}
    log["summary"] = summary
    if args.twin:
        a, b = summary["A"], summary["B"]
        log["twin_drift"] = {
            "suite_pct": 100.0 * (b["suite_generate_s"] / a["suite_generate_s"] - 1.0),
            "cells_pct": {c: 100.0 * (b["cells"][c]["median_s"] / a["cells"][c]["median_s"] - 1.0) for c in cells},
        }
        pooled = {c: summarize([r for r in log["runs"] if r["cell"] == c]) for c in cells}
        log["baseline"] = {"cells": pooled, "suite_generate_s": sum(v["median_s"] for v in pooled.values()),
                           "note": "pooled A+B medians; twin arms are the same build"}
    log["all_exact"] = all(r["exact"] for r in log["runs"])
    (out / "bench.json").write_text(json.dumps(log, indent=1))
    headline = log.get("baseline", summary["A"])["suite_generate_s"]
    drift = f" twin_drift={log['twin_drift']['suite_pct']:+.2f}%" if args.twin else ""
    print(f"BENCH {'PASS' if log['all_exact'] else 'FAIL'}: suite_generate_s={headline:.2f}{drift} "
          f"all_exact={log['all_exact']} out={out}")
    return 0 if log["all_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
