"""Freeze the v2 (micro-drama) baseline capture through the lane runner. GPU; owner/bring-up only.

Runs the anchor recipes and the six cells in dependency order, each twice in fresh processes, and
requires the two runs to be byte-identical (frames + decoded PCM). Anchors are the last frame of
their source run, converted PPM -> PNG with sips and written into testdata/. A chained cell runs
only after its anchor is frozen. At the end it writes testdata/h3-baseline-capture.json and
replaces the reference store (the previous store is moved aside, never deleted).

    python3 -m enginetailor.models.minimax_h3.freeze --build <build.json> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from enginetailor.models.minimax_h3 import build as build_mod
from enginetailor.models.minimax_h3 import contracts, runner

BASELINE_SOURCE_DIGEST = "6fe9b940b4bb6c8d3c6d6408717f58d8a50cc377cce84bb922a23f6270f25987"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _order(cases: dict) -> list[str]:
    """Recipes first, then cells whose anchors exist, repeatedly (dependency order)."""
    ready = {n for n, src in cases["anchors"].items() if "recipe" in src}
    order = [r["id"] for r in cases["anchor_recipes"]]
    pending = [c["id"] for c in cases["cells"] + cases.get("milestone_cells", [])]
    produced_by = {src["cell"]: n for n, src in cases["anchors"].items() if "cell" in src}
    while pending:
        progress = False
        for cid in list(pending):
            entry = contracts.cell(cid)
            needs = [entry[k] for k in ("first_frame", "last_frame") if entry.get(k)]
            if all(n in ready for n in needs):
                order.append(cid)
                pending.remove(cid)
                if cid in produced_by:
                    ready.add(produced_by[cid])
                progress = True
        if not progress:
            raise RuntimeError(f"anchor dependency cycle among {pending}")
    return order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()
    record = json.loads(args.build.read_text())
    build_mod.verify(record)
    if record["source_digest"] != BASELINE_SOURCE_DIGEST:
        raise SystemExit("freeze must run on the pinned baseline build (upstream + D1)")
    cases = contracts.load_cases()
    source_of = {}
    for name, src in cases["anchors"].items():
        source_of[src.get("recipe") or src["cell"]] = name
    order = _order(cases)
    print("FREEZE order:", " -> ".join(order), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results, anchors, timings = {}, {}, {}
    for item in order:
        runs = []
        for r in range(1, args.runs + 1):
            rec = runner.run_cell(record, item, args.out / f"{item}-r{r}")
            print(f"FREEZE {item} r{r}: exit={rec['exit_code']} real={rec['real_s']} "
                  f"peak={(rec['peak_footprint_bytes'] or 0) / 1e9:.1f}GB frames={rec['frame_count']}", flush=True)
            if rec["exit_code"] != 0 or rec["suspicious_stderr"] or not rec["frame_count"]:
                raise SystemExit(f"{item} r{r} failed: see {args.out / f'{item}-r{r}'}")
            if (rec["peak_footprint_bytes"] or 0) > contracts.FOOTPRINT_CEILING_BYTES:
                raise SystemExit(f"{item} r{r} exceeded the footprint ceiling")
            runs.append(rec)
        keys = {(r["frames_digest"], r["audio_pcm_f32le_sha256"]) for r in runs}
        if len(keys) != 1:
            raise SystemExit(f"{item}: {args.runs} fresh runs are not byte-identical; refusing to freeze")
        results[item] = runs
        timings[item] = [r["real_s"] for r in runs]
        if item in source_of:
            name = source_of[item]
            last = args.out / f"{item}-r1" / "frames" / runs[0]["frames"][-1]["name"]
            png = contracts.anchor_path(name)
            subprocess.run(["/usr/bin/sips", "-s", "format", "png", str(last), "--out", str(png)],
                           check=True, capture_output=True)
            anchors[name] = _sha(png)
            print(f"FREEZE anchor {name} <- {item} {last.name} sha256={anchors[name][:12]}", flush=True)
    cells = {}
    for c in cases["cells"] + cases.get("milestone_cells", []):
        rec = results[c["id"]][0]
        cells[c["id"]] = {
            "frame_count": rec["frame_count"], "frame_dims": rec["frame_dims"], "frames": rec["frames"],
            "frames_digest": rec["frames_digest"], "audio_pcm_f32le_sha256": rec["audio_pcm_f32le_sha256"],
            "audio_pcm_bytes": rec["audio_pcm_bytes"],
            "determinism": f"{args.runs}/{args.runs} fresh processes byte-identical (frames + PCM)",
            "freeze_timing_s": timings[c["id"]],
            "profile_r1": rec["profile"]}
    recipes = {r: {"frames_digest": results[r][0]["frames_digest"], "freeze_timing_s": timings[r]}
               for r in (x["id"] for x in cases["anchor_recipes"])}
    capture = {
        "schema": "minimax-h3-capture/v2",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
        "engine": {"upstream_commit": contracts.UPSTREAM_COMMIT, "deviations": ["D1 gqa barrier"],
                   "source_digest": record["source_digest"], "binary_sha256": record["binary_sha256"],
                   "shader_sha256": record["shader_sha256"], "compiler": record["compiler"],
                   "runner": "enginetailor.models.minimax_h3.runner (lane build, not the scratch clone)"},
        "model": {"repo": "MiniMaxAI/MiniMax-H3", "revision": contracts.MODEL_REVISION, "variant": "FL2VA"},
        "audio_protocol": "ffmpeg -i out.mp4 -map 0:a:0 -f f32le -acodec pcm_f32le; sha256 of the raw PCM",
        "cases_sha256": _sha(contracts.CASES_PATH),
        "anchors": anchors,
        "anchor_recipes": recipes,
        "reference_store": "~/.config/enginetailor/minimax-h3-baselines/<cell>/ (frames + audio.f32le)",
        "cells": cells,
    }
    store = contracts.REFERENCE_STORE
    if store.exists():
        aside = store.with_name(store.name + f".archive-{time.strftime('%Y%m%dT%H%M%S')}")
        store.rename(aside)
        print(f"FREEZE previous reference store moved to {aside}", flush=True)
    for cid in cells:
        src = args.out / f"{cid}-r1"
        shutil.copytree(src / "frames", store / cid / "frames")
        shutil.copy2(src / "audio.f32le", store / cid / "audio.f32le")
    contracts.CAPTURE_PATH.write_text(json.dumps(capture, indent=1, ensure_ascii=False) + "\n")
    (args.out / "timings.json").write_text(json.dumps(timings, indent=1))
    print(f"FREEZE DONE cells={len(cells)} anchors={len(anchors)} capture={contracts.CAPTURE_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
