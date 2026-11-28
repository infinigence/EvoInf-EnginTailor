"""Timeline classification of the oMLX Metal System Trace windows.

Reads the raw ``xctrace`` exports under runs/profile/exports/ and answers, per
window, the classification question the profiling skill asks first:

* how much of the traced span the GPU was actually executing Metal work
  (interval union, so overlapping command buffers are not double counted);
* how the remaining span splits between submission gaps (host-bound) and
  GPU-idle;
* how encoder durations distribute, so a "many tiny dispatches" window can be
  told apart from a "few large kernels" window.

Units: the trace stores start/duration in nanoseconds, relative to trace start.
The tables are Metal-only (`metal-application-*`), so every row belongs to the
traced application.  Nothing here is a speed measurement: the trace is
instrumented and the same request's TTFT rose from 48.6 s to 71.7 s while
attached.

Usage: python -m enginetailor.models.inkling2.profile_analyze --exports <dir> --out <analysis.json>
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_EXPORTS = Path("runs/profile/exports")
NS = 1e9


def load(schema: str, window: str, exports: Path) -> list[dict[str, float]]:
    path = exports / f"{schema}-{window}" / "export.xml"
    root = ET.parse(path).getroot()
    table = list(root)[0]
    columns = [c.findtext("mnemonic") for c in table.find("schema")]
    rows = []
    for row in table.findall("row"):
        values = [(cell.text or "") for cell in row]
        record = dict(zip(columns, values))
        if not record.get("start"):
            continue
        record["start"] = float(record["start"])
        record["duration"] = float(record.get("duration") or 0.0)
        record["encoder-time"] = float(record.get("encoder-time") or 0.0)
        rows.append(record)
    return rows


def union(intervals: list[tuple[float, float]]) -> tuple[float, int]:
    merged, count = [], 0
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
            count += 1
    return sum(end - start for start, end in merged), len(merged)


def gaps(intervals: list[tuple[float, float]], lo: float, hi: float) -> dict[str, float]:
    """Idle stretches inside [lo, hi], split by size."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    holes = []
    cursor = lo
    for start, end in merged:
        if start > cursor:
            holes.append(start - cursor)
        cursor = max(cursor, end)
    if hi > cursor:
        holes.append(hi - cursor)
    total = sum(holes)
    return {
        "gaps_total_s": total / NS,
        "gaps": len(holes),
        "gap_median_ms": (sorted(holes)[len(holes) // 2] / 1e6) if holes else 0.0,
        "gap_p95_ms": (sorted(holes)[int(len(holes) * 0.95)] / 1e6) if holes else 0.0,
        "gap_max_ms": (max(holes) / 1e6) if holes else 0.0,
        "gap_total_over_1ms_s": sum(h for h in holes if h > 1e6) / NS,
        "gap_share_over_1ms": (sum(h for h in holes if h > 1e6) / total) if total else 0.0,
    }


def bucket(durations_ns: list[float]) -> dict[str, int]:
    edges = [(0, 100e3, "<0.1ms"), (100e3, 1e6, "0.1-1ms"), (1e6, 5e6, "1-5ms"),
             (5e6, 20e6, "5-20ms"), (20e6, float("inf"), ">20ms")]
    return {name: sum(lo <= d < hi for d in durations_ns) for lo, hi, name in edges}


def analyze(window: str, exports: Path) -> dict:
    submissions = load("metal-application-command-buffer-submissions", window, exports)
    encoders = load("metal-application-encoders-list", window, exports)
    if not submissions:
        raise SystemExit(f"{window}: no command-buffer submissions in the export")
    span_lo = min(r["start"] for r in submissions)
    span_hi = max(r["start"] + r["duration"] for r in submissions)
    span = span_hi - span_lo
    busy, segments = union([(r["start"], r["start"] + r["duration"]) for r in submissions])
    encoder_busy, encoder_segments = union(
        [(r["start"], r["start"] + r["duration"]) for r in encoders])
    encoder_total = sum(r["duration"] for r in encoders)
    durations = sorted(r["duration"] for r in encoders)
    return {
        "window": window,
        "submissions": len(submissions),
        "submissions_per_s": len(submissions) / (span / NS),
        "span_s": span / NS,
        "gpu_busy_s": busy / NS,
        "gpu_busy_fraction": busy / span,
        "gpu_busy_segments": segments,
        "encoder_busy_s": encoder_busy / NS,
        "encoder_busy_fraction": encoder_busy / span,
        "encoder_busy_segments": encoder_segments,
        "encoder_sum_over_busy": encoder_total / busy if busy else None,
        "mean_encoder_ms": (encoder_total / len(encoders)) / 1e6 if encoders else None,
        "encoders": len(encoders),
        "encoder_buckets": bucket([r["duration"] for r in encoders]),
        "encoder_time_by_bucket_ms": {
            name: sum(r["duration"] for r in encoders
                      if lo <= r["duration"] < hi) / 1e6
            for lo, hi, name in [(0, 100e3, "<0.1ms"), (100e3, 1e6, "0.1-1ms"),
                                 (1e6, 5e6, "1-5ms"), (5e6, 20e6, "5-20ms"),
                                 (20e6, float("inf"), ">20ms")]},
        "p50_encoder_ms": (durations[len(durations) // 2] / 1e6) if durations else None,
        "p99_encoder_ms": (durations[int(len(durations) * 0.99)] / 1e6) if durations else None,
        "max_encoder_ms": (durations[-1] / 1e6) if durations else None,
        **gaps([(r["start"], r["start"] + r["duration"]) for r in submissions], span_lo, span_hi),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", type=Path, default=DEFAULT_EXPORTS,
                    help="directory of xctrace exports named <schema>-<window>/export.xml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--windows", nargs="*", default=["prefill-100k", "decode-100k", "decode-1k"])
    a = ap.parse_args()
    result = {w: analyze(w, a.exports) for w in a.windows}
    a.out.write_text(json.dumps(result, indent=1))
    for w, r in result.items():
        print(f"\n== {w}: span {r['span_s']:.2f}s, {r['submissions']} submissions "
              f"({r['submissions_per_s']:.0f}/s)")
        print(f"   GPU busy {r['gpu_busy_s']:.2f}s = {r['gpu_busy_fraction']:.1%} of span "
              f"({r['gpu_busy_segments']} segments)")
        print(f"   encoder busy {r['encoder_busy_s']:.2f}s = {r['encoder_busy_fraction']:.1%} "
              f"({r['encoder_busy_segments']} segments)")
        print(f"   idle {r['gaps_total_s']:.2f}s in {r['gaps']} gaps; median "
              f"{r['gap_median_ms']:.3f} ms, p95 {r['gap_p95_ms']:.3f}, max {r['gap_max_ms']:.2f}; "
              f"{r['gap_total_over_1ms_s']:.2f}s in gaps >1 ms")
        print(f"   encoders {r['encoders']}, mean {r['mean_encoder_ms']:.3f} ms, "
              f"p50 {r['p50_encoder_ms']:.3f}, p99 {r['p99_encoder_ms']:.3f}, "
              f"max {r['max_encoder_ms']:.2f}")
        print(f"   buckets (count) {r['encoder_buckets']}")
        print(f"   encoder ms by bucket {r['encoder_time_by_bucket_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
