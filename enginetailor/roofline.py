"""enginetailor/roofline.py — the device roofline: measured peaks + per-op classification.

`profile_ops.py` attributes GPU time to op-roles and asks "how far is each op from
its physical floor?". That question is only honest if two things are real:

  1. THE PEAK IT DIVIDES BY. A roofline floor computed against a datasheet number
     ("8 TB/s") is a guess; `measure_peaks()` runs two microbenchmarks on THIS box
     — a saturating HBM stream and a large bf16 GEMM — and returns the *achievable*
     HBM bandwidth and tensor-core throughput. `calibrate` (the CLI) writes them to
     runs/calibrate/<slug>.json; `load_peaks()` reads them back and falls back to
     the documented NOMINAL constants (docs/CALIBRATION.md §2) when nothing has been
     measured — so the profiler still runs on a fresh box, but it always says which
     source it used. This is the project's own ethos ("measure before claiming
     saturation") applied to the roofline itself.

  2. THE CLASSIFICATION. `classify(flops, bytes, ms, peaks)` places an op on the
     classic roofline: arithmetic intensity (FLOP/byte), the ridge point, whether it
     is memory- or compute-bound *at its operating point*, the attainable-roofline
     time, how close it runs to that roof (% of peak), and the recoverable headroom.
     The one identity that makes this trustworthy: for a pure-GEMM role the AI-based
     roofline reduces EXACTLY to the old bytes/BW (decode) and flops/peak (prefill)
     formulas — so grounding the peaks changes the numbers, not the model.

Like `profile_ops`, this is a JUDGE: it measures and classifies, it never edits the
oracle and never decides acceptance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# --- NOMINAL fallback (source of truth: docs/CALIBRATION.md §2) ----------------
# Used only when no measured spec exists, so a fresh box still profiles. The
# report always states "nominal" vs "measured:<slug>" so a floor is never mistaken
# for a grounded one.
NOMINAL_HBM_TB_S = 8.0     # SM100/SM103 HBM3e vendor spec
NOMINAL_BW_FRAC = 0.75     # measured-achievable is typically 0.70-0.80 of nominal
NOMINAL_HBM_BYTES_S = NOMINAL_HBM_TB_S * 1e12 * NOMINAL_BW_FRAC


@dataclass
class Peaks:
    """The two roofline anchors, in SI units, plus where they came from."""

    hbm_bw_bytes_s: float                 # achievable HBM bandwidth (bytes/s)
    tc_flops_s: float | None              # achievable tensor-core throughput (flops/s), None if unknown
    source: str                           # "measured:<slug>" | "nominal"
    detail: dict = field(default_factory=dict)  # raw per-kernel numbers for the report

    @property
    def hbm_bw_gbs(self) -> float:
        return self.hbm_bw_bytes_s / 1e9

    @property
    def tc_tflops(self) -> float | None:
        return self.tc_flops_s / 1e12 if self.tc_flops_s else None

    def ridge_point(self) -> float | None:
        """FLOP/byte where the memory and compute roofs cross. Below it an op is
        memory-bound; above it, compute-bound. None when the compute peak is
        unknown (then everything is judged against the memory roof)."""
        if not self.tc_flops_s:
            return None
        return self.tc_flops_s / self.hbm_bw_bytes_s


def nominal_peaks() -> Peaks:
    return Peaks(NOMINAL_HBM_BYTES_S, None, "nominal",
                 {"hbm_tb_s": NOMINAL_HBM_TB_S, "bw_frac": NOMINAL_BW_FRAC})


# --- calibration: measure achievable peaks on THIS box -------------------------
def _time_cuda(fn, iters, warmup=5):
    """Median-ish (min) wall time of `fn` over `iters`, in seconds, using CUDA
    events. Min, not mean: the fastest run is the one least perturbed by a
    stray host hiccup, and the roofline wants the *best sustained* rate."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) / 1e3)  # ms -> s
    return best


def measure_hbm_bw(device="cuda", dtype=None, gib=2.0, iters=30):
    """Achievable HBM bandwidth (bytes/s) via a STREAM-style sweep. Reports the
    best of copy (read N + write N) and triad (read 2N + write N); the max is the
    box's sustained streaming ceiling. `gib` sizes each buffer to swamp L2."""
    import torch

    dtype = dtype or torch.bfloat16
    elem = torch.finfo(dtype).bits // 8 if dtype.is_floating_point else torch.iinfo(dtype).bits // 8
    numel = int(gib * (1 << 30) / elem)
    n_bytes = numel * elem
    a = torch.empty(numel, dtype=dtype, device=device)
    b = torch.empty(numel, dtype=dtype, device=device)
    c = torch.empty(numel, dtype=dtype, device=device)
    a.fill_(1.0); b.fill_(2.0)

    kernels = {
        "copy": (lambda: c.copy_(a), 2 * n_bytes),          # read a, write c
        "triad": (lambda: torch.add(a, b, alpha=2.0, out=c), 3 * n_bytes),  # read a,b write c
    }
    per = {}
    best = 0.0
    for name, (fn, moved) in kernels.items():
        t = _time_cuda(fn, iters)
        gbs = moved / t / 1e9
        per[name + "_gbs"] = round(gbs, 1)
        best = max(best, gbs)
    del a, b, c
    torch.cuda.empty_cache()
    return best * 1e9, per  # bytes/s, detail


def measure_tc_tflops(device="cuda", dtype=None, sizes=(4096, 8192), iters=20):
    """Achievable tensor-core throughput (flops/s) from a large square GEMM. Best
    over a couple of sizes — the biggest that fits usually saturates hardest."""
    import torch

    dtype = dtype or torch.bfloat16
    per = {}
    best = 0.0
    for n in sizes:
        try:
            x = torch.randn(n, n, dtype=dtype, device=device)
            y = torch.randn(n, n, dtype=dtype, device=device)
            t = _time_cuda(lambda: torch.matmul(x, y), iters)
            tflops = (2.0 * n * n * n) / t / 1e12
            per[f"gemm_{n}_tflops"] = round(tflops, 1)
            best = max(best, tflops)
            del x, y
            torch.cuda.empty_cache()
        except RuntimeError as e:  # OOM at the largest size — keep the smaller result
            per[f"gemm_{n}"] = f"skipped ({str(e).splitlines()[0][:40]})"
    return (best * 1e12 if best else None), per


def measure_peaks(device="cuda", dtype=None) -> Peaks:
    """Run both microbenchmarks and package the achievable peaks. Needs a CUDA
    device — the whole point is the number for THIS box, not a datasheet."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("measure_peaks needs a CUDA device (it measures real peaks).")
    dtype = dtype or torch.bfloat16
    bw, bw_detail = measure_hbm_bw(device, dtype)
    tc, tc_detail = measure_tc_tflops(device, dtype)
    slug = _device_slug()
    return Peaks(bw, tc, f"measured:{slug}",
                 {"dtype": str(dtype).replace("torch.", ""), **bw_detail, **tc_detail,
                  "nominal_hbm_gbs": NOMINAL_HBM_TB_S * 1e3,
                  "bw_vs_nominal": round(bw / (NOMINAL_HBM_TB_S * 1e12), 3)})


# --- load / persist ------------------------------------------------------------
def _device_slug() -> str:
    import re

    import torch

    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_properties(0).name
    gpu = re.sub(r"[^a-z0-9]+", "", name.lower().replace("nvidia", ""))
    for tag in ("sm103", "sm100", "h100", "h800", "h200", "a100"):
        if tag in gpu:
            return tag
    return gpu or "gpu"


def calib_path(calib_dir="runs/calibrate", slug=None) -> Path:
    return Path(calib_dir) / f"{slug or _device_slug()}.json"


def save_peaks(peaks: Peaks, calib_dir="runs/calibrate", slug=None) -> Path:
    p = calib_path(calib_dir, slug)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "slug": slug or _device_slug(),
        "hbm_bw_bytes_s": peaks.hbm_bw_bytes_s,
        "hbm_bw_gbs": round(peaks.hbm_bw_gbs, 1),
        "tc_flops_s": peaks.tc_flops_s,
        "tc_tflops": peaks.tc_tflops,
        "source": peaks.source,
        "detail": peaks.detail,
    }, indent=2))
    return p


def load_peaks(calib_dir="runs/calibrate", slug=None, override_tflops=None) -> Peaks:
    """Measured spec if present, else NOMINAL. `override_tflops` lets a caller pin
    the compute peak (e.g. an old --peak-tflops flag) without a calibration run."""
    p = calib_path(calib_dir, slug)
    if p.exists():
        try:
            d = json.loads(p.read_text())
            tc = d.get("tc_flops_s")
            if override_tflops:
                tc = override_tflops * 1e12
            return Peaks(float(d["hbm_bw_bytes_s"]), tc,
                         d.get("source", f"measured:{d.get('slug', '?')}"),
                         d.get("detail", {}))
        except (ValueError, KeyError):
            pass
    peaks = nominal_peaks()
    if override_tflops:
        peaks.tc_flops_s = override_tflops * 1e12
        peaks.source = "nominal+peak-tflops"
    return peaks


# --- the classic roofline: place an op on it -----------------------------------
def classify(flops, bytes_, ms, peaks: Peaks) -> dict:
    """Put one op on the roofline. Returns arithmetic intensity, ridge point, the
    bound class *at this AI*, the attainable-roofline ms, % of that peak achieved,
    and the recoverable headroom. Any of flops/bytes may be None (an op we only
    know by one axis); the classification degrades gracefully.

    Identity: with flops=2*T*in*out and bytes=weight_bytes, a decode GEMM (T=1)
    lands at AI=1 -> memory roof -> roofline_ms == bytes/BW; a prefill GEMM lands
    at AI=T -> (for large T) compute roof -> roofline_ms == flops/peak. Same model,
    grounded peaks."""
    out = {
        "flops": flops or None,
        "bytes": bytes_ or None,
        "arithmetic_intensity": None,
        "ridge_point": round(peaks.ridge_point(), 1) if peaks.ridge_point() else None,
        "bound": None,
        "roofline_ms": None,
        "pct_of_peak": None,
        "headroom": None,
        "achieved_gbps": None,
        "achieved_tflops": None,
    }
    sec = ms / 1e3 if ms else None
    if bytes_ and sec:
        out["achieved_gbps"] = round(bytes_ / sec / 1e9, 1)
    if flops and sec:
        out["achieved_tflops"] = round(flops / sec / 1e12, 1)

    roof_flops_s = None
    if flops and bytes_:
        ai = flops / bytes_
        out["arithmetic_intensity"] = round(ai, 2)
        mem_roof = peaks.hbm_bw_bytes_s * ai            # attainable flops/s at this AI
        comp_roof = peaks.tc_flops_s if peaks.tc_flops_s else float("inf")
        roof_flops_s = min(mem_roof, comp_roof)
        out["bound"] = "memory" if mem_roof <= comp_roof else "compute"
        out["roofline_ms"] = round(flops / roof_flops_s * 1e3, 5)
    elif bytes_:                                        # memory-only op (no flops tracked)
        out["bound"] = "memory"
        out["roofline_ms"] = round(bytes_ / peaks.hbm_bw_bytes_s * 1e3, 5)
    elif flops and peaks.tc_flops_s:                    # compute-only op
        out["bound"] = "compute"
        out["roofline_ms"] = round(flops / peaks.tc_flops_s * 1e3, 5)

    rm = out["roofline_ms"]
    if rm and ms:
        # pct_of_peak = floor/measured = fraction of the roof this op reaches (1.0 = at roof);
        # headroom = measured/floor = recoverable factor. Unified across memory/compute.
        out["pct_of_peak"] = round(rm / ms, 3)
        out["headroom"] = round(ms / rm, 2)
    return out


# --- markdown + SVG artifacts --------------------------------------------------
def roofline_table_md(recs) -> str:
    """A compact roofline table: AI, bound, achieved rate, floor, % of peak, headroom.
    The machine-and-human readout of `classify` across the ranked ops."""
    head = ("| op-role | share | AI (F/B) | bound | achieved | roofline | %peak | headroom |\n"
            "|---|--:|--:|:--|--:|--:|--:|--:|")
    rows = [head]
    for r in recs:
        ai = f"{r['arithmetic_intensity']:.2f}" if r.get("arithmetic_intensity") else "-"
        bnd = r.get("bound") or r.get("bound_class") or "-"
        if r.get("achieved_tflops"):
            ach = f"{r['achieved_tflops']:.0f} TF/s"
        elif r.get("achieved_gbps"):
            ach = f"{r['achieved_gbps']:.0f} GB/s"
        else:
            ach = "-"
        roof = f"{r['roofline_ms']:.4f} ms" if r.get("roofline_ms") else "-"
        pct = f"{r['pct_of_peak'] * 100:.0f}%" if r.get("pct_of_peak") else "-"
        head_x = f"{r['headroom']:.1f}x" if r.get("headroom") else "-"
        rows.append(f"| {r['role']} | {r['share_pct']:.0f}% | {ai} | {bnd} | "
                    f"{ach} | {roof} | {pct} | {head_x} |")
    return "\n".join(rows)


def roofline_svg(recs, peaks: Peaks, title="roofline") -> str:
    """A self-contained log-log roofline chart as SVG text — no matplotlib, no
    external host, renders anywhere. X = arithmetic intensity (FLOP/byte), Y =
    attainable throughput (GFLOP/s): a rising memory roof (slope 1) that flattens
    at the compute roof past the ridge point, with each op plotted as a dot."""
    import math

    pts = [r for r in recs
           if r.get("arithmetic_intensity") and r.get("achieved_tflops") is not None]
    W, H = 720, 460
    ml, mr, mt, mb = 70, 24, 40, 54
    pw, ph = W - ml - mr, H - mt - mb
    bw_gbs = peaks.hbm_bw_gbs
    comp_gflops = (peaks.tc_tflops or 0) * 1e3

    # axis ranges (log10), padded around the data + the roofs
    ais = [r["arithmetic_intensity"] for r in pts] or [1.0]
    perfs = [r["achieved_tflops"] * 1e3 for r in pts] or [bw_gbs]
    x_lo, x_hi = math.log10(min(min(ais), 0.5) / 2), math.log10(max(max(ais), (peaks.ridge_point() or 10)) * 4)
    y_hi_val = max(comp_gflops or 0, max(perfs), bw_gbs * (10 ** x_hi))
    y_lo, y_hi = math.log10(max(min(perfs) / 4, 1)), math.log10(y_hi_val * 1.3)

    def sx(ai):
        return ml + (math.log10(ai) - x_lo) / (x_hi - x_lo) * pw

    def sy(g):
        return mt + ph - (math.log10(max(g, 1)) - y_lo) / (y_hi - y_lo) * ph

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="ui-monospace,Menlo,monospace" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="#0d1117"/>',
         f'<text x="{ml}" y="22" fill="#e6edf3" font-size="13">{_esc(title)}</text>']

    # gridlines + decade ticks
    for lx in range(math.floor(x_lo), math.ceil(x_hi) + 1):
        x = sx(10 ** lx)
        if ml <= x <= W - mr:
            s.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#21262d"/>')
            s.append(f'<text x="{x:.1f}" y="{mt+ph+16}" fill="#8b949e" text-anchor="middle">10^{lx}</text>')
    for ly in range(math.floor(y_lo), math.ceil(y_hi) + 1):
        y = sy(10 ** ly)
        if mt <= y <= mt + ph:
            s.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#21262d"/>')
            s.append(f'<text x="{ml-6}" y="{y+4:.1f}" fill="#8b949e" text-anchor="end">10^{ly}</text>')

    # the roofline itself: memory roof (bw*AI) capped by the compute roof
    def roof(ai):
        mem = bw_gbs * ai
        return min(mem, comp_gflops) if comp_gflops else mem

    xa = 10 ** x_lo
    xb = 10 ** x_hi
    path = [f'M {sx(xa):.1f} {sy(roof(xa)):.1f}']
    ridge = peaks.ridge_point()
    if ridge and comp_gflops and x_lo < math.log10(ridge) < x_hi:
        path.append(f'L {sx(ridge):.1f} {sy(roof(ridge)):.1f}')
        path.append(f'L {sx(xb):.1f} {sy(comp_gflops):.1f}')
        s.append(f'<line x1="{sx(ridge):.1f}" y1="{mt}" x2="{sx(ridge):.1f}" y2="{mt+ph}" '
                 f'stroke="#f78166" stroke-dasharray="4 3"/>')
        s.append(f'<text x="{sx(ridge)+4:.1f}" y="{mt+12}" fill="#f78166">ridge {ridge:.0f}</text>')
    else:
        path.append(f'L {sx(xb):.1f} {sy(roof(xb)):.1f}')
    s.append(f'<path d="{" ".join(path)}" fill="none" stroke="#58a6ff" stroke-width="2"/>')
    s.append(f'<text x="{ml+6}" y="{mt+ph-6}" fill="#58a6ff">mem roof {bw_gbs:.0f} GB/s</text>')
    if comp_gflops:
        s.append(f'<text x="{ml+pw-6}" y="{sy(comp_gflops)-6:.1f}" fill="#58a6ff" '
                 f'text-anchor="end">compute {comp_gflops/1e3:.0f} TF/s</text>')

    # op points
    for r in pts:
        ai = r["arithmetic_intensity"]
        g = r["achieved_tflops"] * 1e3
        x, y = sx(ai), sy(g)
        col = "#f85149" if (r.get("headroom") or 1) >= 2 else "#3fb950"  # red = >=2x recoverable
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}"/>')
        s.append(f'<text x="{x+6:.1f}" y="{y+3:.1f}" fill="#e6edf3">{_esc(r["role"])}</text>')

    s.append(f'<text x="{ml+pw/2:.0f}" y="{H-6}" fill="#8b949e" text-anchor="middle">'
             f'arithmetic intensity (FLOP/byte)</text>')
    s.append(f'<text x="16" y="{mt+ph/2:.0f}" fill="#8b949e" text-anchor="middle" '
             f'transform="rotate(-90 16 {mt+ph/2:.0f})">attainable GFLOP/s</text>')
    s.append('</svg>')
    return "\n".join(s)


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --- CLI: `python -m enginetailor.roofline calibrate` ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Device roofline: measure achievable peaks.")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("calibrate", help="measure HBM BW + bf16 TFLOPs on this box, write a spec")
    c.add_argument("--out", default="runs/calibrate", help="calibration dir (default runs/calibrate)")
    c.add_argument("--gib", type=float, default=2.0, help="HBM sweep buffer size (GiB)")
    sub.add_parser("show", help="print the loaded peaks (measured spec or nominal fallback)")
    args = ap.parse_args()

    if args.cmd == "calibrate":
        import torch
        dtype = torch.bfloat16
        print(f"calibrating device peaks (dtype={dtype}) ...")
        peaks = measure_peaks(dtype=dtype)
        path = save_peaks(peaks, args.out)
        print(f"  HBM bandwidth : {peaks.hbm_bw_gbs:8.0f} GB/s achievable "
              f"({peaks.detail.get('bw_vs_nominal', '?')}x of {NOMINAL_HBM_TB_S} TB/s nominal)")
        print(f"  bf16 GEMM     : {peaks.tc_tflops:8.0f} TFLOP/s achievable"
              if peaks.tc_tflops else "  bf16 GEMM     : (unmeasured)")
        if peaks.ridge_point():
            print(f"  ridge point   : {peaks.ridge_point():8.1f} FLOP/byte "
                  f"(below = memory-bound, above = compute-bound)")
        print(f"  detail        : {peaks.detail}")
        print(f"  -> {path}")
    else:  # show / default
        peaks = load_peaks()
        print(f"source     : {peaks.source}")
        print(f"HBM BW     : {peaks.hbm_bw_gbs:.0f} GB/s")
        print(f"bf16 peak  : {peaks.tc_tflops:.0f} TFLOP/s" if peaks.tc_tflops else "bf16 peak  : (unknown — run calibrate)")
        if peaks.ridge_point():
            print(f"ridge      : {peaks.ridge_point():.1f} FLOP/byte")


if __name__ == "__main__":
    main()
