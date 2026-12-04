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
    """Measured roofline anchors, in SI units, plus provenance.

    Carries both the classic HBM/compute anchors (for backward compatibility)
    and optional dual-anchor bandwidth (read-only vs read-write) + per-dispatch
    fixed overhead (t0) so callers can price dispatch-aware attainable floors.
    """

    hbm_bw_bytes_s: float                 # primary achievable bandwidth (bytes/s)
    tc_flops_s: float | None              # achievable matrix/tensor throughput (flops/s), None if unknown
    source: str                           # "measured:<slug>" | "nominal"
    detail: dict = field(default_factory=dict)  # raw per-kernel numbers for the report
    read_only_bw_bytes_s: float | None = None   # read-only reduction anchor (weight-heavy GEMV)
    read_write_bw_bytes_s: float | None = None  # read+write stream anchor (copy/elementwise)
    dispatch_overhead_us: float | None = None   # fixed per-dispatch floor t0 in microseconds
    backend: str = "cuda"                       # "cuda" | "mlx" | "mps" | "nominal"

    @property
    def hbm_bw_gbs(self) -> float:
        return self.hbm_bw_bytes_s / 1e9

    @property
    def read_only_bw_gbs(self) -> float | None:
        return self.read_only_bw_bytes_s / 1e9 if self.read_only_bw_bytes_s else None

    @property
    def read_write_bw_gbs(self) -> float | None:
        return self.read_write_bw_bytes_s / 1e9 if self.read_write_bw_bytes_s else None

    @property
    def tc_tflops(self) -> float | None:
        return self.tc_flops_s / 1e12 if self.tc_flops_s else None

    def bandwidth_for(self, anchor: str = "auto") -> tuple[float, str]:
        """Resolve bandwidth (bytes/s) for a given anchor mode."""
        if anchor == "read_only" and self.read_only_bw_bytes_s:
            return self.read_only_bw_bytes_s, "read_only"
        if anchor == "read_write" and self.read_write_bw_bytes_s:
            return self.read_write_bw_bytes_s, "read_write"
        return self.hbm_bw_bytes_s, "primary"

    def ridge_point(self) -> float | None:
        """FLOP/byte where the memory and compute roofs cross. Below it an op is
        memory-bound; above it, compute-bound. None when the compute peak is
        unknown (then everything is judged against the memory roof)."""
        if not self.tc_flops_s:
            return None
        return self.tc_flops_s / self.hbm_bw_bytes_s


def nominal_peaks() -> Peaks:
    return Peaks(NOMINAL_HBM_BYTES_S, None, "nominal",
                 {"hbm_tb_s": NOMINAL_HBM_TB_S, "bw_frac": NOMINAL_BW_FRAC},
                 backend="nominal")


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
        "copy": (lambda: c.copy_(a), 2 * n_bytes),          # read a, write c (read+write)
        "triad": (lambda: torch.add(a, b, alpha=2.0, out=c), 3 * n_bytes),  # read a,b write c (read+write)
        "sum_ro": (lambda: torch.sum(a), n_bytes),          # read-only reduction anchor
    }
    per = {}
    best_rw = 0.0
    best_ro = 0.0
    for name, (fn, moved) in kernels.items():
        t = _time_cuda(fn, iters)
        gbs = moved / t / 1e9
        per[name + "_gbs"] = round(gbs, 1)
        if name == "sum_ro":
            best_ro = max(best_ro, gbs)
        else:
            best_rw = max(best_rw, gbs)
    best = max(best_rw, best_ro)
    per["read_write_gbs"] = round(best_rw, 1)
    per["read_only_gbs"] = round(best_ro, 1)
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


def _measure_mlx_peaks(gib: float = 2.0, matmul_size: int = 4096, iters: int = 5) -> Peaks:
    """Measure dual-anchor bandwidth (read-only + read-write), bf16 matmul, and dispatch floor on Apple Silicon via MLX."""
    import platform
    import re
    import subprocess
    import time
    import mlx.core as mx

    def _best_s(fn, rounds: int = iters, inner: int = 1) -> float:
        warm = fn()
        mx.eval(warm)
        mx.synchronize()
        best = float("inf")
        for _ in range(rounds):
            outs = [fn() for _ in range(inner)]
            t0 = time.perf_counter()
            mx.eval(outs)
            mx.synchronize()
            best = min(best, (time.perf_counter() - t0) / inner)
        return best

    cols = 32768
    rows = max(1, int(gib * (1 << 30) / 2 / cols))
    x = mx.ones((rows, cols), dtype=mx.bfloat16)
    mx.eval(x)
    n_bytes = int(x.nbytes)

    t_rw = _best_s(lambda: -x)
    t_ro_sum = _best_s(lambda: mx.sum(x))
    t_ro_row = _best_s(lambda: mx.sum(x, axis=-1))
    rw_bw = (2 * n_bytes) / t_rw
    ro_bw = max(n_bytes / t_ro_sum, n_bytes / t_ro_row)
    del x

    a = mx.random.normal((matmul_size, matmul_size)).astype(mx.bfloat16)
    b = mx.random.normal((matmul_size, matmul_size)).astype(mx.bfloat16)
    mx.eval(a, b)
    t_mm = _best_s(lambda: a @ b, inner=4)
    tc_flops = (2.0 * (matmul_size ** 3)) / t_mm
    del a, b

    tiny = mx.ones((64,), dtype=mx.bfloat16)
    mx.eval(tiny)
    t_tiny = _best_s(lambda: tiny + tiny, rounds=5, inner=64)
    t0_us = round(t_tiny * 1e6, 2)
    del tiny
    mx.clear_cache()

    chip = platform.machine()
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if out.returncode == 0 and out.stdout.strip():
            chip = out.stdout.strip()
    except OSError:
        pass
    slug = re.sub(r"[^a-z0-9]+", "", chip.lower()) or "apple_silicon"
    primary = max(ro_bw, rw_bw)
    detail = {
        "dtype": "bfloat16",
        "backend": "mlx",
        "chip": chip,
        "copy_neg_gbs": round(rw_bw / 1e9, 1),
        "read_write_gbs": round(rw_bw / 1e9, 1),
        "sum_ro_gbs": round((n_bytes / t_ro_sum) / 1e9, 1),
        "rowsum_ro_gbs": round((n_bytes / t_ro_row) / 1e9, 1),
        "read_only_gbs": round(ro_bw / 1e9, 1),
        f"gemm_{matmul_size}_tflops": round(tc_flops / 1e12, 1),
        "dispatch_overhead_us": t0_us,
    }
    return Peaks(
        hbm_bw_bytes_s=primary,
        tc_flops_s=tc_flops,
        source=f"measured:{slug}",
        detail=detail,
        read_only_bw_bytes_s=ro_bw,
        read_write_bw_bytes_s=rw_bw,
        dispatch_overhead_us=t0_us,
        backend="mlx",
    )


def _measure_mps_peaks(gib: float = 1.0, matmul_size: int = 4096, iters: int = 10) -> Peaks:
    """Measure achievable bandwidth and matmul peaks on Apple Silicon via PyTorch MPS."""
    import platform
    import re
    import time
    import torch

    def _best_mps(fn, rounds: int = iters) -> float:
        for _ in range(3):
            fn()
        torch.mps.synchronize()
        best = float("inf")
        for _ in range(rounds):
            t0 = time.perf_counter()
            fn()
            torch.mps.synchronize()
            best = min(best, time.perf_counter() - t0)
        return best

    dtype = torch.float16
    numel = int(gib * (1 << 30) / 2)
    n_bytes = numel * 2
    a = torch.ones(numel, dtype=dtype, device="mps")
    c = torch.empty_like(a)
    torch.mps.synchronize()
    t_rw = _best_mps(lambda: c.copy_(a))
    t_ro = _best_mps(lambda: torch.sum(a))
    rw_bw = (2 * n_bytes) / t_rw
    ro_bw = n_bytes / t_ro
    del a, c

    x = torch.randn(matmul_size, matmul_size, dtype=dtype, device="mps")
    y = torch.randn(matmul_size, matmul_size, dtype=dtype, device="mps")
    torch.mps.synchronize()
    t_mm = _best_mps(lambda: torch.matmul(x, y))
    tc_flops = (2.0 * (matmul_size ** 3)) / t_mm
    del x, y
    torch.mps.empty_cache()

    slug = re.sub(r"[^a-z0-9]+", "", platform.machine().lower()) + "_mps"
    primary = max(ro_bw, rw_bw)
    return Peaks(
        hbm_bw_bytes_s=primary,
        tc_flops_s=tc_flops,
        source=f"measured:{slug}",
        detail={
            "dtype": "float16",
            "backend": "mps",
            "read_write_gbs": round(rw_bw / 1e9, 1),
            "read_only_gbs": round(ro_bw / 1e9, 1),
            f"gemm_{matmul_size}_tflops": round(tc_flops / 1e12, 1),
        },
        read_only_bw_bytes_s=ro_bw,
        read_write_bw_bytes_s=rw_bw,
        backend="mps",
    )


def measure_peaks(device="cuda", dtype=None, gib: float = 2.0) -> Peaks:
    """Measure achievable peaks on this host (supports CUDA, MLX, and MPS)."""
    if device == "mlx":
        return _measure_mlx_peaks(gib=gib)
    if device == "mps":
        return _measure_mps_peaks(gib=min(gib, 1.0))

    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = None
        except ImportError:
            device = None
        if device is None:
            try:
                import mlx.core  # noqa: F401
                return _measure_mlx_peaks(gib=gib)
            except ImportError:
                pass
            try:
                import torch
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    return _measure_mps_peaks(gib=min(gib, 1.0))
            except ImportError:
                pass
            raise SystemExit("measure_peaks needs a CUDA, MLX, or MPS accelerator.")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("measure_peaks needs a CUDA device (or pass device='auto'|'mlx'|'mps').")
    dtype = dtype or torch.bfloat16
    bw, bw_detail = measure_hbm_bw(device, dtype, gib=gib)
    tc, tc_detail = measure_tc_tflops(device, dtype)
    tiny = torch.ones(64, dtype=dtype, device=device)
    t0_us = round(_time_cuda(lambda: torch.add(tiny, tiny), iters=50) * 1e6, 2)
    del tiny
    slug = _device_slug()
    ro_bw = bw_detail.get("read_only_gbs")
    rw_bw = bw_detail.get("read_write_gbs")
    return Peaks(
        bw,
        tc,
        f"measured:{slug}",
        {
            "dtype": str(dtype).replace("torch.", ""),
            "backend": "cuda",
            **bw_detail,
            **tc_detail,
            "dispatch_overhead_us": t0_us,
            "nominal_hbm_gbs": NOMINAL_HBM_TB_S * 1e3,
            "bw_vs_nominal": round(bw / (NOMINAL_HBM_TB_S * 1e12), 3),
        },
        read_only_bw_bytes_s=(ro_bw * 1e9) if ro_bw else None,
        read_write_bw_bytes_s=(rw_bw * 1e9) if rw_bw else None,
        dispatch_overhead_us=t0_us,
        backend="cuda",
    )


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
    resolved_slug = slug or (
        peaks.source.split(":", 1)[1] if peaks.source.startswith("measured:") else _device_slug()
    )
    p = calib_path(calib_dir, resolved_slug)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "slug": resolved_slug,
        "backend": peaks.backend,
        "hbm_bw_bytes_s": peaks.hbm_bw_bytes_s,
        "hbm_bw_gbs": round(peaks.hbm_bw_gbs, 1),
        "read_only_bw_bytes_s": peaks.read_only_bw_bytes_s,
        "read_only_bw_gbs": round(peaks.read_only_bw_gbs, 1) if peaks.read_only_bw_gbs else None,
        "read_write_bw_bytes_s": peaks.read_write_bw_bytes_s,
        "read_write_bw_gbs": round(peaks.read_write_bw_gbs, 1) if peaks.read_write_bw_gbs else None,
        "dispatch_overhead_us": peaks.dispatch_overhead_us,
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
            return Peaks(
                float(d["hbm_bw_bytes_s"]),
                tc,
                d.get("source", f"measured:{d.get('slug', '?')}"),
                d.get("detail", {}),
                read_only_bw_bytes_s=d.get("read_only_bw_bytes_s"),
                read_write_bw_bytes_s=d.get("read_write_bw_bytes_s"),
                dispatch_overhead_us=d.get("dispatch_overhead_us"),
                backend=d.get("backend", "cuda"),
            )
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


def classify_attainable(
    flops,
    bytes_,
    ms: float,
    peaks: Peaks,
    *,
    dispatches: int = 0,
    bw_anchor: str = "auto",
    parallelism_floor_ms: float | None = None,
) -> dict:
    """Place one op on a dispatch-aware, parallelism-aware attainable roofline.

    Unlike naive byte-roofline ``classify()``, this accounts for:
      * read-only vs read-write bandwidth anchor selection;
      * fixed per-dispatch launch floor ``dispatches * t0``;
      * explicit parallelism-limited bounds (e.g., sparse routed MoE experts).
    """
    bw_bytes_s, anchor_used = peaks.bandwidth_for(bw_anchor)
    scoped_peaks = Peaks(
        hbm_bw_bytes_s=bw_bytes_s,
        tc_flops_s=peaks.tc_flops_s,
        source=peaks.source,
        detail=peaks.detail,
        read_only_bw_bytes_s=peaks.read_only_bw_bytes_s,
        read_write_bw_bytes_s=peaks.read_write_bw_bytes_s,
        dispatch_overhead_us=peaks.dispatch_overhead_us,
        backend=peaks.backend,
    )
    base = classify(flops, bytes_, ms, scoped_peaks)
    byte_compute_floor = base["roofline_ms"] or 0.0
    dispatch_floor = (
        (dispatches * peaks.dispatch_overhead_us / 1e3)
        if (dispatches > 0 and peaks.dispatch_overhead_us)
        else 0.0
    )
    dispatch_aware = byte_compute_floor + dispatch_floor
    para_floor = float(parallelism_floor_ms) if parallelism_floor_ms is not None else 0.0

    if para_floor > dispatch_aware:
        attainable_ms = para_floor
        regime = "parallelism_limited"
    elif dispatch_floor > byte_compute_floor and dispatch_floor > 0:
        attainable_ms = dispatch_aware
        regime = "dispatch_limited"
    else:
        attainable_ms = dispatch_aware if dispatch_aware > 0 else None
        regime = base["bound"] or "unknown"

    base["bw_anchor"] = anchor_used
    base["dispatch_floor_ms"] = round(dispatch_floor, 5)
    base["attainable_ms"] = round(attainable_ms, 5) if attainable_ms is not None else None
    base["floor_regime"] = regime
    if attainable_ms and ms:
        base["attainable_pct"] = round(min(attainable_ms / ms, 2.0) * 100.0, 2)
        base["attainable_headroom"] = round(ms / attainable_ms, 2)
        base["recoverable_ms"] = round(max(0.0, ms - attainable_ms), 5)
    else:
        base["attainable_pct"] = None
        base["attainable_headroom"] = None
        base["recoverable_ms"] = None
    return base


def build_headroom_ledger(
    reference_ms: float,
    ops: list[dict],
    peaks: Peaks,
    *,
    unit: str = "step",
    gpu_busy_ms: float | None = None,
    idle_overhead_ms: float | None = None,
    constraint_tax_pct: float | None = None,
    constraint_note: str | None = None,
) -> dict:
    """Build a conserved 4-bucket headroom ledger consumable by ``campaign advise --headroom``.

    Buckets sum to ``reference_ms``:
      ``physical_floor_ms + kernel_excess_ms + idle_overhead_ms + unattributed_ms == reference_ms``.
    """
    if reference_ms <= 0:
        raise ValueError("reference_ms must be > 0")
    classified = []
    floor_sum = 0.0
    measured_ops_sum = 0.0
    for item in ops:
        ms = float(item["measured_ms"])
        measured_ops_sum += ms
        c = classify_attainable(
            item.get("flops"),
            item.get("bytes"),
            ms,
            peaks,
            dispatches=int(item.get("dispatches") or 0),
            bw_anchor=str(item.get("bw_anchor") or "auto"),
            parallelism_floor_ms=item.get("parallelism_floor_ms"),
        )
        att = c["attainable_ms"] if c["attainable_ms"] is not None else ms
        floor_sum += att
        rec = max(0.0, ms - att)
        classified.append({
            "name": str(item["name"]),
            "measured_ms": round(ms, 4),
            "attainable_ms": round(att, 4),
            "recoverable_ms": round(rec, 4),
            "share_pct": round(ms / reference_ms * 100.0, 2),
            "floor_regime": c["floor_regime"],
            "bw_anchor": c["bw_anchor"],
        })

    busy = float(gpu_busy_ms) if gpu_busy_ms is not None else measured_ops_sum
    idle = (
        float(idle_overhead_ms)
        if idle_overhead_ms is not None
        else max(0.0, reference_ms - busy)
    )
    kernel_excess = max(0.0, busy - floor_sum)
    unattributed = reference_ms - (floor_sum + kernel_excess + idle)
    top_levers = sorted(classified, key=lambda r: r["recoverable_ms"], reverse=True)
    if idle > 0:
        top_levers.append({
            "name": "host_or_gpu_idle",
            "measured_ms": round(idle, 4),
            "attainable_ms": 0.0,
            "recoverable_ms": round(idle, 4),
            "share_pct": round(idle / reference_ms * 100.0, 2),
            "floor_regime": "idle",
            "bw_anchor": "n/a",
        })
        top_levers.sort(key=lambda r: r["recoverable_ms"], reverse=True)

    return {
        "schema": "enginetailor.headroom.ledger.v1",
        "unit": unit,
        "peaks_source": peaks.source,
        "backend": peaks.backend,
        "reference_ms": round(reference_ms, 4),
        "physical_floor_ms": round(floor_sum, 4),
        "kernel_excess_ms": round(kernel_excess, 4),
        "idle_overhead_ms": round(idle, 4),
        "unattributed_ms": round(unattributed, 4),
        "attainable_pct": round(floor_sum / reference_ms * 100.0, 2),
        "gpu_busy_pct": round(busy / reference_ms * 100.0, 2),
        "constraint_tax_pct": (
            round(float(constraint_tax_pct), 2) if constraint_tax_pct is not None else None
        ),
        "constraint_note": constraint_note,
        "ops": classified,
        "top_levers": top_levers[:6],
    }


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


# --- CLI: `python -m enginetailor.roofline calibrate|show|ledger` --------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Device roofline: measure achievable peaks and build headroom ledgers.")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("calibrate", help="measure dual-anchor BW + matmul TFLOPs + dispatch floor on this box")
    c.add_argument("--out", default="runs/calibrate", help="calibration dir (default runs/calibrate)")
    c.add_argument("--gib", type=float, default=2.0, help="streaming sweep buffer size (GiB)")
    c.add_argument("--backend", choices=["auto", "cuda", "mlx", "mps"], default="auto",
                   help="accelerator backend (default auto: cuda -> mlx -> mps)")
    sub.add_parser("show", help="print the loaded peaks (measured spec or nominal fallback)")
    ld = sub.add_parser("ledger", help="build a conserved headroom_ledger.json from a JSON op spec")
    ld.add_argument("--spec", required=True, help="JSON spec with reference_ms, ops[], and optional peaks/constraint_tax_pct")
    ld.add_argument("--peaks", default=None, help="optional calibrated peaks JSON path")
    ld.add_argument("--out", required=True, help="output headroom_ledger.json path")
    args = ap.parse_args(argv)

    if args.cmd == "calibrate":
        print(f"calibrating device peaks (backend={args.backend}, gib={args.gib}) ...")
        peaks = measure_peaks(device=args.backend, gib=args.gib)
        path = save_peaks(peaks, args.out)
        print(f"  backend       : {peaks.backend} ({peaks.source})")
        print(f"  primary BW    : {peaks.hbm_bw_gbs:8.1f} GB/s achievable")
        if peaks.read_only_bw_gbs and peaks.read_write_bw_gbs:
            print(f"  dual anchors  : read-only {peaks.read_only_bw_gbs:.1f} GB/s | read+write {peaks.read_write_bw_gbs:.1f} GB/s")
        print(f"  matmul peak   : {peaks.tc_tflops:8.1f} TFLOP/s achievable"
              if peaks.tc_tflops else "  matmul peak   : (unmeasured)")
        if peaks.dispatch_overhead_us is not None:
            print(f"  dispatch t0   : {peaks.dispatch_overhead_us:8.2f} us")
        if peaks.ridge_point():
            print(f"  ridge point   : {peaks.ridge_point():8.1f} FLOP/byte "
                  f"(below = memory-bound, above = compute-bound)")
        print(f"  -> {path}")
    elif args.cmd == "ledger":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if args.peaks:
            d = json.loads(Path(args.peaks).read_text(encoding="utf-8"))
            peaks = Peaks(
                float(d["hbm_bw_bytes_s"]),
                d.get("tc_flops_s"),
                d.get("source", "measured:file"),
                d.get("detail", {}),
                read_only_bw_bytes_s=d.get("read_only_bw_bytes_s"),
                read_write_bw_bytes_s=d.get("read_write_bw_bytes_s"),
                dispatch_overhead_us=d.get("dispatch_overhead_us"),
                backend=d.get("backend", "cuda"),
            )
        elif isinstance(spec.get("peaks"), dict):
            d = spec["peaks"]
            peaks = Peaks(
                float(d["hbm_bw_bytes_s"]),
                d.get("tc_flops_s"),
                d.get("source", "measured:spec"),
                d.get("detail", {}),
                read_only_bw_bytes_s=d.get("read_only_bw_bytes_s"),
                read_write_bw_bytes_s=d.get("read_write_bw_bytes_s"),
                dispatch_overhead_us=d.get("dispatch_overhead_us"),
                backend=d.get("backend", "cuda"),
            )
        else:
            peaks = load_peaks()
        ledger = build_headroom_ledger(
            reference_ms=float(spec["reference_ms"]),
            ops=list(spec.get("ops") or []),
            peaks=peaks,
            unit=str(spec.get("unit") or "step"),
            gpu_busy_ms=spec.get("gpu_busy_ms"),
            idle_overhead_ms=spec.get("idle_overhead_ms"),
            constraint_tax_pct=spec.get("constraint_tax_pct"),
            constraint_note=spec.get("constraint_note"),
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(f"wrote headroom ledger -> {out_path} (attainable={ledger['attainable_pct']}%, floor={ledger['physical_floor_ms']}ms/{ledger['reference_ms']}ms)")
    else:  # show / default
        peaks = load_peaks()
        print(f"source     : {peaks.source} ({peaks.backend})")
        print(f"HBM BW     : {peaks.hbm_bw_gbs:.1f} GB/s")
        if peaks.read_only_bw_gbs and peaks.read_write_bw_gbs:
            print(f"anchors    : RO={peaks.read_only_bw_gbs:.1f} GB/s | RW={peaks.read_write_bw_gbs:.1f} GB/s")
        print(f"matmul peak: {peaks.tc_tflops:.1f} TFLOP/s" if peaks.tc_tflops else "matmul peak: (unknown — run calibrate)")
        if peaks.dispatch_overhead_us is not None:
            print(f"dispatch t0: {peaks.dispatch_overhead_us:.2f} us")
        if peaks.ridge_point():
            print(f"ridge      : {peaks.ridge_point():.1f} FLOP/byte")


if __name__ == "__main__":
    main()
