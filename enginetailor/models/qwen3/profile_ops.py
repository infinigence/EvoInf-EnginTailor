"""Per-operator bottleneck profiler -- which op to optimize next, and how far it is
from its roofline. The deeper sibling of `profile.py`.

    python -m enginetailor.models.qwen3.profile_ops [--regime decode|prefill|both]
                                      [--prefill-len N] [--emit-task] [--calibrate]
                                      [--peak-tflops T] [--device-spec P] [--out DIR]

`profile.py` answers "is the whole decode step launch-bound?" (yes -> CUDA graph).
Once you're past that -- the SM103 graph path is ~5 ms/tok, still ~4-5x off the
~1.1-1.6 ms/tok roofline floor -- the next question is *which operator* eats the
time and *how much is recoverable*. This tool answers that:

  1. Attribute real GPU kernel time to named op-roles (qkv_proj, o_proj, gate_up,
     down, attn.core, rmsnorm, rope, lm_head, ...) WITHOUT touching the oracle.
     We label the op entry points (`linear`, the norms, rope, sdpa) with
     `torch.profiler.record_function` by MONKEYPATCH in this process only -- the
     `model.py` on disk stays byte-for-byte the sacred oracle -- and tell qkv from
     o_proj from lm_head by the *identity of the weight tensor* each `linear` call
     receives. Then we read the Kineto trace and attribute each GPU kernel to the
     annotation whose CPU thread launched it (correlation id). That is the only
     honest per-op split on a launch-bound path: per-region wall time is ~all GPU
     *idle*, so only summed kernel durations are GPU-busy.
     (Stack attribution -- SGLang's `record_function` read back by source line --
     was the first design, but `with_stack=True` records no Python frames on this
     torch build, so we attribute by weight identity + correlation instead.)
  2. Put each op on the classic roofline (`enginetailor.roofline`), against peaks
     MEASURED on this box (`--calibrate`, else NOMINAL): arithmetic intensity, the
     ridge point, the bound class *at its operating point*, the roofline floor, %
     of peak reached, and `headroom = measured / roofline`. The projection GEMMs
     rank by weight-bytes-vs-BW (reconciling against 8.823 GB) and attn.core by its
     KV-cache bytes — so the one op that moves no weights is no longer invisible.
  3. Rank by recoverable time as a share of the step (measured - roofline, biggest
     first — bounded by each op's share so a loose floor can't manufacture a phantom
     win), write a machine-readable artifact (runs/profile/<slug>/) plus a
     dependency-free SVG roofline chart, and -- with --emit-task -- draft a
     tasks/<slug>-<role>.md from TEMPLATE.md for the top roofline-bearing op. It
     writes the task file; it never dispatches. A human reviews and spawns it.

Per-layer note: the 36 decoder layers are identical in shape, so layer i ~= layer
j to within noise -- the informative axis is the op-ROLE within a layer, summed
across all 36. Decode attribution runs the graph body eagerly (pre-capture): the
per-op GPU-busy split is identical under the graph, which only removes the launch
gaps *between* kernels, not the kernels themselves.

This is a JUDGE (measurement infra), like profile.py: it never edits the oracle
and never decides acceptance -- the gate still does that.

SCOPE (don't over-conclude from this tool): it attributes GPU-BUSY time only.
It cannot see the wall-vs-busy gap (host syncs, replay-call overhead, scheduling)
-- on a path where wall >> GPU-busy, the biggest lever may live entirely outside
this report. Close the wall ledger first (wall = replay + feedback + host; see
tasks/qwen3-4b-sm103-anchor-gap.md step 0), then use this to spend the busy part.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

from enginetailor.models.qwen3 import model as M
from enginetailor import roofline as R
from enginetailor.models.qwen3.gate import _manifest
from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3

# The roofline peaks (achievable HBM BW + bf16 TFLOPs) and the per-op
# classification live in `enginetailor.roofline` (imported as R) — one source of
# truth for both the NOMINAL fallback (docs/CALIBRATION.md §2) and the MEASURED
# spec written by `roofline calibrate` / `profile_ops --calibrate`.

# Ops whose byte/FLOP cost is negligible -- their measured time is dominated by
# launch + kernel-fixed overhead, not by moving data. Roofline headroom is not
# the right lens for these; we tag them so the ranking doesn't chase a phantom.
OVERHEAD_ROLES = {"rmsnorm", "attn.qk_norm", "rope", "mlp.act", "embed",
                  "final_norm", "other"}


# --- op-role attribution: monkeypatch labels + trace correlation --------------
def _weight_role_map(model):
    """id(weight tensor) -> op-role, so a wrapped `linear(x, w)` knows which
    projection it is (qkv / o_proj / gate_up / down / lm_head) from `w` alone."""
    wid = {}
    for t in model.qkv_w:
        wid[id(t)] = "attn.qkv_proj"
    for t in model.gate_up_w:
        wid[id(t)] = "mlp.gate_up"
    for name, t in model.w.items():
        if name.endswith("self_attn.o_proj.weight"):
            wid[id(t)] = "attn.o_proj"
        elif name.endswith("mlp.down_proj.weight"):
            wid[id(t)] = "mlp.down"
        elif name == "lm_head.weight":
            wid[id(t)] = "lm_head"
    return wid


class _Attribution:
    """Install `record_function("op::<role>")` labels around the op entry points by
    monkeypatch (this process only), then restore on exit. Covers both the eager
    `forward` (prefill: module-level `rmsnorm`/`apply_rope`, `self._attn` -> sdpa)
    and `forward_static` (decode: `self._norm`/`self._add_norm`, sdpa)."""

    def __init__(self, model):
        self.model = model
        self.wid = _weight_role_map(model)
        self.hd = model.head_dim
        self._undo = []

    def _norm_role(self, weight):
        # q/k norm weights are (head_dim,); layernorms are (hidden,).
        return "attn.qk_norm" if weight.shape[-1] == self.hd else "rmsnorm"

    def __enter__(self):
        from torch.profiler import record_function
        wid, hd = self.wid, self.hd

        def wrap(role, fn, *a, **k):
            with record_function("op::" + role):
                return fn(*a, **k)

        # module-level functions
        o_linear = M.linear
        M.linear = lambda x, w: wrap(wid.get(id(w), "linear.other"), o_linear, x, w)
        self._undo.append(lambda: setattr(M, "linear", o_linear))

        o_rope = M.apply_rope
        M.apply_rope = lambda *a, **k: wrap("rope", o_rope, *a, **k)
        self._undo.append(lambda: setattr(M, "apply_rope", o_rope))

        o_rms = M.rmsnorm  # used by the eager `forward` (prefill) path
        M.rmsnorm = lambda x, w, eps: wrap(self._norm_role(w), o_rms, x, w, eps)
        self._undo.append(lambda: setattr(M, "rmsnorm", o_rms))

        # instance norm hooks used by forward_static (decode)
        o_n = self.model._norm
        self.model._norm = lambda x, w, eps: wrap(self._norm_role(w), o_n, x, w, eps)
        self._undo.append(lambda: setattr(self.model, "_norm", o_n))
        o_an = self.model._add_norm
        self.model._add_norm = lambda d, r, w, eps: wrap(self._norm_role(w), o_an, d, r, w, eps)
        self._undo.append(lambda: setattr(self.model, "_add_norm", o_an))

        # activation + attention
        o_silu = F.silu
        F.silu = lambda *a, **k: wrap("mlp.act", o_silu, *a, **k)
        self._undo.append(lambda: setattr(F, "silu", o_silu))
        o_sdpa = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = lambda *a, **k: wrap("attn.core", o_sdpa, *a, **k)
        self._undo.append(lambda: setattr(F, "scaled_dot_product_attention", o_sdpa))

        # best-effort: FlashInfer decode path (only if that backend is selected)
        try:
            from enginetailor.backends import attention as _abe
            if hasattr(_abe, "FlashInferDecodeSession"):
                o_run = _abe.FlashInferDecodeSession.run
                _abe.FlashInferDecodeSession.run = \
                    lambda self, *a, **k: wrap("attn.core", o_run, self, *a, **k)
                self._undo.append(
                    lambda: setattr(_abe.FlashInferDecodeSession, "run", o_run))
        except Exception:  # noqa: BLE001 — attribution is best-effort, never fatal
            pass
        return self

    def __exit__(self, *exc):
        for undo in reversed(self._undo):
            undo()
        return False


def _corr(e):
    a = e.get("args", {})
    return a.get("correlation", a.get("External id", a.get("Ext id")))


def attribute_trace(trace_path, steps):
    """Read a Kineto chrome trace and attribute each GPU kernel's duration to the
    `op::` annotation whose CPU thread launched it (via correlation id). Returns
    (per_role_ms, total_ms, coverage). Each kernel is counted once -> no double
    count; coverage < 1 is the honest unattributed remainder (embed gather, KV
    index_copy_, cos/sin, argmax), surfaced rather than hidden."""
    data = json.load(open(trace_path))
    evs = data["traceEvents"]
    anns = [e for e in evs if e.get("cat") == "user_annotation"
            and str(e.get("name", "")).startswith("op::")]
    kernels = [e for e in evs if e.get("cat") == "kernel"]
    launch = {}
    for e in evs:
        if e.get("cat") in ("cuda_runtime", "cuda_driver", "runtime"):
            c = _corr(e)
            if c is not None:
                launch[c] = e
    by_tid = defaultdict(list)
    for a in anns:
        by_tid[a["tid"]].append(a)
    for tid in by_tid:
        by_tid[tid].sort(key=lambda x: x["ts"])

    def role_at(ts, tid):
        role = None
        for a in by_tid.get(tid, []):
            if a["ts"] <= ts <= a["ts"] + a.get("dur", 0):
                role = a["name"][4:]  # innermost containing range wins
        return role

    per = defaultdict(float)
    total = 0.0
    for k in kernels:
        dur = k.get("dur", 0)
        total += dur
        lo = launch.get(_corr(k))
        role = role_at(lo["ts"], lo["tid"]) if lo else None
        per[role or "other"] += dur
    per_ms = {r: v / 1e3 / steps for r, v in per.items()}
    total_ms = total / 1e3 / steps
    attributed = sum(v for r, v in per_ms.items() if r != "other")
    coverage = attributed / total_ms if total_ms else 0.0
    return per_ms, total_ms, coverage


# --- roofline model -----------------------------------------------------------
def _weight_bytes_by_role(model):
    """Bytes each op-role reads from HBM per full forward (all layers summed),
    built from the model's ACTUAL tensors so the total reconciles with 8.823 GB."""
    w = model.w
    elem = model.dtype.itemsize
    by = defaultdict(float)
    by["attn.qkv_proj"] += sum(t.numel() for t in model.qkv_w) * elem
    by["mlp.gate_up"] += sum(t.numel() for t in model.gate_up_w) * elem
    for name, t in w.items():
        nb = t.numel() * elem
        if name.endswith("self_attn.o_proj.weight"):
            by["attn.o_proj"] += nb
        elif name.endswith("mlp.down_proj.weight"):
            by["mlp.down"] += nb
        elif name.endswith("q_norm.weight") or name.endswith("k_norm.weight"):
            by["attn.qk_norm"] += nb
        elif name.endswith("input_layernorm.weight") or name.endswith("post_attention_layernorm.weight"):
            by["rmsnorm"] += nb
        elif name == "model.norm.weight":
            by["rmsnorm"] += nb  # final norm folds into the rmsnorm role
        elif name == "lm_head.weight":
            by["lm_head"] += nb
        elif name == "model.embed_tokens.weight":
            by["embed"] += t.shape[-1] * elem  # decode gathers ONE row
    return by


def _flops_by_role(model, T):
    """GEMM FLOPs per role for T tokens (2*T*in*out, weight shape (out,in)). Valid
    in BOTH regimes: T=1 for a decode matvec (-> AI≈1, memory-bound), T=prefill_len
    for a prefill GEMM (-> AI≈T, compute-bound past the ridge)."""
    by = defaultdict(float)
    for t in model.qkv_w:
        by["attn.qkv_proj"] += 2 * T * t.shape[1] * t.shape[0]
    for t in model.gate_up_w:
        by["mlp.gate_up"] += 2 * T * t.shape[1] * t.shape[0]
    for name, t in model.w.items():
        if name.endswith("self_attn.o_proj.weight"):
            by["attn.o_proj"] += 2 * T * t.shape[1] * t.shape[0]
        elif name.endswith("mlp.down_proj.weight"):
            by["mlp.down"] += 2 * T * t.shape[1] * t.shape[0]
        elif name == "lm_head.weight":
            by["lm_head"] += 2 * T * t.shape[1] * t.shape[0]
    return by


def _attn_flops_bytes(model, regime, T, context_len):
    """FLOPs and DRAM bytes for the attention core (attn.core), summed over layers.
    This is the op the weight-GEMM accounting can't see — it moves no weights.

    Decode (T=1): memory-bound — the step reads the whole KV cache for `context_len`
    past tokens (K and V, n_kv heads); FLOPs are the small QK^T + softmax·V over the
    context (AI ≈ n_heads/n_kv). Prefill (T tokens, causal): compute-bound — the ~T²
    pair work dominates; bytes are the Q/K/V activation traffic (an estimate — past
    the ridge the compute roof sets the floor, so byte precision barely matters)."""
    L, H, KV, d = model.n_layers, model.n_heads, model.n_kv, model.head_dim
    elem = model.dtype.itemsize
    if regime == "decode":
        ctx = max(int(context_len), 1)
        kv_bytes = L * 2 * KV * d * elem * ctx           # read all K and V for the context
        flops = L * 4 * ctx * H * d                       # QK^T + attn·V over ctx keys
        return flops, kv_bytes
    flops = L * 2 * T * T * H * d                          # causal QK^T + attn·V (~½ the T² pairs)
    act_bytes = L * T * (H + 2 * KV) * d * elem            # read Q,K,V activations (rough)
    return flops, act_bytes


def build_records(per_role_ms, total_ms, regime, model, T, peaks, context_len):
    """Attribute each op-role onto the roofline (`roofline.classify`) against the
    GROUNDED `peaks`. Every op that moves data — the projection GEMMs AND the
    attention core — gets an arithmetic intensity, a bound class at its operating
    point, the roofline floor, % of peak reached, and recoverable headroom. Overhead
    roles (norms/rope/…) are launch-bound: no roofline, ranked by raw share."""
    weight_bytes = _weight_bytes_by_role(model)
    flops_gemm = _flops_by_role(model, T)                       # T=1 for decode
    attn_flops, attn_bytes = _attn_flops_bytes(model, regime, T, context_len)
    recs = []
    for role, ms in per_role_ms.items():
        share = ms / total_ms * 100 if total_ms else 0.0
        if role in OVERHEAD_ROLES:
            recs.append({
                "role": role, "regime": regime, "measured_ms": round(ms, 5),
                "share_pct": round(share, 2), "bytes": None, "flops": None,
                "bound_class": "launch/overhead", "arithmetic_intensity": None,
                "ridge_point": None, "roofline_ms": None, "pct_of_peak": None,
                "headroom": None, "achieved_gbps": None, "achieved_tflops": None,
                # no roofline floor -> unknown recoverable; rank by raw share.
                "recoverable_share_pct": round(share, 2),
            })
            continue
        if role == "attn.core":
            fl, by = attn_flops, attn_bytes
        else:                                                   # a projection GEMM / lm_head
            fl, by = flops_gemm.get(role, 0.0), weight_bytes.get(role, 0.0)
        cls = R.classify(fl or None, by or None, ms, peaks)
        pct = cls["pct_of_peak"]
        # Rank by RECOVERABLE TIME as a % of the step = share x (1 - pct_of_peak) =
        # (measured - roofline)/total. Bounded by the op's own share, so a loose
        # floor (e.g. short-context attention, latency-bound) can't manufacture a
        # phantom win the way share x unbounded-headroom did.
        recoverable = share * (1 - pct) if pct is not None else share
        recs.append({
            "role": role, "regime": regime,
            "measured_ms": round(ms, 5), "share_pct": round(share, 2),
            "bytes": by or None, "flops": fl or None,
            "bound_class": cls["bound"] or "n/a",
            "arithmetic_intensity": cls["arithmetic_intensity"],
            "ridge_point": cls["ridge_point"],
            "roofline_ms": cls["roofline_ms"],
            "pct_of_peak": pct,
            "headroom": cls["headroom"],
            "achieved_gbps": cls["achieved_gbps"],
            "achieved_tflops": cls["achieved_tflops"],
            "recoverable_share_pct": round(recoverable, 2),
        })
    recs.sort(key=lambda r: -r["recoverable_share_pct"])
    return recs


def top_target(recs):
    """The headline op for the print + the drafted task: the highest-recoverable
    role that actually HAS a roofline (a data-moving GEMM / attention), so the task
    is a roofline-closing target. Launch/overhead roles are skipped here — they have
    no roofline floor and are addressed by fusion / the CUDA graph, a different
    playbook — but they still appear, ranked, in the full table. Falls back to the
    top-ranked role if nothing has a roofline."""
    return next((r for r in recs if r.get("roofline_ms")), recs[0] if recs else None)


# --- profiling runs -----------------------------------------------------------
def _profile_and_attribute(model, run_step, steps):
    """Run `run_step()` `steps` times under the profiler with op labels installed,
    export the trace, and attribute kernels to roles."""
    from torch.profiler import ProfilerActivity, profile

    tf = os.path.join(tempfile.gettempdir(), f"enginetailor_trace_{os.getpid()}.json")
    with _Attribution(model):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                run_step()
            torch.cuda.synchronize()
        prof.export_chrome_trace(tf)
    try:
        return attribute_trace(tf, steps)
    finally:
        try:
            os.remove(tf)
        except OSError:
            pass


def profile_decode(model, n_prefill=128, steps=10):
    """Attribute one eager decode step (forward_static, the graph body run
    pre-capture). Mirrors count_launches.py's driver."""
    device = model.device
    dec = GraphDecoder(model, n_prefill + steps + 16)
    first = dec.prefill(torch.arange(n_prefill, device=device) % 32000)
    dec.input_id[0] = first
    dec.idx[0] = dec.cur_len
    for _ in range(5):          # warm cuBLAS workspaces / first-call costs
        dec._run_static()
    torch.cuda.synchronize()
    return _profile_and_attribute(model, dec._run_static, steps)


def profile_prefill(model, n_tokens=512, steps=5):
    """Attribute an eager prefill of n_tokens (compute-bound regime)."""
    device = model.device
    ids = torch.arange(n_tokens, device=device) % 32000

    def one():
        cache = KVCache(model.n_layers, n_tokens + 8, model.n_kv, model.head_dim,
                        device, model.dtype)
        model.forward(ids, cache)

    for _ in range(2):
        one()
    torch.cuda.synchronize()
    return _profile_and_attribute(model, one, steps)


# --- output -------------------------------------------------------------------
def _fmt_table(recs):
    lines = [f"  {'op-role':<15}{'ms':>8}{'share':>7}{'AI':>7}{'bound':>16}"
             f"{'roof(ms)':>10}{'%peak':>7}{'head':>8}"]
    for r in recs:
        ai = f"{r['arithmetic_intensity']:.1f}" if r.get("arithmetic_intensity") else "-"
        roof = f"{r['roofline_ms']:.4f}" if r["roofline_ms"] else "-"
        pct = f"{r['pct_of_peak'] * 100:.0f}%" if r.get("pct_of_peak") else "-"
        head = f"{r['headroom']:.1f}x" if r["headroom"] else "-"
        lines.append(
            f"  {r['role']:<15}{r['measured_ms']:>8.4f}{r['share_pct']:>6.1f}%"
            f"{ai:>7}{r['bound_class']:>16}{roof:>10}{pct:>7}{head:>8}")
    return "\n".join(lines)


def _slug(model_repo, gpu_name):
    import re
    model = model_repo.split("/")[-1].lower()
    gpu = re.sub(r"[^a-z0-9]+", "", gpu_name.lower().replace("nvidia", ""))
    for tag in ("sm103", "sm100", "h100", "h800", "h200", "a100"):
        if tag in gpu:
            gpu = tag
            break
    return f"{model}-{gpu}"


def _run_id(tag, model):
    """Per-run label for the artifact subdir, so A/B runs don't clobber. An
    explicit --tag wins; otherwise auto-build from the active backends (the main
    A/B axis on the progress ladder) + a short UTC stamp, e.g. sdpa_flashinfer-0712-0731."""
    import re
    if tag:
        return re.sub(r"[^A-Za-z0-9._-]+", "-", tag).strip("-") or "run"
    ts = datetime.now(timezone.utc).strftime("%m%d-%H%M")
    return f"{model.attn_backend}_{model.norm_backend}-{ts}"


def write_artifacts(out_dir, slug, results, manifest, meta, run_meta, peaks):
    os.makedirs(out_dir, exist_ok=True)
    peaks_meta = {"source": peaks.source, "hbm_bw_gbs": round(peaks.hbm_bw_gbs, 1),
                  "tc_tflops": peaks.tc_tflops,
                  "ridge_point": round(peaks.ridge_point(), 1) if peaks.ridge_point() else None}
    for regime, (recs, total_ms, coverage, extra) in results.items():
        with open(os.path.join(out_dir, f"{regime}.json"), "w") as f:
            json.dump({"slug": slug, "regime": regime, **run_meta, "peaks": peaks_meta,
                       "total_ms": total_ms, "coverage": coverage,
                       **extra, "ops": recs}, f, indent=2)
        # a self-contained SVG roofline chart per regime — no matplotlib dependency,
        # renders in any browser/markdown viewer, and is plain text an agent can read.
        with open(os.path.join(out_dir, f"roofline-{regime}.svg"), "w") as f:
            f.write(R.roofline_svg(recs, peaks, title=f"{slug} · {regime} · {run_meta['run_id']}"))
    ridge = peaks.ridge_point()
    peak_line = (f"peaks ({peaks.source}): HBM {peaks.hbm_bw_gbs:.0f} GB/s"
                 + (f", bf16 {peaks.tc_tflops:.0f} TFLOP/s, ridge {ridge:.0f} FLOP/byte"
                    if peaks.tc_tflops else " (compute peak unmeasured)"))
    report = [f"# Op-level bottleneck profile — {slug} · run `{run_meta['run_id']}`",
              "", "```", *manifest,
              f"run {run_meta['run_id']}  attn={run_meta['attn_backend']} "
              f"norm={run_meta['norm_backend']}  {run_meta['timestamp']}",
              peak_line, "```", ""]
    for regime, (recs, total_ms, coverage, extra) in results.items():
        report += [f"## {regime}  (total GPU-busy {total_ms:.3f} ms, "
                   f"coverage {coverage:.0%})", ""]
        if "note" in extra:
            report += [f"> {extra['note']}", ""]
        report += [R.roofline_table_md(recs), "",
                   f"![roofline-{regime}](roofline-{regime}.svg)", ""]
    report += [f"_Roofline grounded in {peak_line}. {meta}_", ""]
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(report))


# --- task drafting (--emit-task) ----------------------------------------------
_CANDIDATE_MENUS = {
    "attn.qkv_proj": "- FlashInfer / CUTLASS fused-projection GEMM.\n"
                     "- torch.compile (max-autotune) on the fused qkv GEMM.\n"
                     "- Confirm the existing weight-concat fusion is at cuBLAS peak (ncu).",
    "mlp.gate_up": "- FlashInfer / CUTLASS grouped GEMM for gate+up.\n"
                   "- torch.compile max-autotune; check tensor-core tile shape (ncu).",
    "mlp.down": "- Fuse SiLU(gate)*up into the down-GEMM epilogue (CUTLASS / Triton).\n"
                "- torch.compile the silu*mul + down GEMM as one region.",
    "attn.o_proj": "- Fold o_proj into the attention epilogue.\n"
                   "- torch.compile / CUTLASS tuned GEMM.",
    "attn.core": "- FlashInfer decode/prefill attention (paged) vs current sdpa.\n"
                 "- Confirm GQA head-sharing has no repeat_interleave on the hot path.",
    "lm_head": "- Decode: project only the last row (skip non-sampled positions).\n"
               "- Split-K / tuned GEMM for the tall vocab projection (ncu tile check).",
    "rmsnorm": "- Already fused (flashinfer add+rmsnorm). Confirm no headroom before spending here.",
    "rope": "- Fuse RoPE into the qkv epilogue or the attention prologue.\n"
            "- Confirm it is only launch-bound (cheap under the CUDA graph already).",
}
_DEFAULT_MENU = "- Profile with ncu (.claude/skills/ncu-report-skill) to classify the bottleneck.\n" \
                "- Reuse a FlashInfer / CUTLASS / Triton kernel before writing custom code."


def emit_task(template_path, tasks_dir, slug, top, regime, manifest):
    with open(template_path) as f:
        t = f.read()
    role = top["role"]
    gpu_line = next((ln for ln in manifest if ln.startswith("gpu")), "gpu NVIDIA GPU")
    # "gpu NVIDIA SM103 SXM6 AC  268 GiB  sm_103" -> "1x NVIDIA SM103 SXM6 AC"
    gpu = "1x " + gpu_line[4:].split("  ")[0].strip()
    metric = ("graph-path decode ms/token (single sequence)" if regime == "decode"
              else "prefill latency ms for the target prompt length")
    bnd = top.get("bound_class") or "?"
    pctv = top.get("pct_of_peak")
    pct = f", at {pctv * 100:.0f}% of peak" if pctv else ""
    head = (f" (~{top['headroom']:.1f}x off its {bnd} roofline{pct})"
            if top["headroom"] else "")
    # A memory-bound op running at <10% of its bandwidth floor is latency/launch-
    # bound, not bandwidth-bound: the floor is an ideal lower bound the op cannot
    # actually reach, so don't sell it as the ceiling — point at a reuse kernel.
    loose = bnd == "memory" and pctv is not None and pctv < 0.10
    if not top.get("roofline_ms"):
        floor = ""
    elif loose:
        floor = (f" NOTE: this op runs at only {pctv * 100:.0f}% of its "
                 f"~{top['roofline_ms']:.4f} ms bandwidth floor — that floor is an "
                 f"IDEAL lower bound; at this operating point the op is latency/launch-"
                 f"bound (a fat kernel), so the realistic target is a well-tuned reuse "
                 f"kernel (see candidates), not the bandwidth floor.")
    else:
        floor = (f" The roofline floor for this op is ~{top['roofline_ms']:.4f} ms "
                 f"({bnd}-bound); closing to it is the ceiling.")
    repl = {
        "MODEL": "Qwen/Qwen3-4B (bf16, weights cached locally)",
        "HARDWARE": gpu,
        "WORKLOAD_NAME": f"{regime} — {role}",
        "WORKLOAD SLA": f"{regime} — {role}",
        "WORKLOAD": f"batch=1 chat; {regime} regime; op under attack: {role} "
                    f"({top['share_pct']:.0f}% of {regime} GPU-busy{head}).{floor}",
        "METRIC": metric,
        "GOAL": f"reduce {role}'s share of the {regime} step (currently "
                f"{top['share_pct']:.0f}%{pct}), OR a written roofline argument it is at the "
                f"limit. Accept only on GATE PASS (top-1 >=98%).",
        "OUT_OF_SCOPE": "other ops, other models, training.",
        "CANDIDATES — list implementations to try, cheapest -> hardest. For each: first\n"
        "check the library is importable here; if not, note it and move on.":
            _CANDIDATE_MENUS.get(role, _DEFAULT_MENU),
        "CANDIDATES": _CANDIDATE_MENUS.get(role, _DEFAULT_MENU),
    }
    for k, v in repl.items():
        t = t.replace("{{" + k + "}}", v)
    os.makedirs(tasks_dir, exist_ok=True)
    path = os.path.join(tasks_dir, f"{slug}-{role.replace('.', '-')}.md")
    with open(path, "w") as f:
        f.write(t)
    return path


# --- CLI ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Per-operator bottleneck profiler.")
    ap.add_argument("--regime", choices=["decode", "prefill", "both"], default="both")
    ap.add_argument("--prefill-len", type=int, default=512)
    ap.add_argument("--n-prefill", type=int, default=128,
                    help="context length primed before the profiled decode step")
    ap.add_argument("--peak-tflops", type=float, default=None,
                    help="override the bf16 tensor-core peak (TFLOP/s) used for the "
                         "compute roofline; default = the measured calibration spec")
    ap.add_argument("--calibrate", action="store_true",
                    help="measure achievable HBM BW + bf16 TFLOPs on this box first "
                         "(writes runs/calibrate/<device>.json), then profile against them")
    ap.add_argument("--device-spec", default=None,
                    help="path to a calibration JSON to ground the roofline "
                         "(default runs/calibrate/<device>.json, else NOMINAL specs)")
    ap.add_argument("--emit-task", action="store_true",
                    help="draft tasks/<slug>-<role>.md for the top-ranked op")
    ap.add_argument("--tag", default=None,
                    help="run label for the artifact subdir; "
                         "default = <attn>_<norm>-<UTCstamp>")
    ap.add_argument("--out", default=None,
                    help="base artifact dir (default runs/profile/<slug>); "
                         "the per-run <tag> subdir is always appended")
    args = ap.parse_args()

    device = "cuda"
    if not torch.cuda.is_available():
        sys.exit("profile_ops needs a CUDA device (it profiles real GPU kernels).")

    repo = "Qwen/Qwen3-4B"
    cfg, weights = load_qwen3(find_model_dir(repo), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    manifest = _manifest(device)
    slug = _slug(repo, torch.cuda.get_device_properties(0).name)
    run_id = _run_id(args.tag, model)
    run_meta = {
        "run_id": run_id, "tag": args.tag,
        "attn_backend": model.attn_backend, "norm_backend": model.norm_backend,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    total_bytes = sum(t.numel() * model.dtype.itemsize for t in model.w.values())
    total_bytes += sum(t.numel() * model.dtype.itemsize for t in model.qkv_w)
    total_bytes += sum(t.numel() * model.dtype.itemsize for t in model.gate_up_w)

    # Ground the roofline in MEASURED peaks (this box), not datasheet nominals.
    if args.calibrate:
        print("  calibrating device peaks (HBM BW + bf16 GEMM) ...")
        peaks = R.measure_peaks(dtype=model.dtype)
        R.save_peaks(peaks)
    elif args.device_spec:
        import json as _json
        d = _json.loads(open(args.device_spec).read())
        tc = args.peak_tflops * 1e12 if args.peak_tflops else d.get("tc_flops_s")
        peaks = R.Peaks(float(d["hbm_bw_bytes_s"]), tc, d.get("source", "device-spec"),
                        d.get("detail", {}))
    else:
        peaks = R.load_peaks(override_tflops=args.peak_tflops)

    regimes = ["decode", "prefill"] if args.regime == "both" else [args.regime]
    results = {}
    print("=" * 72)
    print(f"op-level bottleneck profile :: {slug}")
    print("=" * 72)
    for ln in manifest:
        print(" ", ln)
    print(f"  model weight footprint: {total_bytes/1e9:.3f} GB "
          f"(reconcile vs CALIBRATION 8.823 GB)")
    ridge = peaks.ridge_point()
    print(f"  peaks ({peaks.source}): HBM {peaks.hbm_bw_gbs:.0f} GB/s"
          + (f", bf16 {peaks.tc_tflops:.0f} TFLOP/s, ridge {ridge:.0f} FLOP/byte"
             if peaks.tc_tflops else " — compute peak unmeasured; run --calibrate"))
    print(f"  run: {run_id}  (attn={model.attn_backend} norm={model.norm_backend})")

    for regime in regimes:
        if regime == "decode":
            per_role, total_ms, cov = profile_decode(model, args.n_prefill)
            T = 1
            context_len = args.n_prefill + 5          # ctx during the profiled steps
            note = ("decode is memory-bound: each token reads every weight once. "
                    "GEMMs/lm_head ranked by bytes-vs-BW, attn.core by KV-cache bytes; "
                    "norms/rope are launch-bound (cheap under the CUDA graph). "
                    "Attribution runs the graph body eagerly; per-op GPU-busy is "
                    "identical under the graph. Note: attn.core's KV floor is an IDEAL "
                    "lower bound — at short context the KV read is tiny, so a large "
                    "headroom there is latency/launch-bound (a fat kernel), not "
                    "bandwidth; it tightens as context grows.")
        else:
            per_role, total_ms, cov = profile_prefill(model, args.prefill_len)
            T = args.prefill_len
            context_len = T
            note = (f"prefill of {T} tokens is compute-bound. "
                    + ("compute roofline grounded in the measured bf16 peak."
                       if peaks.tc_tflops else
                       "compute peak unmeasured — run --calibrate for grounded headroom."))
        recs = build_records(per_role, total_ms, regime, model, T, peaks, context_len)
        extra = {"note": note, "T": T}
        if regime == "prefill":
            extra["peak_tflops"] = peaks.tc_tflops
        results[regime] = (recs, total_ms, cov, extra)

        print(f"\n--- {regime}  (total GPU-busy {total_ms:.3f} ms, coverage {cov:.0%}) ---")
        if cov < 0.80:
            print("  ! low coverage — attribution may have missed (torch/Kineto drift)."
                  " Investigate before trusting the split.")
        print(_fmt_table(recs))
        top = top_target(recs)
        print(f"  => top roofline target: {top['role']}  ({top['share_pct']:.0f}% of step"
              + (f", ~{top['headroom']:.1f}x off its {top['bound_class']} roofline, "
                 f"{top['pct_of_peak'] * 100:.0f}% of peak)" if top.get("headroom") else ")"))

    base = args.out or os.path.join("runs", "profile", slug)
    out_dir = os.path.join(base, run_id)
    write_artifacts(out_dir, slug, results,
                    manifest + [f"weight footprint {total_bytes/1e9:.3f} GB"],
                    meta=f"n_prefill={args.n_prefill} prefill_len={args.prefill_len}",
                    run_meta=run_meta, peaks=peaks)
    print(f"\nartifacts -> {out_dir}/  (decode.json, prefill.json, REPORT.md, "
          f"roofline-*.svg)")

    if args.emit_task:
        regime0 = regimes[0]
        top = top_target(results[regime0][0])
        path = emit_task(os.path.join("tasks", "TEMPLATE.md"), "tasks", slug, top,
                         regime0, manifest)
        print(f"drafted task -> {path}  (review, then orchestrate/spawn.sh)")


if __name__ == "__main__":
    main()
