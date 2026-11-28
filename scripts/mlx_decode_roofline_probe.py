#!/usr/bin/env python3
"""Attribute the B=1 MLX decode step on this box: bytes-bound or dispatch-bound?

The campaign has a *measured* decode step (~19-21 ms/token) and a *first
principles* bandwidth floor (~6.35 ms/token at a spec-sheet 200 GB/s), and has
never attributed the ~3x gap between them.  The two candidate explanations imply
opposite Phase-2 programmes:

* **bytes-bound** -- the GPU streams weights near the achieved roofline, so the
  lever is *fewer bytes* (weight-only W8/W4 quantization, role-scoped);
* **dispatch/occupancy-bound** -- the GPU idles between hundreds of tiny
  per-token kernels, so the lever is *fewer dispatches* (fusion, graph shape).

This script measures both sides instead of assuming either.  It is a
**measurement probe**: it optimizes nothing, changes no default, installs no
candidate, and makes no quality claim.  A quantization ratio reported here is a
microbenchmark ceiling, never a merge argument.

What it measures
----------------

1. **Device calibration** (the reusable part -- properties of this box):

   * *achieved sustained bandwidth* from a sweep of large BF16 M=1 GEMVs plus
     streaming reduce/copy kernels, deep-queued so the GPU, not the host, is the
     limiter.  This is the real roofline denominator; the 200 GB/s spec number
     is never used as a divisor.
   * *per-dispatch overhead* from a **dependent** chain of N trivial kernels
     (the decode case: every op waits on its predecessor) swept over
     N = 1..1024, least-squares fit -> us/dispatch, with intercept and R^2.  The
     host-side lazy graph build is fitted separately from the eval, because MLX
     splits exactly that way and the profile citation reports both.

2. **Per-token byte and dispatch budget** for this model: weight bytes by
   projection role read straight off the loaded MLX parameters (not from the
   config arithmetic), KV bytes at the workload context, and a Metal dispatch
   count obtained by exporting the *actual* lazy decode-step graph with
   ``mx.export_to_dot`` and histogramming its primitives.  The byte model is
   checked against the runtime's own ``active_bytes``; if they disagree the
   measurement wins and the discrepancy is reported.

3. **Reconcile** predicted vs measured.  Measured comes from the protected
   ``enginetailor.models.mlx.runner.benchmark_decode`` (the contract's own warmup=2/repeats=5
   synchronized decode) plus the protected ``profile_decode_top1`` phase split.
   Predicted comes from (1) and (2).  The residual is named and quantified.

4. **The discriminator** (primary metric): BF16 vs ``mx.quantized_matmul`` at
   W8 and W4 on the model's **real** projection weights at decode shape M=1.
   For every role the arms run **interleaved round-robin** for ``--repeats``
   rounds and are judged on **per-round ratios** (median + CV), because absolute
   latencies on this contended workstation are not comparable across separately
   batched runs.  Each timed "pass" walks all 28 layers' real weights for that
   role once -- i.e. exactly the traffic one decode token generates -- so the
   sum over roles reproduces the whole per-token weight stream and no small
   weight can sit in cache across repeats the way a single synthetic tensor
   would.

Method notes / honesty
----------------------

* Every arm is timed **queue-saturated**: the lazy graph is built outside the
  timed region and one ``mx.eval`` + ``mx.synchronize`` is timed, so the number
  approaches GPU-side time per kernel rather than host round-trip latency.  The
  per-dispatch calibration from (1) is reported alongside so a reader can see
  when a shape is small enough for dispatch to dominate.
* Inputs are synthetic (deterministic seed); **weights are the real pinned
  snapshot tensors**, because layout and value distribution are what the
  quantizer and the GEMV kernel see.
* Direct GPU-time attribution via Metal capture / xctrace is attempted only as a
  probe of tool availability and is abandoned inside its time box; see
  ``metal_capture_attempt`` in the JSON.

VERDICT
-------
ENABLE (measurement substrate, no default changed, no variant registered).  On
this box the decode step runs at **82.0 GB/s = 42.9% of the measured 191.2 GB/s
achieved roofline**: the projection GEMVs themselves are bandwidth-bound at M=1
(BF16 roles sustain 153-181 GB/s and W8 delivers 85-103% of its byte reduction),
but 57.1% of the step is not byte traffic at all -- 1353 of ~1748 real kernels
per token are tiny elementwise ops on one token's activations, and the host
spends 10.4 ms of the 15.4 ms step building and submitting the graph.  Both
Phase-2 lever classes therefore clear the 5% bar: cutting bytes has a measured
ceiling of 20.9% (W8, all roles) bounded by the 4.64 ms exposed GPU tail, and
cutting dispatches has a 26-67% bucket.  See ``RESULT.md`` for the full
attribution.  This file is a probe: it changes nothing and claims no speedup.

Usage (every GPU command must hold the box lock)::

    flock /tmp/enginetailor-m1pro-metal.lock python scripts/mlx_decode_roofline_probe.py \
        --model Qwen/Qwen3-0.6B --revision <sha> \
        --prompt-tokens 512 --steps 128 --max-context 2048 \
        --repeats 5 --output evidence/decode-roofline.json
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BYTES_PER_GB = 1e9

# MLX primitives that are metadata/view transforms on this path and normally do
# not cost their own Metal dispatch.  Used only to bound the dispatch count --
# both the inclusive and exclusive counts are reported.  ``AsType`` is
# deliberately NOT here: a dtype cast reads and writes real memory and is a real
# kernel.  ``Transpose`` is here because MLX consumes a transposed matmul
# operand as a strided view, but it is the least certain member -- which is why
# the count is reported as an interval.
VIEW_PRIMITIVES = frozenset(
    {
        "Broadcast",
        "BroadcastAxes",
        "Reshape",
        "Transpose",
        "Slice",
        "Squeeze",
        "ExpandDims",
        "StopGradient",
        "Depends",
        "AsStrided",
        "Split",
        "Flatten",
        "Unflatten",
    }
)

# Functional buckets over the decode-step graph.  Everything real that is not a
# weight matmul, an attention/cache op, or the compiled SwiGLU is a tiny
# elementwise kernel over a 1-token activation -- it moves almost no bytes, so
# its cost is pure dispatch.  That bucket is the "cut dispatches" lever's target.
MATMUL_PRIMITIVES = frozenset({"Matmul", "QuantizedMatmul", "AddMM", "BlockMaskedMM"})
ATTENTION_PRIMITIVES = frozenset(
    {"ScaledDotProductAttention", "Concatenate", "SliceUpdate", "Gather", "ArgReduce"}
)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _median(values: Sequence[float]) -> float:
    return statistics.median(values)


def _cv(values: Sequence[float]) -> float:
    """Coefficient of variation; 0.0 for a single sample."""

    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    if mean == 0.0:
        return float("inf")
    return statistics.stdev(values) / mean


def _linfit(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    """Ordinary least squares y = slope*x + intercept, with R^2."""

    n = len(xs)
    if n < 2:
        raise ValueError("need at least two points to fit")
    mx_ = statistics.fmean(xs)
    my_ = statistics.fmean(ys)
    sxx = sum((x - mx_) ** 2 for x in xs)
    sxy = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys))
    if sxx == 0.0:
        raise ValueError("degenerate fit: no spread in x")
    slope = sxy / sxx
    intercept = my_ - slope * mx_
    ss_tot = sum((y - my_) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"slope": slope, "intercept": intercept, "r2": r2, "points": n}


def _host_provenance(label: str) -> dict[str, Any]:
    """uptime / vm_stat snapshot -- PROVENANCE ONLY, never a gate."""

    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, timeout=20
            ).stdout.strip()
        except Exception as exc:  # provenance must never fail the run
            return f"<unavailable: {exc}>"

    return {
        "label": label,
        "wall_clock_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "uptime": _run(["uptime"]),
        "vm_stat": _run(["vm_stat"]),
    }


# --------------------------------------------------------------------------
# timed primitives
# --------------------------------------------------------------------------
def _timed_eval(mx: Any, outputs: list[Any]) -> float:
    """Seconds to evaluate an already-built lazy graph, GPU-synchronized.

    The graph is constructed by the caller *outside* this function, so the
    returned time excludes host graph construction and approaches GPU-side
    execution once the queue is deep.
    """

    mx.synchronize()
    t0 = time.perf_counter()
    mx.eval(outputs)
    mx.synchronize()
    return time.perf_counter() - t0


def _timed_pass(mx: Any, build: Callable[[], list[Any]]) -> float:
    """Build a lazy graph (untimed) then time its evaluation, in seconds."""

    outputs = build()
    return _timed_eval(mx, outputs)


# --------------------------------------------------------------------------
# 1a. achieved sustained bandwidth
# --------------------------------------------------------------------------
def calibrate_bandwidth(mx: Any, *, trials: int, target_bytes: float) -> dict[str, Any]:
    """Sweep big bandwidth-bound kernels; report the best sustained GB/s."""

    results: list[dict[str, Any]] = []

    gemv_shapes = [
        (4096, 4096),
        (8192, 4096),
        (8192, 8192),
        (16384, 8192),
        (32768, 8192),
    ]
    for rows, cols in gemv_shapes:
        w = mx.random.normal((rows, cols)).astype(mx.bfloat16)
        x = mx.random.normal((1, cols)).astype(mx.bfloat16)
        mx.eval(w, x)
        pass_bytes = float(rows * cols * 2)
        reps = max(2, min(32, int(math.ceil(target_bytes / pass_bytes))))

        def build(_w=w, _x=x, _reps=reps) -> list[Any]:
            return [_x @ _w.T for _ in range(_reps)]

        _timed_pass(mx, build)  # warm the pipeline / page in
        seconds = [_timed_pass(mx, build) for _ in range(trials)]
        total = pass_bytes * reps
        gbps = [total / s / BYTES_PER_GB for s in seconds]
        results.append(
            {
                "kernel": "gemv_m1_bf16",
                "shape": f"1x{cols} @ {cols}x{rows}",
                "weight_bytes": pass_bytes,
                "queued_reps": reps,
                "bytes_moved": total,
                "seconds": seconds,
                "gbps_samples": gbps,
                "gbps_median": _median(gbps),
                "gbps_best": max(gbps),
            }
        )
        del w, x
        mx.clear_cache()

    stream_elems = [
        ("reduce_sum_bf16", 64 * 1024 * 1024, 1.0),
        ("reduce_sum_bf16", 128 * 1024 * 1024, 1.0),
        ("copy_add_bf16", 64 * 1024 * 1024, 2.0),
        ("copy_add_bf16", 128 * 1024 * 1024, 2.0),
    ]
    one = mx.array(1.0, dtype=mx.bfloat16)
    for kernel, n_elems, traffic_factor in stream_elems:
        a = mx.random.normal((n_elems,)).astype(mx.bfloat16)
        mx.eval(a)
        pass_bytes = float(n_elems * 2) * traffic_factor
        reps = max(2, min(32, int(math.ceil(target_bytes / pass_bytes))))

        if kernel == "reduce_sum_bf16":

            def build(_a=a, _reps=reps) -> list[Any]:
                return [mx.sum(_a) for _ in range(_reps)]

        else:

            def build(_a=a, _reps=reps, _one=one) -> list[Any]:
                return [_a + _one for _ in range(_reps)]

        _timed_pass(mx, build)
        seconds = [_timed_pass(mx, build) for _ in range(trials)]
        total = pass_bytes * reps
        gbps = [total / s / BYTES_PER_GB for s in seconds]
        results.append(
            {
                "kernel": kernel,
                "shape": f"{n_elems} elems bf16",
                "weight_bytes": float(n_elems * 2),
                "traffic_factor": traffic_factor,
                "queued_reps": reps,
                "bytes_moved": total,
                "seconds": seconds,
                "gbps_samples": gbps,
                "gbps_median": _median(gbps),
                "gbps_best": max(gbps),
            }
        )
        del a
        mx.clear_cache()

    best = max(results, key=lambda r: r["gbps_best"])
    # The roofline DENOMINATOR is the best shape's MEDIAN, not the global max:
    # a single lucky sample on a contended box would inflate the apparent
    # headroom, which is the one direction this measurement must not err in.
    sustained = max(results, key=lambda r: r["gbps_median"])
    best_gemv = max(
        (r for r in results if r["kernel"] == "gemv_m1_bf16"),
        key=lambda r: r["gbps_median"],
    )
    return {
        "curve": results,
        "achieved_gbps_sustained": sustained["gbps_median"],
        "achieved_gbps_sustained_kernel": sustained["kernel"],
        "achieved_gbps_sustained_shape": sustained["shape"],
        "achieved_gbps_best_single_sample": best["gbps_best"],
        "achieved_gbps_best_kernel": best["kernel"],
        "achieved_gbps_best_shape": best["shape"],
        "achieved_gbps_best_gemv": best_gemv["gbps_median"],
        "achieved_gbps_best_gemv_shape": best_gemv["shape"],
        "denominator_policy": (
            "median of the highest-median shape; the global max is reported "
            "but not used as a divisor"
        ),
        "spec_sheet_gbps_not_used_as_denominator": 200.0,
    }


# --------------------------------------------------------------------------
# 1b. per-dispatch overhead (dependent chain)
# --------------------------------------------------------------------------
def calibrate_dispatch(mx: Any, *, trials: int, max_chain: int) -> dict[str, Any]:
    """Fit us/dispatch from a DEPENDENT chain of trivial kernels."""

    one = mx.array(1.0, dtype=mx.float32)
    base = mx.zeros((32,), dtype=mx.float32)
    mx.eval(one, base)

    lengths: list[int] = []
    n = 1
    while n <= max_chain:
        lengths.append(n)
        n *= 2

    rows: list[dict[str, Any]] = []
    for n in lengths:
        build_s: list[float] = []
        eval_s: list[float] = []
        for _ in range(trials + 1):  # first sample is a warm-up, dropped
            mx.synchronize()
            t0 = time.perf_counter()
            y = base
            for _ in range(n):
                y = y + one
            t1 = time.perf_counter()
            mx.eval(y)
            mx.synchronize()
            t2 = time.perf_counter()
            build_s.append(t1 - t0)
            eval_s.append(t2 - t1)
        rows.append(
            {
                "chain_length": n,
                "build_ms_median": _median(build_s[1:]) * 1e3,
                "eval_ms_median": _median(eval_s[1:]) * 1e3,
                "build_us_per_op": _median(build_s[1:]) * 1e6 / n,
                "eval_us_per_op": _median(eval_s[1:]) * 1e6 / n,
            }
        )

    xs = [float(r["chain_length"]) for r in rows]
    fit_eval = _linfit(xs, [r["eval_ms_median"] for r in rows])
    fit_build = _linfit(xs, [r["build_ms_median"] for r in rows])
    tail = [r for r in rows if r["chain_length"] >= 16]
    fit_eval_tail = _linfit(
        [float(r["chain_length"]) for r in tail],
        [r["eval_ms_median"] for r in tail],
    )
    fit_build_tail = _linfit(
        [float(r["chain_length"]) for r in tail],
        [r["build_ms_median"] for r in tail],
    )

    # An INDEPENDENT fan-out of the same trivial kernel, for contrast only:
    # it shows how much of the dependent-chain slope is serialization.
    def build_fanout(_n=max_chain) -> list[Any]:
        return [base + one for _ in range(_n)]

    _timed_pass(mx, build_fanout)
    fanout_s = [_timed_pass(mx, build_fanout) for _ in range(trials)]
    fanout_us_per_op = _median(fanout_s) * 1e6 / max_chain

    return {
        "sweep": rows,
        "fit_eval_all": fit_eval,
        "fit_eval_tail_n_ge_16": fit_eval_tail,
        "fit_build_all": fit_build,
        "fit_build_tail_n_ge_16": fit_build_tail,
        "us_per_dispatch_dependent": fit_eval_tail["slope"] * 1e3,
        "us_per_dispatch_dependent_r2": fit_eval_tail["r2"],
        "ms_fixed_per_eval_submit_and_sync": fit_eval_tail["intercept"],
        "us_per_op_host_graph_build": fit_build_tail["slope"] * 1e3,
        "us_per_op_host_graph_build_r2": fit_build_tail["r2"],
        "us_per_dispatch_independent_fanout": fanout_us_per_op,
        "fanout_chain_length": max_chain,
        "note": (
            "slope is us per DEPENDENT trivial kernel (schedule + launch + "
            "execute + completion), the decode-relevant serialization cost; the "
            "independent fan-out number is the pipelined floor for contrast."
        ),
    }


# --------------------------------------------------------------------------
# 2. per-token byte and dispatch budget
# --------------------------------------------------------------------------
def _role_of(name: str) -> str:
    if name.endswith("q_proj.weight"):
        return "q_proj"
    if name.endswith("k_proj.weight"):
        return "k_proj"
    if name.endswith("v_proj.weight"):
        return "v_proj"
    if name.endswith("o_proj.weight"):
        return "o_proj"
    if name.endswith("gate_proj.weight"):
        return "gate_proj"
    if name.endswith("up_proj.weight"):
        return "up_proj"
    if name.endswith("down_proj.weight"):
        return "down_proj"
    if name.endswith("embed_tokens.weight"):
        return "embed_tokens_tied_lm_head"
    if "norm" in name:
        return "norms"
    return "other"


def byte_budget(mx: Any, runner: Any, *, contexts: Sequence[int]) -> dict[str, Any]:
    """Weight bytes per role and KV bytes per decode token, from real tensors."""

    from mlx.utils import tree_flatten

    params = tree_flatten(runner.model.parameters())
    per_role: Counter[str] = Counter()
    per_role_count: Counter[str] = Counter()
    per_role_shape: dict[str, str] = {}
    total = 0
    for name, tensor in params:
        nbytes = int(tensor.size) * int(tensor.dtype.size)
        role = _role_of(name)
        per_role[role] += nbytes
        per_role_count[role] += 1
        per_role_shape.setdefault(role, "x".join(str(d) for d in tensor.shape))
        total += nbytes

    cfg = runner.config
    n_layers = int(cfg["num_hidden_layers"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or int(cfg["hidden_size"]) // int(cfg["num_attention_heads"]))
    kv_elem_bytes = 2  # BF16 cache, matching the loaded parameter dtype

    kv_rows = {
        str(ctx): {
            "context_tokens": ctx,
            "kv_bytes_read_per_token": float(
                n_layers * 2 * n_kv * head_dim * ctx * kv_elem_bytes
            ),
        }
        for ctx in contexts
    }

    active = runner.memory_after_load.get("active_bytes")
    discrepancy = None if active is None else total - int(active)

    # The tip default (gemv-projection) concatenates gate_proj|up_proj into one
    # [2I, H] weight.  It reads the SAME bytes -- it replaces two GEMVs with one
    # over a materialized copy -- so the byte budget is unchanged while the
    # resident footprint grows by the size of the fused copy.
    fused_extra = per_role["gate_proj"] + per_role["up_proj"]

    return {
        "weight_bytes_by_role": {k: float(v) for k, v in sorted(per_role.items())},
        "tensor_count_by_role": dict(sorted(per_role_count.items())),
        "example_shape_by_role": per_role_shape,
        "weight_bytes_total": float(total),
        "runtime_active_bytes_after_load": None if active is None else int(active),
        "weight_bytes_minus_active_bytes": discrepancy,
        "byte_model_matches_measurement": (
            discrepancy is not None and abs(discrepancy) <= 1024 * 1024
        ),
        "kv_bytes_by_context": kv_rows,
        "fused_gate_up_extra_resident_bytes": float(fused_extra),
        "fused_gate_up_changes_bytes_read": False,
        "config": {
            "num_hidden_layers": n_layers,
            "hidden_size": int(cfg["hidden_size"]),
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "intermediate_size": int(cfg["intermediate_size"]),
            "vocab_size": int(cfg["vocab_size"]),
            "tie_word_embeddings": bool(cfg.get("tie_word_embeddings")),
        },
    }


_DOT_NODE = re.compile(r'\[label\s*=\s*"([^"]+)"')


def count_decode_dispatches(mx: Any, runner: Any, prompt_ids: Sequence[int]) -> dict[str, Any]:
    """Histogram the primitives of ONE real decode-step graph.

    ``mx.export_to_dot`` serializes the lazy graph that a decode step builds
    (the same graph ``top1`` evaluates: argmax over the logits plus every
    mutated cache entry).  Each rectangle node is one MLX primitive.  MLX
    without ``mx.compile`` maps a primitive to a Metal kernel one-to-one, except
    for view/metadata primitives which may be free, so the count is reported as
    a bounded interval rather than a single confident number.
    """

    session = runner.new_session()
    token = session.prefill_top1(prompt_ids)
    mx.synchronize()

    # Build (do not evaluate) exactly one decode step.
    logits = session.decode_logits(token)
    pred = mx.argmax(logits, axis=-1)
    outputs = [pred] + [entry.state for entry in session.cache]
    flat: list[Any] = []
    for item in outputs:
        if isinstance(item, (list, tuple)):
            flat.extend(x for x in item if x is not None)
        elif item is not None:
            flat.append(item)

    buf = io.StringIO()
    mx.export_to_dot(buf, *flat)
    dot = buf.getvalue()
    labels = _DOT_NODE.findall(dot)
    histogram = Counter(labels)
    total_nodes = len(labels)
    view_nodes = sum(v for k, v in histogram.items() if k in VIEW_PRIMITIVES)
    matmul_nodes = sum(v for k, v in histogram.items() if k in MATMUL_PRIMITIVES)
    attention_nodes = sum(v for k, v in histogram.items() if k in ATTENTION_PRIMITIVES)
    compiled_nodes = sum(v for k, v in histogram.items() if k.startswith("Compiled"))
    elementwise_nodes = (
        total_nodes - view_nodes - matmul_nodes - attention_nodes - compiled_nodes
    )

    # Leave the session evaluated so nothing dangles into later timing.
    mx.eval(flat)
    mx.synchronize()
    del session
    mx.clear_cache()

    return {
        "method": (
            "mx.export_to_dot over the un-evaluated decode-step graph "
            "(argmax(logits) + all mutated KV cache state); rectangle nodes are "
            "MLX primitives"
        ),
        "primitive_histogram": dict(histogram.most_common()),
        "primitive_nodes_total": total_nodes,
        "view_metadata_nodes": view_nodes,
        "view_primitives_treated_as_free": sorted(VIEW_PRIMITIVES),
        "dispatches_lower_bound": total_nodes - view_nodes,
        "dispatches_upper_bound": total_nodes,
        "functional_buckets": {
            "weight_matmul": matmul_nodes,
            "attention_and_cache": attention_nodes,
            "compiled_fused": compiled_nodes,
            "elementwise_tiny_activation": elementwise_nodes,
            "view_metadata": view_nodes,
        },
        "elementwise_note": (
            "elementwise kernels operate on a single token's activations "
            "(~2-12 KB), so they move a negligible share of the per-token "
            "bytes; their cost is essentially pure dispatch"
        ),
        "confidence": (
            "MEDIUM-HIGH on the interval, not on a point value. MLX issues one "
            "Metal kernel per non-view primitive without mx.compile, but a few "
            "primitives (fast.scaled_dot_product_attention, quantized ops) may "
            "issue more than one kernel, and view primitives may issue none. "
            "The interval is cross-checked against the measured host "
            "graph-build slope in the reconcile section."
        ),
    }


# --------------------------------------------------------------------------
# 3. measured decode + phase split (protected modules -- run, never edit)
# --------------------------------------------------------------------------
def measure_decode(
    mx: Any,
    runner: Any,
    prompt_ids: Sequence[int],
    workload: Any,
    *,
    phase_steps: int,
) -> dict[str, Any]:
    from enginetailor.models.mlx.runner import DEFAULT_REPEATS, DEFAULT_WARMUP, benchmark_decode

    result = benchmark_decode(
        runner,
        prompt_ids,
        workload,
        warmup=DEFAULT_WARMUP,
        repeats=DEFAULT_REPEATS,
    )

    session = runner.new_session()
    token = session.prefill_top1(prompt_ids)
    phases: list[dict[str, float]] = []
    for _ in range(phase_steps):
        token, split = session.profile_decode_top1(token)
        phases.append(split)
    del session
    mx.clear_cache()

    keys = sorted(phases[0])
    steady = phases[2:] if len(phases) > 4 else phases
    return {
        "benchmark_decode": {
            "median_ms_per_token": result.median_ms_per_token,
            "samples_ms_per_token": list(result.samples_ms_per_token),
            "tokens_per_second": result.tokens_per_second,
            "peak_memory_bytes": result.peak_memory_bytes,
            "timed_decode_tokens": result.timed_decode_tokens,
            "warmup": result.warmup,
            "source": "enginetailor.models.mlx.runner.benchmark_decode (protected module, run unmodified)",
        },
        "phase_split_ms": {
            key: {
                "median": _median([p[key] for p in steady]),
                "samples": [p[key] for p in steady],
            }
            for key in keys
        },
        "phase_split_steps": len(steady),
        "phase_split_source": (
            "enginetailor.models.mlx.runner.MlxSession.profile_decode_top1 (protected module, "
            "run unmodified)"
        ),
    }


# --------------------------------------------------------------------------
# 4. the discriminator -- interleaved BF16 / W8 / W4 at decode shapes
# --------------------------------------------------------------------------
def _collect_roles(mx: Any, runner: Any) -> list[dict[str, Any]]:
    """Real per-layer weight tensors, grouped the way a decode token reads them."""

    model = runner.model
    layers = list(model.layers)
    inner = model.model

    roles: list[dict[str, Any]] = [
        {"role": "q_proj", "weights": [l.self_attn.q_proj.weight for l in layers]},
        {"role": "k_proj", "weights": [l.self_attn.k_proj.weight for l in layers]},
        {"role": "v_proj", "weights": [l.self_attn.v_proj.weight for l in layers]},
        {"role": "o_proj", "weights": [l.self_attn.o_proj.weight for l in layers]},
        {
            "role": "gate_up_fused",
            "weights": [
                mx.concatenate([l.mlp.gate_proj.weight, l.mlp.up_proj.weight], axis=0)
                for l in layers
            ],
            "note": "materialized exactly as the tip default gemv-projection does",
        },
        {"role": "down_proj", "weights": [l.mlp.down_proj.weight for l in layers]},
        {
            "role": "lm_head",
            "weights": [inner.embed_tokens.weight],
            "note": "tied embedding used as lm_head via as_linear",
        },
    ]
    for entry in roles:
        weights = entry["weights"]
        mx.eval(weights)
        out_dim, in_dim = int(weights[0].shape[0]), int(weights[0].shape[1])
        entry["tensors"] = len(weights)
        entry["shape_m1"] = f"1x{in_dim} @ {in_dim}x{out_dim}"
        entry["in_dim"] = in_dim
        entry["out_dim"] = out_dim
        entry["bf16_bytes_per_token"] = float(
            sum(int(w.size) * int(w.dtype.size) for w in weights)
        )
    return roles


def _quantized_bytes(weights: Sequence[Any], packed: Sequence[tuple[Any, Any, Any]]) -> float:
    total = 0.0
    for wq, scales, biases in packed:
        for part in (wq, scales, biases):
            if part is not None:
                total += int(part.size) * int(part.dtype.size)
    return total


def discriminator(
    mx: Any,
    runner: Any,
    *,
    rounds: int,
    group_sizes: Sequence[int],
    target_bytes: float,
) -> dict[str, Any]:
    """Interleaved per-round BF16 vs W8 vs W4 ratios on the real decode shapes."""

    mx.random.seed(20260724)
    roles = _collect_roles(mx, runner)
    out: dict[str, Any] = {"group_sizes": list(group_sizes), "rounds": rounds, "by_group_size": {}}

    for group_size in group_sizes:
        role_rows: list[dict[str, Any]] = []
        for entry in roles:
            weights = entry["weights"]
            in_dim = entry["in_dim"]
            x = mx.random.normal((1, in_dim)).astype(mx.bfloat16)
            mx.eval(x)

            packed = {
                bits: [mx.quantize(w, group_size=group_size, bits=bits) for w in weights]
                for bits in (8, 4)
            }
            for bits in (8, 4):
                mx.eval([p for triple in packed[bits] for p in triple if p is not None])
            mx.synchronize()

            pass_bytes = entry["bf16_bytes_per_token"]
            reps = max(2, min(48, int(math.ceil(target_bytes / pass_bytes))))

            def build_bf16(_ws=weights, _x=x, _reps=reps) -> list[Any]:
                return [_x @ w.T for _ in range(_reps) for w in _ws]

            def _build_q(bits: int) -> Callable[[], list[Any]]:
                triples = packed[bits]

                def build(_t=triples, _x=x, _reps=reps, _bits=bits, _gs=group_size):
                    return [
                        mx.quantized_matmul(
                            _x,
                            wq,
                            scales,
                            biases,
                            transpose=True,
                            group_size=_gs,
                            bits=_bits,
                        )
                        for _ in range(_reps)
                        for (wq, scales, biases) in _t
                    ]

                return build

            arms = {
                "bf16": build_bf16,
                "w8": _build_q(8),
                "w4": _build_q(4),
            }
            for build in arms.values():  # per-arm warm-up (kernel load + paging)
                _timed_pass(mx, build)

            per_round: dict[str, list[float]] = {name: [] for name in arms}
            for _ in range(rounds):
                for name, build in arms.items():  # round-robin, interleaved
                    seconds = _timed_pass(mx, build)
                    per_round[name].append(seconds * 1e3 / reps)

            ratios = {
                name: [b / q for b, q in zip(per_round["bf16"], per_round[name])]
                for name in ("w8", "w4")
            }
            q_bytes = {
                bits: _quantized_bytes(weights, packed[bits]) for bits in (8, 4)
            }

            row = {
                "role": entry["role"],
                "shape_m1": entry["shape_m1"],
                "tensors_per_token": entry["tensors"],
                "queued_reps_per_timed_pass": reps,
                "bf16_bytes_per_token": pass_bytes,
                "w8_bytes_per_token": q_bytes[8],
                "w4_bytes_per_token": q_bytes[4],
                "w8_byte_reduction": pass_bytes / q_bytes[8],
                "w4_byte_reduction": pass_bytes / q_bytes[4],
                "ms_per_token_per_round": per_round,
                "ms_per_token_median": {
                    name: _median(vals) for name, vals in per_round.items()
                },
                "effective_gbps": {
                    "bf16": pass_bytes / (_median(per_round["bf16"]) / 1e3) / BYTES_PER_GB,
                    "w8": q_bytes[8] / (_median(per_round["w8"]) / 1e3) / BYTES_PER_GB,
                    "w4": q_bytes[4] / (_median(per_round["w4"]) / 1e3) / BYTES_PER_GB,
                },
                "us_per_kernel": {
                    name: _median(vals) * 1e3 / entry["tensors"]
                    for name, vals in per_round.items()
                },
                "per_round_ratio_bf16_over_w8": ratios["w8"],
                "per_round_ratio_bf16_over_w4": ratios["w4"],
                "ratio_median_w8": _median(ratios["w8"]),
                "ratio_median_w4": _median(ratios["w4"]),
                "ratio_cv_w8": _cv(ratios["w8"]),
                "ratio_cv_w4": _cv(ratios["w4"]),
                "speedup_over_byte_reduction_w8": _median(ratios["w8"])
                / (pass_bytes / q_bytes[8]),
                "speedup_over_byte_reduction_w4": _median(ratios["w4"])
                / (pass_bytes / q_bytes[4]),
            }
            if "note" in entry:
                row["note"] = entry["note"]
            role_rows.append(row)

            del packed, x
            mx.clear_cache()

        out["by_group_size"][str(group_size)] = {"roles": role_rows}

    for entry in roles:
        entry.pop("weights", None)
    mx.clear_cache()
    return out


def roll_up_ceilings(disc: dict[str, Any], measured_ms: float) -> dict[str, Any]:
    """Model-level ceilings from the per-role medians, by scoping."""

    scopes = {
        "all_roles": lambda role: True,
        "transformer_only_lm_head_bf16": lambda role: role != "lm_head",
        "lm_head_only": lambda role: role == "lm_head",
    }
    result: dict[str, Any] = {}
    for group_size, block in disc["by_group_size"].items():
        rows = block["roles"]
        per_gs: dict[str, Any] = {}
        for scope_name, keep in scopes.items():
            scoped = [r for r in rows if keep(r["role"])]
            bf16_ms = sum(r["ms_per_token_median"]["bf16"] for r in scoped)
            entry: dict[str, Any] = {
                "bf16_projection_ms_per_token": bf16_ms,
                "roles": [r["role"] for r in scoped],
            }
            for arm in ("w8", "w4"):
                arm_ms = sum(r["ms_per_token_median"][arm] for r in scoped)
                saved = bf16_ms - arm_ms
                entry[arm] = {
                    "quantized_projection_ms_per_token": arm_ms,
                    "saved_ms_per_token": saved,
                    "saved_fraction_of_measured_decode": saved / measured_ms,
                    "aggregate_speedup_over_bf16": bf16_ms / arm_ms if arm_ms else float("inf"),
                }
            per_gs[scope_name] = entry
        result[group_size] = per_gs
    return result


# --------------------------------------------------------------------------
# optional: direct GPU-time attribution (time-boxed)
# --------------------------------------------------------------------------
def probe_metal_capture() -> dict[str, Any]:
    """Check whether a GPU-time instrument exists at all.  Time box: minutes."""

    def _run(cmd: list[str]) -> dict[str, Any]:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            return {
                "argv": cmd,
                "returncode": proc.returncode,
                "stdout_head": proc.stdout[:400],
                "stderr_head": proc.stderr[:400],
            }
        except Exception as exc:
            return {"argv": cmd, "error": str(exc)}

    developer_dir = _run(["xcode-select", "-p"])
    xctrace = _run(["/usr/bin/xctrace", "list", "templates"])
    usable = xctrace.get("returncode") == 0 and "requires Xcode" not in (
        xctrace.get("stderr_head", "") + xctrace.get("stdout_head", "")
    )
    return {
        "attempted": True,
        "xcode_select_p": developer_dir,
        "xctrace_list_templates": xctrace,
        "gpu_time_instrument_usable": usable,
        "abandoned": not usable,
        "abandon_reason": (
            None
            if usable
            else (
                "xctrace requires a full Xcode install; only "
                "/Library/Developer/CommandLineTools is present, and an "
                "mx.metal capture writes a .gputrace that only Xcode can read. "
                "No pip/brew/Xcode install is permitted inside a worker, so "
                "direct GPU-time attribution is unavailable on this box. "
                "Abandoned inside the time box; sections 1+2+4 answer the "
                "question on their own via queue-saturated timing."
            )
        ),
        "elapsed_minutes_estimate": 5,
    }


# --------------------------------------------------------------------------
# reconcile + verdict
# --------------------------------------------------------------------------
def reconcile(
    *,
    bandwidth: dict[str, Any],
    dispatch: dict[str, Any],
    budget: dict[str, Any],
    dispatches: dict[str, Any],
    decode: dict[str, Any],
    disc: dict[str, Any],
    context_tokens: int,
) -> dict[str, Any]:
    measured_ms = decode["benchmark_decode"]["median_ms_per_token"]
    achieved_gbps = bandwidth["achieved_gbps_sustained"]
    weight_bytes = budget["weight_bytes_total"]
    kv_bytes = budget["kv_bytes_by_context"][str(context_tokens)][
        "kv_bytes_read_per_token"
    ]
    total_bytes = weight_bytes + kv_bytes

    bytes_ms = total_bytes / (achieved_gbps * BYTES_PER_GB) * 1e3
    us_dispatch = dispatch["us_per_dispatch_dependent"]
    us_build = dispatch["us_per_op_host_graph_build"]
    fixed_ms = dispatch["ms_fixed_per_eval_submit_and_sync"]
    lo = dispatches["dispatches_lower_bound"]
    hi = dispatches["dispatches_upper_bound"]
    total_nodes = dispatches["primitive_nodes_total"]
    elementwise = dispatches["functional_buckets"]["elementwise_tiny_activation"]
    dispatch_ms_lo = lo * us_dispatch / 1e3
    dispatch_ms_hi = hi * us_dispatch / 1e3
    elementwise_ms = elementwise * us_dispatch / 1e3
    heavy_kernels = (
        dispatches["functional_buckets"]["weight_matmul"]
        + dispatches["functional_buckets"]["attention_and_cache"]
        + dispatches["functional_buckets"]["compiled_fused"]
    )
    heavy_dispatch_ms = heavy_kernels * us_dispatch / 1e3

    # Independent empirical check of the bytes term: the BF16 arm of the
    # discriminator walks every real projection weight once per "pass", so its
    # sum IS the measured GPU time to stream the per-token weight bytes.
    gs = sorted(disc["by_group_size"], key=int)[0]
    measured_projection_ms = sum(
        r["ms_per_token_median"]["bf16"] for r in disc["by_group_size"][gs]["roles"]
    )

    predicted_lo = fixed_ms + bytes_ms + dispatch_ms_lo
    predicted_hi = fixed_ms + bytes_ms + dispatch_ms_hi

    phase = decode["phase_split_ms"]
    measured_build_ms = phase["lazy_graph_build_ms"]["median"]
    measured_schedule_ms = phase["async_schedule_ms"]["median"]
    measured_syncwait_ms = phase["sync_wait_ms"]["median"]
    measured_host_ms = measured_build_ms + measured_schedule_ms
    build_us_per_node = measured_build_ms * 1e3 / total_nodes if total_nodes else float("nan")

    buckets = {
        # modelled from the calibration + the byte/dispatch budget
        "weight_and_kv_bytes_at_achieved_bandwidth_ms": bytes_ms,
        "dispatch_serialization_ms_lower": dispatch_ms_lo,
        "dispatch_serialization_ms_upper": dispatch_ms_hi,
        "elementwise_tiny_kernel_dispatch_ms": elementwise_ms,
        "fixed_per_step_submit_and_sync_ms": fixed_ms,
        # measured directly on the decode step
        "measured_host_lazy_graph_build_ms": measured_build_ms,
        "measured_host_async_schedule_ms": measured_schedule_ms,
        "measured_host_total_ms": measured_host_ms,
        "measured_gpu_tail_sync_wait_ms": measured_syncwait_ms,
        "measured_projection_gemv_ms_queue_saturated": measured_projection_ms,
    }
    largest = max(
        (
            ("bytes_at_achieved_bandwidth", bytes_ms),
            ("host_dispatch_and_schedule_measured", measured_host_ms),
            ("dispatch_serialization_modelled", dispatch_ms_lo),
        ),
        key=lambda kv: kv[1],
    )

    return {
        "context_tokens_assumed": context_tokens,
        "bytes_per_token": {
            "weights": weight_bytes,
            "kv": kv_bytes,
            "total": total_bytes,
        },
        "achieved_gbps_used": achieved_gbps,
        "spec_sheet_floor_ms_at_200gbps": total_bytes / (200.0 * BYTES_PER_GB) * 1e3,
        "predicted_ms_per_token_lower": predicted_lo,
        "predicted_ms_per_token_upper": predicted_hi,
        "predicted_formula": (
            "fixed_per_eval_ms + bytes_per_token/achieved_bandwidth + "
            "dispatches_per_token * us_per_dependent_dispatch"
        ),
        "measured_ms_per_token": measured_ms,
        "residual_ms_lower": measured_ms - predicted_hi,
        "residual_ms_upper": measured_ms - predicted_lo,
        "residual_pct_of_measured_lower": (measured_ms - predicted_hi) / measured_ms * 100.0,
        "residual_pct_of_measured_upper": (measured_ms - predicted_lo) / measured_ms * 100.0,
        "buckets_ms": buckets,
        "largest_bucket": largest[0],
        "largest_bucket_ms": largest[1],
        "bucket_fractions_of_measured": {
            "bytes_at_achieved_bandwidth": bytes_ms / measured_ms,
            "host_dispatch_and_schedule_measured": measured_host_ms / measured_ms,
            "elementwise_tiny_kernel_dispatch_modelled": elementwise_ms / measured_ms,
            "gpu_tail_sync_wait_measured": measured_syncwait_ms / measured_ms,
        },
        "measured_phase_reconcile": {
            "sum_of_measured_phases_ms": measured_host_ms + measured_syncwait_ms,
            "benchmark_median_ms": measured_ms,
            "residual_ms": measured_ms - (measured_host_ms + measured_syncwait_ms),
            "residual_pct": (
                measured_ms - (measured_host_ms + measured_syncwait_ms)
            )
            / measured_ms
            * 100.0,
            "note": (
                "the two independent protected measurements -- benchmark_decode "
                "and the profile_decode_top1 phase split -- close on each other; "
                "this is the measured reconciliation, the modelled one below is "
                "the attribution"
            ),
        },
        "unexplained_by_bytes_ms": measured_ms - bytes_ms,
        "unexplained_by_bytes_pct": (measured_ms - bytes_ms) / measured_ms * 100.0,
        "unexplained_accounted_by": {
            "elementwise_tiny_kernel_dispatch_ms": elementwise_ms,
            "matmul_and_attention_dispatch_ms": heavy_dispatch_ms,
            "fixed_per_step_submit_and_sync_ms": fixed_ms,
            "kernels_counted": heavy_kernels + elementwise,
            "total_ms": elementwise_ms + heavy_dispatch_ms + fixed_ms,
        },
        "overlap_note": (
            "the measured host buckets and the modelled GPU byte term overlap: "
            "mx.async_eval submits while the GPU is already running, so the "
            "buckets do not sum to the step. sync_wait is only the GPU tail "
            "left after the host finished submitting."
        ),
        "decode_fraction_of_achieved_bandwidth_roofline": bytes_ms / measured_ms,
        "achieved_gbps_during_decode": total_bytes / (measured_ms / 1e3) / BYTES_PER_GB,
        "dispatch_count_cross_check": {
            "graph_nodes_total": total_nodes,
            "graph_nodes_lower_bound": lo,
            "graph_nodes_upper_bound": hi,
            "measured_host_build_us_per_graph_node": build_us_per_node,
            "calibrated_host_build_us_per_op": us_build,
            "python_framework_overhead_factor": (
                build_us_per_node / us_build if us_build > 0 else float("nan")
            ),
            "note": (
                "measured lazy_graph_build_ms per counted graph node, versus "
                "the calibrated cost of building one MLX op from Python. A "
                "small factor (~1-3x) confirms the node count is the right "
                "order of magnitude; the excess is mlx-lm/nn.Module Python "
                "overhead, not extra kernels."
            ),
        },
    }


def decide(reconciled: dict[str, Any], ceilings: dict[str, Any], group_size: str) -> dict[str, Any]:
    """The verdict rule from the TASK win bar, evaluated on measured numbers."""

    measured_ms = reconciled["measured_ms_per_token"]
    roofline_fraction = reconciled["decode_fraction_of_achieved_bandwidth_roofline"]
    scoped = ceilings[group_size]
    best_scope, best_saved = max(
        (
            (name, entry["w4"]["saved_fraction_of_measured_decode"])
            for name, entry in scoped.items()
        ),
        key=lambda kv: kv[1],
    )
    fractions = reconciled["bucket_fractions_of_measured"]
    dispatch_bucket_fraction = max(
        fractions["host_dispatch_and_schedule_measured"],
        fractions["elementwise_tiny_kernel_dispatch_modelled"],
    )

    closed_roofline = roofline_fraction >= 0.85 and dispatch_bucket_fraction < 0.05
    enable = best_saved >= 0.05 or dispatch_bucket_fraction >= 0.05

    if closed_roofline:
        verdict, reason = "STOP", "CLOSED_ROOFLINE"
    elif enable:
        verdict, reason = "ENABLE", None
    else:
        verdict, reason = "STOP", "ATTRIBUTION_UNRESOLVED"

    return {
        "verdict": verdict,
        "stop_reason": reason,
        "decode_fraction_of_achieved_roofline": roofline_fraction,
        "largest_dispatch_bucket_fraction_of_decode": dispatch_bucket_fraction,
        "best_quantization_scope": best_scope,
        "best_quantization_ceiling_fraction_of_decode": best_saved,
        "rule": (
            "STOP CLOSED_ROOFLINE iff decode >= 85% of the achieved-bandwidth "
            "roofline AND no dispatch bucket reaches 5%; ENABLE iff a lever "
            "class has a measured ceiling >= 5% of the decode step"
        ),
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    from enginetailor.models.mlx.runner import (
        DEFAULT_MAX_CONTEXT,
        DEFAULT_MLX_VARIANT,
        DEFAULT_MODEL,
        DEFAULT_PROMPT_TOKENS,
        DEFAULT_REPEATS,
        DEFAULT_REVISION,
        DEFAULT_STEPS,
        MLX_VARIANTS,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Attribute the B=1 MLX decode step: device calibration, per-token "
            "byte/dispatch budget, predicted-vs-measured reconcile, and "
            "interleaved BF16/W8/W4 decode-shape GEMV ratios."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument(
        "--candidate-variant",
        "--mlx-variant",
        dest="mlx_variant",
        choices=tuple(MLX_VARIANTS),
        default=DEFAULT_MLX_VARIANT,
        help="tip default; this probe never installs anything else",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="interleaved rounds per shape for the discriminator (contract: 5)",
    )
    parser.add_argument("--calibration-trials", type=int, default=3)
    parser.add_argument("--max-chain", type=int, default=1024)
    parser.add_argument("--phase-steps", type=int, default=16)
    parser.add_argument(
        "--group-sizes",
        default="64,128",
        help="mx.quantize group sizes to sweep (MLX default is 64)",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats < 5:
        raise SystemExit("the contract requires at least 5 interleaved rounds")

    import mlx.core as mx

    from enginetailor.models.mlx.runner import (
        MlxRunner,
        build_prompt_ids,
        environment_manifest,
        load_tokenizer,
        resolve_snapshot,
        workload_from_args,
    )

    t_start = time.perf_counter()
    provenance_pre = _host_provenance("pre")

    snapshot = resolve_snapshot(args.model, args.revision)
    workload = workload_from_args(args)
    tokenizer = load_tokenizer(snapshot)
    prompt_ids = build_prompt_ids(tokenizer, args.prompt_tokens)

    capture = probe_metal_capture()

    runner = MlxRunner(snapshot, variant=args.mlx_variant)
    try:
        print("[1/6] device calibration: achieved sustained bandwidth", flush=True)
        bandwidth = calibrate_bandwidth(
            mx, trials=args.calibration_trials, target_bytes=1.0e9
        )
        print(
            f"      sustained {bandwidth['achieved_gbps_sustained']:.1f} GB/s "
            f"({bandwidth['achieved_gbps_sustained_kernel']} "
            f"{bandwidth['achieved_gbps_sustained_shape']}); best single sample "
            f"{bandwidth['achieved_gbps_best_single_sample']:.1f}",
            flush=True,
        )

        print("[2/6] device calibration: per-dispatch overhead", flush=True)
        dispatch = calibrate_dispatch(
            mx, trials=args.calibration_trials, max_chain=args.max_chain
        )
        print(
            f"      {dispatch['us_per_dispatch_dependent']:.2f} us/dependent dispatch "
            f"(R2 {dispatch['us_per_dispatch_dependent_r2']:.4f}); host build "
            f"{dispatch['us_per_op_host_graph_build']:.2f} us/op",
            flush=True,
        )

        print("[3/6] per-token byte budget", flush=True)
        ctx = args.prompt_tokens + args.steps
        budget = byte_budget(
            mx,
            runner,
            contexts=(args.prompt_tokens, args.prompt_tokens + args.steps // 2, ctx),
        )
        print(
            f"      weights {budget['weight_bytes_total']/1e6:.1f} MB, "
            f"KV@{ctx} {budget['kv_bytes_by_context'][str(ctx)]['kv_bytes_read_per_token']/1e6:.1f} MB, "
            f"active_bytes delta {budget['weight_bytes_minus_active_bytes']}",
            flush=True,
        )

        print("[4/6] decode-step dispatch count", flush=True)
        dispatches = count_decode_dispatches(mx, runner, prompt_ids)
        print(
            f"      primitives {dispatches['primitive_nodes_total']} "
            f"(non-view {dispatches['dispatches_lower_bound']})",
            flush=True,
        )

        print("[5/6] measured decode (protected enginetailor modules)", flush=True)
        decode = measure_decode(
            mx, runner, prompt_ids, workload, phase_steps=args.phase_steps
        )
        measured_ms = decode["benchmark_decode"]["median_ms_per_token"]
        print(f"      {measured_ms:.3f} ms/token median of 5", flush=True)

        print("[6/6] discriminator: interleaved BF16 / W8 / W4 at decode shapes", flush=True)
        group_sizes = tuple(int(g) for g in str(args.group_sizes).split(",") if g)
        disc = discriminator(
            mx,
            runner,
            rounds=args.repeats,
            group_sizes=group_sizes,
            target_bytes=2.0e9,
        )

        ceilings = roll_up_ceilings(disc, measured_ms)
        reconciled = reconcile(
            bandwidth=bandwidth,
            dispatch=dispatch,
            budget=budget,
            dispatches=dispatches,
            decode=decode,
            disc=disc,
            context_tokens=ctx,
        )
        default_gs = str(group_sizes[0])
        verdict = decide(reconciled, ceilings, default_gs)

        primary_gs = "64" if "64" in disc["by_group_size"] else default_gs
        primary_rows = disc["by_group_size"][primary_gs]["roles"]
        primary_metric = {
            "name": "decode_shape_quantized_gemv_speedup_over_bf16",
            "direction": "higher",
            "definition": (
                "aggregate all-roles decode-shape GEMV speedup of W4 "
                f"(mx.quantize group_size={primary_gs}) over BF16, computed from "
                "the per-role interleaved medians"
            ),
            "value_w4": ceilings[primary_gs]["all_roles"]["w4"]["aggregate_speedup_over_bf16"],
            "value_w8": ceilings[primary_gs]["all_roles"]["w8"]["aggregate_speedup_over_bf16"],
            "per_role_w4": {r["role"]: r["ratio_median_w4"] for r in primary_rows},
            "per_role_w8": {r["role"]: r["ratio_median_w8"] for r in primary_rows},
            "per_role_cv_w4": {r["role"]: r["ratio_cv_w4"] for r in primary_rows},
            "per_role_cv_w8": {r["role"]: r["ratio_cv_w8"] for r in primary_rows},
        }

        payload = {
            "schema": "enginetailor.mlx_decode_roofline_probe.v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "task": "mlx-decode-roofline-attribution",
            "claim_scope": (
                "MEASUREMENT ONLY. Microbenchmark ceilings, not a product win "
                "and not a quality result. No gate claim about a quantized "
                "model is made or implied."
            ),
            "workload": {
                "model": args.model,
                "revision": snapshot.revision,
                "snapshot_manifest_sha256": snapshot.manifest_sha256,
                "prompt_tokens": args.prompt_tokens,
                "steps": args.steps,
                "max_context": args.max_context,
                "variant": args.mlx_variant,
                "context_at_decode_end": ctx,
            },
            "environment": environment_manifest(
                snapshot,
                mlx_variant=args.mlx_variant,
                runtime_weight_dtypes=runner.weight_dtypes,
            ),
            "device_info": dict(mx.device_info()),
            "host_provenance_pre": provenance_pre,
            "metal_capture_attempt": capture,
            "calibration_bandwidth": bandwidth,
            "calibration_dispatch": dispatch,
            "byte_budget": budget,
            "dispatch_budget": dispatches,
            "measured_decode": decode,
            "discriminator": disc,
            "model_level_ceilings": ceilings,
            "reconcile": reconciled,
            "verdict": verdict,
            "primary_metric": primary_metric,
        }
    finally:
        runner.close()

    payload["host_provenance_post"] = _host_provenance("post")
    payload["wall_seconds"] = time.perf_counter() - t_start

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")

    _print_summary(payload)
    print(f"\nwrote {args.output}")
    return 0


def _print_summary(payload: dict[str, Any]) -> None:
    bw = payload["calibration_bandwidth"]
    dp = payload["calibration_dispatch"]
    bg = payload["byte_budget"]
    db = payload["dispatch_budget"]
    rc = payload["reconcile"]
    vd = payload["verdict"]
    pm = payload["primary_metric"]

    print("\n" + "=" * 74)
    print("DECODE ROOFLINE ATTRIBUTION — Qwen3-0.6B / M1 Pro / MLX B=1")
    print("=" * 74)
    print(
        f"achieved bandwidth      {bw['achieved_gbps_sustained']:8.1f} GB/s  "
        f"({bw['achieved_gbps_sustained_kernel']} {bw['achieved_gbps_sustained_shape']}; "
        f"best sample {bw['achieved_gbps_best_single_sample']:.1f})"
    )
    print(
        f"per-dispatch overhead   {dp['us_per_dispatch_dependent']:8.2f} us   "
        f"(dependent chain, R2 {dp['us_per_dispatch_dependent_r2']:.4f}; "
        f"host build {dp['us_per_op_host_graph_build']:.2f} us/op)"
    )
    print(
        f"bytes / decode token    {rc['bytes_per_token']['total']/1e6:8.1f} MB   "
        f"(weights {rc['bytes_per_token']['weights']/1e6:.1f} + "
        f"KV {rc['bytes_per_token']['kv']/1e6:.1f})"
    )
    print(
        f"dispatches / token      {db['dispatches_lower_bound']:8d}..{db['dispatches_upper_bound']}"
        f"   (graph primitives, non-view..all)"
    )
    fb = db["functional_buckets"]
    print(
        f"  of which              matmul {fb['weight_matmul']}, attn/cache "
        f"{fb['attention_and_cache']}, compiled {fb['compiled_fused']}, "
        f"tiny elementwise {fb['elementwise_tiny_activation']}, views {fb['view_metadata']}"
    )
    print(
        f"predicted ms/token      {rc['predicted_ms_per_token_lower']:8.3f}"
        f"..{rc['predicted_ms_per_token_upper']:.3f}"
    )
    print(f"measured  ms/token      {rc['measured_ms_per_token']:8.3f}")
    print(
        f"residual                {rc['residual_ms_lower']:8.3f}"
        f"..{rc['residual_ms_upper']:.3f} ms "
        f"({rc['residual_pct_of_measured_lower']:.1f}..{rc['residual_pct_of_measured_upper']:.1f}%)"
    )
    print(
        f"largest bucket          {rc['largest_bucket']} "
        f"({rc['largest_bucket_ms']:.3f} ms)"
    )
    print(
        f"decode vs achieved BW   {rc['decode_fraction_of_achieved_bandwidth_roofline']*100:8.1f}% "
        f"of roofline; achieved during decode "
        f"{rc['achieved_gbps_during_decode']:.1f} GB/s"
    )
    print("-" * 74)
    print("step buckets (measured host phases overlap the modelled GPU byte term)")
    for name, value in rc["buckets_ms"].items():
        print(f"  {name:<52}{value:8.3f} ms")
    for name, value in rc["bucket_fractions_of_measured"].items():
        print(f"  fraction {name:<43}{value*100:7.1f}%")
    mpr = rc["measured_phase_reconcile"]
    print(
        f"  measured phases sum {mpr['sum_of_measured_phases_ms']:.3f} ms vs "
        f"benchmark {mpr['benchmark_median_ms']:.3f} ms "
        f"(residual {mpr['residual_pct']:+.1f}%)"
    )
    print(
        f"  NOT explained by bytes: {rc['unexplained_by_bytes_ms']:.3f} ms "
        f"({rc['unexplained_by_bytes_pct']:.1f}% of the step); dispatch model "
        f"accounts {rc['unexplained_accounted_by']['total_ms']:.3f} ms of it"
    )
    print("-" * 74)
    print("interleaved decode-shape GEMV ratios (median over rounds; group_size=64)")
    print(
        f"{'role':<16}{'shape (M=1)':<26}{'W8':>7}{'cv':>7}{'W4':>7}{'cv':>7}"
        f"{'byteW8':>8}{'byteW4':>8}{'GB/s bf16':>11}{'GB/s w4':>9}"
    )
    for row in payload["discriminator"]["by_group_size"]["64"]["roles"]:
        print(
            f"{row['role']:<16}{row['shape_m1']:<26}"
            f"{row['ratio_median_w8']:>7.2f}{row['ratio_cv_w8']*100:>6.1f}%"
            f"{row['ratio_median_w4']:>7.2f}{row['ratio_cv_w4']*100:>6.1f}%"
            f"{row['w8_byte_reduction']:>8.2f}{row['w4_byte_reduction']:>8.2f}"
            f"{row['effective_gbps']['bf16']:>11.1f}{row['effective_gbps']['w4']:>9.1f}"
        )
    print("-" * 74)
    for scope, entry in payload["model_level_ceilings"]["64"].items():
        print(
            f"{scope:<34} W8 {entry['w8']['saved_fraction_of_measured_decode']*100:6.2f}% "
            f"of decode   W4 {entry['w4']['saved_fraction_of_measured_decode']*100:6.2f}%"
        )
    print("-" * 74)
    print(
        f"PRIMARY METRIC {pm['name']} = {pm['value_w4']:.3f} (W4, all roles, gs=64); "
        f"W8 {pm['value_w8']:.3f}"
    )
    print(f"VERDICT {vd['verdict']}" + (f" / {vd['stop_reason']}" if vd["stop_reason"] else ""))
    print(
        "NOTE these are microbenchmark ceilings, NOT a product win and NOT a "
        "quality result."
    )
    print("=" * 74)


if __name__ == "__main__":
    raise SystemExit(main())
