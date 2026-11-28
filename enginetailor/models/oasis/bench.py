"""Oasis-500M rollout benchmark: `ms_per_frame_saturated`, median of 5.

    python -m enginetailor.models.oasis.bench --num-frames 200 --ddim-steps 10 --repeats 5
    python -m enginetailor.models.oasis.bench --num-frames 40 --profile --profile-at saturated

## The metric, and why the split is not optional

`generate.py`'s outer loop computes `start_frame = max(0, i + 1 - max_frames)`
with `max_frames = 32`.  For `i < 31` the window GROWS (2, 3, ... 32) and every
frame runs a different shape; from `i >= 31` it saturates and the DiT input is a
constant `(1, 32, 16, 18, 32)`.  Those are two different workloads sharing one
loop, so **`ms_per_frame_saturated` is measured over `i >= 31` only** and the
ramp is reported beside it, never averaged in.  At `--num-frames 200` the
saturated region is 169 frames x `--ddim-steps` denoiser calls.

Timing is CUDA-event based on the compute stream: one event per frame, elapsed
between consecutive events.  For a launch-bound workload that is the right
instrument precisely because events sit *in stream order* — the host-side gaps
between kernels land inside the interval rather than being edited out, which is
what a `self_device_time_total` sum would do (EXPERIENCE: "profile_ops/roofline
attribute GPU-BUSY only ... close the wall ledger first").

## The profile ledger

`--profile` reports wall, GPU-busy, wall-minus-busy, host launch count, and the
number of host scalar reads (`aten::_local_scalar_dense`) for a handful of
frames, then the top kernels and a coarse bucket split (GEMM / attention /
elementwise / copy-cast).
That ledger — not a kernel table — is what tells you whether a rollout is
launch-bound, and it is the discriminator the graph-replay recipe asks for.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

DEFAULT_RUN_DIR = "runs/oasis500m-sm100-bringup"

_BUCKETS = (
    ("gemm", ("gemm", "cutlass", "sm100", "cublas", "ampere", "s16816", "nn_", "nt_", "tn_")),
    ("attention", ("attention", "flash", "fmha", "mha", "softmax", "sdpa")),
    ("copy_cast", ("copy", "cast", "convert", "contiguous", "vectorized_elementwise_kernel<.*copy",
                   "direct_copy", "CatArrayBatchedCopy")),
    ("elementwise", ("elementwise", "vectorized", "unrolled", "pointwise", "reduce",
                     "layer_norm", "LayerNorm", "GELU", "gelu", "silu", "mul", "add")),
)


def _bucket(name):
    low = name.lower()
    for label, needles in _BUCKETS:
        if any(needle.lower() in low for needle in needles):
            return label
    return "other"


def build_engine(path, device="cuda"):
    """Load the model once and put the requested variant behind the seam."""
    from enginetailor.models.oasis.loader import import_reference, load_oasis
    from enginetailor.models.oasis.model import OasisRollout

    reference = import_reference()
    dit, vae, provenance = load_oasis(device=device)
    engine = OasisRollout(dit, vae, device=device)
    select_arm(engine, path)
    return engine, reference, provenance


def select_arm(engine, path):
    """Point the seam at one arm.  Cheap and exactly reversible, so an A/B can
    flip arms every round instead of every process."""
    if path == "oracle":
        engine.disable_candidate()
    else:
        engine.enable_candidate(path)
    return None if path == "oracle" else engine.forward_candidate


def rollout_once(engine, x0, actions, num_frames, ddim_steps, n_prompt_frames,
                 seed, path):
    """One full rollout, returning (per_frame_ms, saturation_index, latents)."""
    import torch

    events = [torch.cuda.Event(enable_timing=True)]
    frame_index = []

    def frame_hook(i, start_frame):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)
        frame_index.append(i)

    forward = select_arm(engine, path)
    torch.cuda.synchronize()
    events[0].record()
    latents = engine.rollout(
        x=x0, actions=actions, total_frames=num_frames, ddim_steps=ddim_steps,
        n_prompt_frames=n_prompt_frames, seed=seed, forward=forward,
        frame_hook=frame_hook,
    )
    torch.cuda.synchronize()

    per_frame = {
        i: events[k].elapsed_time(events[k + 1])
        for k, i in enumerate(frame_index)
    }
    return per_frame, latents


def summarize(per_frame, max_frames):
    """Split a rollout's per-frame times at the window-saturation boundary."""
    saturated_from = max_frames - 1
    ramp = [ms for i, ms in per_frame.items() if i < saturated_from]
    saturated = [ms for i, ms in per_frame.items() if i >= saturated_from]
    return {
        "saturated_from_frame": saturated_from,
        "ramp_frames": len(ramp),
        "saturated_frames": len(saturated),
        "ms_per_frame_ramp": statistics.mean(ramp) if ramp else None,
        "ms_per_frame_saturated": statistics.mean(saturated) if saturated else None,
        "ms_per_frame_saturated_median": statistics.median(saturated) if saturated else None,
    }


def profile_rollout(engine, x0, actions, ddim_steps, n_prompt_frames, seed,
                    path, at, max_frames, topk=18):
    """Wall / GPU-busy / launch-count ledger over a few frames of one region."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    # Reach the region of interest first, then profile the next few frames.
    if at == "saturated":
        settle_to, profile_frames = max_frames + 1, 3
    else:
        settle_to, profile_frames = 4, 3
    total = settle_to + profile_frames

    forward = select_arm(engine, path)
    state = {"prof": None, "t0": None, "wall": 0.0, "frames": 0}

    def frame_hook(i, start_frame):
        if i == settle_to - 1:
            torch.cuda.synchronize()
            state["prof"] = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False, with_stack=False,
            )
            state["prof"].__enter__()
            state["t0"] = time.perf_counter()
        elif state["prof"] is not None:
            state["frames"] += 1

    latents = engine.rollout(
        x=x0, actions=actions, total_frames=total, ddim_steps=ddim_steps,
        n_prompt_frames=n_prompt_frames, seed=seed, forward=forward,
        frame_hook=frame_hook,
    )
    torch.cuda.synchronize()
    state["wall"] = (time.perf_counter() - state["t0"]) * 1e3
    prof = state["prof"]
    prof.__exit__(None, None, None)

    averages = prof.key_averages()
    # Only true device events count toward GPU busy / launches. key_averages()
    # also attributes device time to the `aten::` op that launched a kernel, so
    # summing everything with self_device_time_total > 0 double-counts the work.
    device_type = torch.autograd.DeviceType
    device_events = [
        e for e in averages
        if e.device_type == device_type.CUDA and e.self_device_time_total > 0
    ]
    busy_us = sum(e.self_device_time_total for e in device_events)
    launches = sum(e.count for e in device_events)
    cpu_self_us = sum(
        e.self_cpu_time_total for e in averages if e.device_type == device_type.CPU
    )
    # Count the sync PRIMITIVE only. `Tensor.item()` records BOTH `aten::item`
    # and the `aten::_local_scalar_dense` it dispatches to, so summing the pair
    # double-counts every call. Note a scalar read off a CPU tensor also lands
    # here and is not a device sync — check the source before attributing.
    syncs = sum(e.count for e in averages if e.key == "aten::_local_scalar_dense")

    buckets = {}
    for event in device_events:
        label = _bucket(event.key)
        entry = buckets.setdefault(label, {"us": 0.0, "launches": 0})
        entry["us"] += event.self_device_time_total
        entry["launches"] += event.count

    frames = max(state["frames"], 1)
    forwards = frames * ddim_steps
    ledger = {
        "region": at,
        "frames_profiled": frames,
        "denoiser_forwards": forwards,
        "wall_ms_per_frame": state["wall"] / frames,
        "gpu_busy_ms_per_frame": busy_us / 1e3 / frames,
        "wall_minus_busy_ms_per_frame": (state["wall"] - busy_us / 1e3) / frames,
        "cpu_self_ms_per_frame": cpu_self_us / 1e3 / frames,
        "launches_per_frame": launches / frames,
        "launches_per_forward": launches / forwards,
        "host_scalar_reads_per_frame": syncs / frames,
        "host_scalar_reads_per_forward": syncs / forwards,
        "buckets": {
            label: {
                "gpu_ms_per_frame": entry["us"] / 1e3 / frames,
                "launches_per_forward": entry["launches"] / forwards,
            }
            for label, entry in sorted(
                buckets.items(), key=lambda kv: -kv[1]["us"]
            )
        },
        "top_kernels": [
            {
                "name": e.key[:78],
                "gpu_ms_per_frame": e.self_device_time_total / 1e3 / frames,
                "launches_per_forward": e.count / forwards,
            }
            for e in sorted(
                device_events, key=lambda e: -e.self_device_time_total
            )[:topk]
        ],
    }
    return ledger


def print_ledger(ledger):
    print(f"\n  profile ledger — {ledger['region']} region, "
          f"{ledger['frames_profiled']} frames "
          f"({ledger['denoiser_forwards']} denoiser forwards)")
    print(f"    wall              {ledger['wall_ms_per_frame']:9.2f} ms/frame")
    print(f"    GPU busy          {ledger['gpu_busy_ms_per_frame']:9.2f} ms/frame")
    print(f"    wall - busy       {ledger['wall_minus_busy_ms_per_frame']:9.2f} ms/frame"
          f"   <- host-side gap")
    print(f"    CPU self          {ledger['cpu_self_ms_per_frame']:9.2f} ms/frame")
    print(f"    launches          {ledger['launches_per_frame']:9.0f} /frame "
          f"= {ledger['launches_per_forward']:.0f} /denoiser forward")
    print(f"    host scalar reads {ledger['host_scalar_reads_per_frame']:9.0f} /frame "
          f"= {ledger['host_scalar_reads_per_forward']:.0f} /denoiser forward")
    print("    buckets (GPU time):")
    for label, entry in ledger["buckets"].items():
        print(f"      {label:<12} {entry['gpu_ms_per_frame']:7.2f} ms/frame   "
              f"{entry['launches_per_forward']:6.0f} launches/forward")
    print("    top kernels:")
    for kernel in ledger["top_kernels"]:
        print(f"      {kernel['gpu_ms_per_frame']:7.3f} ms/frame  "
              f"{kernel['launches_per_forward']:5.0f}/fwd  {kernel['name']}")




def measure_arm(engine, x0, actions, args, arm, repeat):
    """One timed rollout on one arm, split at the saturation boundary."""
    per_frame, _ = rollout_once(
        engine, x0, actions, args.num_frames, args.ddim_steps,
        args.n_prompt_frames, args.seed, arm,
    )
    summary = summarize(per_frame, engine.max_frames)
    summary["arm"] = arm
    summary["repeat"] = repeat
    summary["per_frame_ms"] = {str(k): v for k, v in per_frame.items()}
    return summary


def arm_stats(summaries, noise_pct, noise_ms, ddim_steps):
    saturated = [s["ms_per_frame_saturated"] for s in summaries]
    ramp = [s["ms_per_frame_ramp"] for s in summaries]
    median = statistics.median(saturated)
    low, high = min(saturated), max(saturated)
    allowed = max(median * noise_pct / 100.0, noise_ms)
    return {
        "ms_per_frame_saturated": median,
        "ms_per_frame_saturated_samples": saturated,
        "ms_per_frame_saturated_min": low,
        "ms_per_frame_saturated_max": high,
        "ms_per_denoiser_forward_saturated": median / ddim_steps,
        "ms_per_frame_ramp": statistics.median(ramp),
        "ms_per_frame_ramp_samples": ramp,
        "observed_span": high - low,
        "allowed_span": allowed,
        "noise_ok": (high - low) <= allowed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-frames", type=int, default=200)
    ap.add_argument("--ddim-steps", type=int, default=10)
    ap.add_argument("--n-prompt-frames", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--path", default="oracle",
                    choices=["oracle", "eager", "const_tables", "graph", "compile"])
    ap.add_argument("--ab", default=None,
                    help="comma-separated arms measured ROUND-BLOCKED in one "
                         "process, e.g. --ab oracle,graph")
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed warmup rollouts per arm (must reach saturation)")
    ap.add_argument("--warmup-frames", type=int, default=36)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-at", default="saturated", choices=["saturated", "ramp"])
    ap.add_argument("--noise-pct", type=float, default=2.0)
    ap.add_argument("--noise-ms", type=float, default=5.0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    import torch

    from enginetailor.models.oasis.loader import load_inputs

    device = "cuda"
    arms = [a.strip() for a in args.ab.split(",")] if args.ab else [args.path]

    t0 = time.perf_counter()
    engine, reference, provenance = build_engine(arms[0], device)
    properties = torch.cuda.get_device_properties(0)
    print(f"loaded Oasis-500M in {time.perf_counter() - t0:.0f}s   "
          f"gpu {properties.name} sm_{properties.major}{properties.minor}   "
          f"arms={','.join(arms)}   max_frames={engine.max_frames}")
    print(f"  DiT {provenance['dit_params']:,} params ({provenance['param_dtype']}), "
          f"reference @ {provenance['reference_git_revision'][:12]}")

    frames, actions = load_inputs(
        reference, n_prompt_frames=args.n_prompt_frames,
        total_frames=max(args.num_frames, args.warmup_frames, engine.max_frames + 8),
    )
    frames = frames.to(device)
    actions = actions.to(device)
    x0 = engine.encode_prompt(frames, n_prompt_frames=args.n_prompt_frames)

    artifact = {
        "schema": "enginetailor.oasis_rollout.v2",
        "gpu": properties.name,
        "compute_capability": f"sm_{properties.major}{properties.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "arms": arms,
        "round_blocked": bool(args.ab),
        "variant_notes": {
            arm: (engine.candidate_note(None if arm == "oracle" else arm)
                  .strip().splitlines()[0])
            for arm in arms if arm != "oracle"
        },
        "num_frames": args.num_frames,
        "ddim_steps": args.ddim_steps,
        "n_prompt_frames": args.n_prompt_frames,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "warmup_frames": args.warmup_frames,
        "seed": args.seed,
        "max_frames": engine.max_frames,
        "provenance": provenance,
        "noise_budget_pct": args.noise_pct,
        "noise_budget_ms": args.noise_ms,
        "repeat_summaries": [],
    }

    # Prewarm EVERY arm before anything is measured or profiled.  A session-first
    # cold arm is exactly how a paired A/B gets corrupted on a shared box
    # (EXPERIENCE: c16 warmup ramp), and this workload's first-touch cost per
    # shape is large enough to dominate a whole rollout (see the ramp finding).
    for arm in arms:
        for _ in range(args.warmup):
            rollout_once(engine, x0, actions, args.warmup_frames, args.ddim_steps,
                         args.n_prompt_frames, args.seed, arm)

    if args.profile:
        artifact["profile"] = {}
        for arm in arms:
            ledger = profile_rollout(
                engine, x0, actions, args.ddim_steps, args.n_prompt_frames,
                args.seed, arm, args.profile_at, engine.max_frames,
            )
            ledger["arm"] = arm
            print(f"\n  === arm: {arm} ===")
            print_ledger(ledger)
            artifact["profile"][arm] = ledger

    print("=" * 72)
    for repeat in range(args.repeats):
        # Round-blocked: each round runs every arm, so slow drift (clocks, a
        # co-tenant) lands on both arms instead of on whichever ran last.
        for arm in arms:
            summary = measure_arm(engine, x0, actions, args, arm, repeat)
            artifact["repeat_summaries"].append(summary)
            print(f"  round {repeat} {arm:<13} saturated "
                  f"{summary['ms_per_frame_saturated']:8.2f} ms/frame "
                  f"(n={summary['saturated_frames']})   ramp "
                  f"{summary['ms_per_frame_ramp']:8.2f} ms/frame "
                  f"(n={summary['ramp_frames']})")

    artifact["by_arm"] = {}
    for arm in arms:
        summaries = [s for s in artifact["repeat_summaries"] if s["arm"] == arm]
        artifact["by_arm"][arm] = arm_stats(
            summaries, args.noise_pct, args.noise_ms, args.ddim_steps)

    print("=" * 72)
    for arm in arms:
        stats = artifact["by_arm"][arm]
        print(f"  {arm:<13} ms_per_frame_saturated {stats['ms_per_frame_saturated']:9.2f} "
              f"median of {args.repeats}  (min {stats['ms_per_frame_saturated_min']:.2f} / "
              f"max {stats['ms_per_frame_saturated_max']:.2f}, span "
              f"{stats['observed_span']:.2f}, budget {stats['allowed_span']:.2f})  "
              f"{'NOISE OK' if stats['noise_ok'] else 'NOISE FAIL'}")
        print(f"  {'':<13} ms_per_denoiser_forward "
              f"{stats['ms_per_denoiser_forward_saturated']:8.2f}   "
              f"ms_per_frame_ramp {stats['ms_per_frame_ramp']:8.2f}   "
              f"ramp/sat {stats['ms_per_frame_ramp'] / stats['ms_per_frame_saturated']:.2f}x")

    # The headline arm is the LAST one named; the first is the baseline.
    primary = arms[-1]
    artifact["ms_per_frame_saturated"] = artifact["by_arm"][primary]["ms_per_frame_saturated"]
    artifact["ms_per_frame_ramp"] = artifact["by_arm"][primary]["ms_per_frame_ramp"]
    artifact["noise_ok"] = all(s["noise_ok"] for s in artifact["by_arm"].values())

    if len(arms) == 2:
        base, cand = arms
        pairs = []
        for repeat in range(args.repeats):
            b = next(s for s in artifact["repeat_summaries"]
                     if s["arm"] == base and s["repeat"] == repeat)
            c = next(s for s in artifact["repeat_summaries"]
                     if s["arm"] == cand and s["repeat"] == repeat)
            pairs.append(
                (b["ms_per_frame_saturated"] - c["ms_per_frame_saturated"])
                / b["ms_per_frame_saturated"] * 100.0
            )
        before = artifact["by_arm"][base]["ms_per_frame_saturated"]
        after = artifact["by_arm"][cand]["ms_per_frame_saturated"]
        artifact["paired_ab"] = {
            "baseline_arm": base,
            "candidate_arm": cand,
            "before_ms": before,
            "after_ms": after,
            "delta_pct_of_medians": (before - after) / before * 100.0,
            "per_round_delta_pct": pairs,
            "median_per_round_delta_pct": statistics.median(pairs),
            "all_rounds_same_sign": all(p > 0 for p in pairs) or all(p < 0 for p in pairs),
        }
        print("=" * 72)
        print(f"  PAIRED A/B  {base} -> {cand}   {before:.2f} -> {after:.2f} ms/frame   "
              f"{artifact['paired_ab']['delta_pct_of_medians']:+.2f}% "
              f"(median of per-round deltas "
              f"{artifact['paired_ab']['median_per_round_delta_pct']:+.2f}%, "
              f"consistent sign: {artifact['paired_ab']['all_rounds_same_sign']})")
    print("=" * 72)

    if args.json_out:
        output = Path(args.json_out).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(artifact, indent=2) + "\n")
        print(f"raw artifact: {output}")
    if not artifact["noise_ok"]:
        print("BENCH INVALID — repeat noise exceeded the declared budget.")
        sys.exit(1)


if __name__ == "__main__":
    main()
