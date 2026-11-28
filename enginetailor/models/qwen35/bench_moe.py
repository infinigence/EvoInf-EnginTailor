"""Frozen B16/B32 32K native Qwen3.5-MoE decode baseline."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from enginetailor.models.qwen35.gate_moe import SLUG, _gpu_admission, _hash_tensor
from enginetailor.models.qwen35.graph_decode_moe import (
    Qwen35GraphDecoder,
    Qwen35StateSnapshot,
    deterministic_prompt,
)
from enginetailor.models.qwen35.loader_moe import build_manifest, estimate_memory, load_qwen35_weights
from enginetailor.models.qwen35.model_moe import Qwen35Moe, Qwen35State


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _profile_summary(profiler) -> list[dict]:
    rows = []
    for event in profiler.key_averages():
        self_device = float(getattr(event, "self_device_time_total", 0.0))
        device = float(getattr(event, "device_time_total", 0.0))
        if self_device <= 0 and device <= 0:
            continue
        rows.append(
            {
                "name": event.key,
                "count": int(event.count),
                "self_device_us": self_device,
                "device_total_us": device,
                "self_cpu_us": float(event.self_cpu_time_total),
            }
        )
    return sorted(rows, key=lambda row: row["self_device_us"], reverse=True)


@torch.inference_mode()
def _profile(
    model: Qwen35Moe,
    state: Qwen35State,
    snapshot: Qwen35StateSnapshot,
    decoder: Qwen35GraphDecoder,
    first: torch.Tensor,
    output_dir: Path,
) -> dict:
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    snapshot.restore(state)
    model.profile_stages = True
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
    ) as eager_profile:
        model.forward(first.reshape(state.batch_size, 1), state)
        torch.cuda.synchronize()
    model.profile_stages = False
    eager_trace = output_dir / "profile-eager-stage-b16.json"
    eager_profile.export_chrome_trace(str(eager_trace))
    eager_rows = _profile_summary(eager_profile)

    decoder.restore()
    with torch.profiler.profile(activities=activities) as graph_profile:
        decoder.replay(first)
        torch.cuda.synchronize()
    graph_trace = output_dir / "profile-graph-b16.json"
    graph_profile.export_chrome_trace(str(graph_trace))
    graph_rows = _profile_summary(graph_profile)
    required = {
        "moe_gemm_route_permute_reduce": [
            row for row in eager_rows if "moe" in row["name"].lower() or "qwen35.moe" in row["name"]
        ][:20],
        "full_attention_kv_streaming": [
            row for row in eager_rows if "attention" in row["name"].lower() or "sdpa" in row["name"].lower()
        ][:20],
        "gdn": [row for row in eager_rows if "gdn" in row["name"].lower() or "delta" in row["name"].lower()][:20],
        "dense_and_lm_head": [
            row
            for row in eager_rows
            if any(token in row["name"].lower() for token in ("gemm", "mm", "lm_head", "fp8"))
        ][:30],
    }
    if any(not rows for rows in required.values()):
        missing = [name for name, rows in required.items() if not rows]
        raise RuntimeError(f"profile missed required operator roles: {missing}")
    return {
        "eager_stage_trace": str(eager_trace),
        "graph_trace": str(graph_trace),
        "required_roles": required,
        "top_eager_kernels": eager_rows[:50],
        "top_graph_kernels_and_gaps": graph_rows[:50],
    }


@torch.inference_mode()
def _bench_batch(
    model: Qwen35Moe,
    batch: int,
    context: int,
    steps: int,
    repeats: int,
    output_dir: Path,
) -> tuple[dict, dict | None]:
    torch.cuda.reset_peak_memory_stats()
    state = Qwen35State(batch, context + steps, model.device)
    prompt = deterministic_prompt(batch, context, model.vocab, model.device)
    prefill_start = torch.cuda.Event(enable_timing=True)
    prefill_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    prefill_start.record()
    logits = model.prefill(prompt, state)
    prefill_end.record()
    torch.cuda.synchronize()
    prefill_wall_ms = (time.perf_counter() - wall_start) * 1e3
    prefill_cuda_ms = prefill_start.elapsed_time(prefill_end)
    if state.length != context:
        raise RuntimeError(f"B{batch} prefill populated {state.length}, expected {context}")
    first = logits[:, -1].argmax(-1, keepdim=True)
    snapshot = Qwen35StateSnapshot.capture(state)
    decoder = Qwen35GraphDecoder(model, state, snapshot, steps=steps)
    decoder.capture(first)

    # Mandatory untimed qualification repeat from the exact snapshot.
    decoder.restore()
    qualification = decoder.replay(first)
    torch.cuda.synchronize()
    qualification_hash = _hash_tensor(qualification)
    samples = []
    for repeat in range(repeats):
        decoder.restore()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record()
        output = decoder.replay(first)
        end.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - wall) * 1e3
        cuda_ms = start.elapsed_time(end)
        if _hash_tensor(output) != qualification_hash or state.length != context + steps:
            raise RuntimeError(f"B{batch} repeat {repeat} replay drift")
        samples.append(
            {
                "repeat": repeat,
                "cuda_total_ms": cuda_ms,
                "cuda_ms_per_batch_step": cuda_ms / steps,
                "cuda_aggregate_tokens_per_s": batch * steps * 1e3 / cuda_ms,
                "wall_total_ms": wall_ms,
                "wall_tokens_per_s": batch * steps * 1e3 / wall_ms,
                "final_position": state.length - 1,
                "tokens_sha256": qualification_hash,
            }
        )
    # Freeze deployment-path peaks before profiler bookkeeping can inflate the
    # allocator counters.
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    profile = _profile(model, state, snapshot, decoder, first, output_dir) if batch == 16 else None
    cuda_times = [row["cuda_total_ms"] for row in samples]
    wall_rates = [row["wall_tokens_per_s"] for row in samples]
    cuda_rates = [row["cuda_aggregate_tokens_per_s"] for row in samples]
    result = {
        "batch": batch,
        "context": context,
        "decode_steps": steps,
        "repeats": repeats,
        "distinct_prompt_rows": int(torch.unique(prompt[:, :32], dim=0).shape[0]),
        "positions": list(range(context, context + steps)),
        "prefill_cuda_ms": prefill_cuda_ms,
        "prefill_wall_ms": prefill_wall_ms,
        "qualification_tokens_sha256": qualification_hash,
        "samples": samples,
        "median_cuda_total_ms": statistics.median(cuda_times),
        "median_cuda_ms_per_batch_step": statistics.median(cuda_times) / steps,
        "median_cuda_aggregate_tokens_per_s": statistics.median(cuda_rates),
        "p10_cuda_aggregate_tokens_per_s": _percentile(cuda_rates, 0.10),
        "p90_cuda_aggregate_tokens_per_s": _percentile(cuda_rates, 0.90),
        "median_wall_tokens_per_s": statistics.median(wall_rates),
        "p10_wall_tokens_per_s": _percentile(wall_rates, 0.10),
        "p90_wall_tokens_per_s": _percentile(wall_rates, 0.90),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
    }
    del decoder, snapshot, state, prompt, logits, qualification, output
    gc.collect()
    torch.cuda.empty_cache()
    return result, profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--decode-steps", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args(argv)
    if (args.context, args.batch_sizes, args.decode_steps, args.repeats) != (
        32768,
        [16, 32],
        128,
        5,
    ):
        parser.error("the frozen benchmark is exactly context=32768 B16/B32 steps=128 repeats=5")

    admission = _gpu_admission()
    output_dir = Path("runs") / SLUG
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    capacity = {f"b{batch}": estimate_memory(manifest, batch_size=batch) for batch in args.batch_sizes}
    if not all(row["fits"] for row in capacity.values()):
        raise RuntimeError(f"capacity estimator failed: {capacity}")
    config, weights = load_qwen35_weights(device="cuda")
    model = Qwen35Moe(config, weights, "cuda")
    results = []
    profile = None
    for batch in args.batch_sizes:
        row, batch_profile = _bench_batch(
            model, batch, args.context, args.decode_steps, args.repeats, output_dir
        )
        results.append(row)
        if batch_profile is not None:
            profile = batch_profile
        print(
            f"B{batch} CUDA {row['median_cuda_ms_per_batch_step']:.3f} ms/batch-step, "
            f"aggregate {row['median_cuda_aggregate_tokens_per_s']:.3f} tok/s, "
            f"wall {row['median_wall_tokens_per_s']:.3f} tok/s"
        )
    aggregate_samples = []
    for repeat in range(args.repeats):
        cuda_ms = sum(row["samples"][repeat]["cuda_total_ms"] for row in results)
        wall_ms = sum(row["samples"][repeat]["wall_total_ms"] for row in results)
        tokens = sum(row["batch"] * args.decode_steps for row in results)
        aggregate_samples.append(
            {
                "repeat": repeat,
                "cuda_total_ms": cuda_ms,
                "aggregate_decode_tokens_per_s": tokens * 1e3 / cuda_ms,
                "wall_tokens_per_s": tokens * 1e3 / wall_ms,
            }
        )
    primary = [row["aggregate_decode_tokens_per_s"] for row in aggregate_samples]
    artifact = {
        "schema": "enginetailor.qwen35_moe.benchmark.v1",
        "gpu_admission": admission,
        "target": {
            "context": args.context,
            "batch_sizes": args.batch_sizes,
            "decode_steps": args.decode_steps,
            "repeats": args.repeats,
        },
        "capacity": capacity,
        "batches": results,
        "aggregate_samples": aggregate_samples,
        "aggregate_decode_tokens_per_s": statistics.median(primary),
        "aggregate_p10": _percentile(primary, 0.10),
        "aggregate_p90": _percentile(primary, 0.90),
        "profile": profile,
    }
    artifact_path = output_dir / "benchmark.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(
        f"aggregate_decode_tokens_per_s median5={artifact['aggregate_decode_tokens_per_s']:.3f} "
        f"p10={artifact['aggregate_p10']:.3f} p90={artifact['aggregate_p90']:.3f}"
    )
    print(f"benchmark artifact: {artifact_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
