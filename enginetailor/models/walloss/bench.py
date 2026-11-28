"""Frozen Wall-OSS-0.5 B=1 action-chunk latency benchmark.

The canonical no-argument command measures the official eager oracle:

    python -m enginetailor.models.walloss.bench

Use ``--candidate`` (and optionally ``--variant NAME``) only for a paired
stretch-candidate measurement.  Checkpoint load, processor/input construction,
and warmup are outside the primary interval.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


SLUG = "walloss05-sm100-enginetailor-bringup"
MODEL_ID = "x-square-robot/wall-oss-0.5"
CHECKPOINT_REVISION = "b7dc23a82dbf70a65859c9fdd596703234597028"
WALLX_COMMIT = "6764e8f12f320819e86d5476b3ed68fb8f45b43c"
OUTPUT_PATH = Path("runs") / SLUG / "bench_walloss.json"
EXPECTED_SHAPE = (1, 32, 26)
WARMUPS = 2
REPEATS = 5


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _manifest(bundle: Any) -> Mapping[str, Any]:
    return _mapping(getattr(bundle, "manifest", {}))


def _first(manifest: Mapping[str, Any], *keys: str, default: Any) -> Any:
    for key in keys:
        value = manifest.get(key)
        if value not in (None, ""):
            return value
    return default


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_output(output: Any) -> tuple[list[int], str, bool]:
    normalized = getattr(output, "normalized_actions", None)
    actions = getattr(output, "actions", None)
    if not isinstance(normalized, torch.Tensor) or not isinstance(actions, torch.Tensor):
        raise TypeError("WallOSSOutput must contain normalized_actions and actions tensors")
    shape = tuple(normalized.shape)
    if shape != EXPECTED_SHAPE or tuple(actions.shape) != EXPECTED_SHAPE:
        raise ValueError(
            f"Wall-OSS output shape mismatch: normalized={shape}, "
            f"actions={tuple(actions.shape)}, expected={EXPECTED_SHAPE}"
        )
    finite = bool(torch.isfinite(normalized).all() and torch.isfinite(actions).all())
    if not finite:
        raise ValueError("Wall-OSS benchmark output contains non-finite values")
    return list(shape), str(normalized.dtype).removeprefix("torch."), finite


def _load_once():
    # Heavy Wall-X imports and checkpoint IO happen only when the benchmark runs,
    # never during the CPU-only enginetailor import sweep.
    from enginetailor.models.walloss.loader import load_walloss, make_seeded_inputs
    from enginetailor.models.walloss.model import WallOSSModel

    bundle = load_walloss()
    inputs = make_seeded_inputs(bundle)
    model = WallOSSModel(bundle)
    return bundle, model, inputs


def _target_manifest(bundle: Any) -> dict[str, Any]:
    manifest = _manifest(bundle)
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    return {
        "model_id": MODEL_ID,
        "checkpoint_revision": str(
            _first(
                manifest,
                "checkpoint_revision",
                "revision",
                default=CHECKPOINT_REVISION,
            )
        ),
        "wall_x_commit": str(
            _first(
                manifest,
                "wall_x_commit",
                "wallx_commit",
                "source_commit",
                default=WALLX_COMMIT,
            )
        ),
        "gpu": props.name,
        "gpu_memory_bytes": int(props.total_memory),
        "compute_capability": f"sm_{capability[0]}{capability[1]}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": "bfloat16",
        "attention_backend": _jsonable(
            manifest.get(
                "attention_backend",
                manifest.get("attention_backends", "unknown"),
            )
        ),
        "tf32": {
            "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn": bool(torch.backends.cudnn.allow_tf32),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        action="store_true",
        help="measure forward_candidate instead of the frozen official eager oracle",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="candidate variant name; implies --candidate",
    )
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    use_candidate = bool(args.candidate or args.variant is not None)

    if not torch.cuda.is_available():
        print("bench_walloss requires the leased CUDA device", file=sys.stderr)
        return 1

    print("=" * 72)
    role = "candidate" if use_candidate else "official eager oracle"
    print(f"enginetailor :: Wall-OSS-0.5 e2e action-chunk benchmark ({role}, BF16)")
    print("=" * 72)

    load_started = time.perf_counter()
    bundle, model, inputs = _load_once()
    load_seconds = time.perf_counter() - load_started
    print(f"loaded checkpoint once in {load_seconds:.1f}s")

    def invoke():
        if use_candidate:
            return model.forward_candidate(inputs, variant=args.variant)
        return model.forward(inputs)

    output = None
    for _ in range(WARMUPS):
        output = invoke()
    torch.cuda.synchronize()

    samples_ms: list[float] = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        started = time.perf_counter()
        output = invoke()
        torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - started) * 1e3)

    assert output is not None
    output_shape, output_dtype, finite = _validate_output(output)
    median_ms = statistics.median(samples_ms)
    minimum_ms = min(samples_ms)
    maximum_ms = max(samples_ms)
    output_path = str(getattr(output, "path", role))
    resolved_variant = output_path.split(":", 1)[0] if use_candidate else None

    artifact = {
        "schema_version": 1,
        "kind": "enginetailor.walloss.benchmark",
        "slug": SLUG,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": _target_manifest(bundle),
        "workload": {
            "seed": 0,
            "batch": 1,
            "cameras": ["face_view", "right_wrist_view"],
            "image_hw": [448, 448],
            "instruction": "pick up the object",
            "action_horizon": 32,
            "action_dim": 26,
            "flow_steps": 10,
            "precision": "bf16",
        },
        "path": {
            "role": "candidate" if use_candidate else "oracle",
            "variant": resolved_variant,
            "requested_variant": args.variant if use_candidate else None,
            "reported_path": output_path,
        },
        "metric": {
            "name": "e2e_action_chunk_ms",
            "direction": "lower",
            "unit": "ms",
            "warmups": WARMUPS,
            "repeats": REPEATS,
            "samples_ms": samples_ms,
            "median_ms": median_ms,
            "min_ms": minimum_ms,
            "max_ms": maximum_ms,
            "interval": (
                "already-constructed model inputs through final normalized GPU "
                "action output; synchronized; excludes load, processor/input setup, "
                "and warmup"
            ),
        },
        "output": {
            "shape": output_shape,
            "dtype": output_dtype,
            "finite": finite,
        },
    }
    _write_json_atomic(args.out, artifact)

    sample_text = ", ".join(f"{sample:.3f}" for sample in samples_ms)
    print(f"\n  samples_ms: [{sample_text}]")
    print(
        f"  e2e_action_chunk_ms: {median_ms:.3f} ms median of {REPEATS} "
        f"(min {minimum_ms:.3f} / max {maximum_ms:.3f})"
    )
    print(f"  output: shape={tuple(output_shape)} dtype={output_dtype} finite={finite}")
    print(f"  artifact: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
