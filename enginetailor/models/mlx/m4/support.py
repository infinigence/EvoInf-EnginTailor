"""Trusted prompts, teacher forcing and synchronized timing for the M4 target.

Generation and timing retain the original runner's exact protocol. Candidate
selection and unrelated experiment variants do not belong to this module.
"""
from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Iterable, Sequence, TYPE_CHECKING

from ..contracts import (
    DEFAULT_MODEL, DEFAULT_REVISION, DEFAULT_PROMPT_TOKENS, DEFAULT_STEPS,
    DEFAULT_MAX_CONTEXT, DEFAULT_WARMUP, DEFAULT_REPEATS,
    MlxWorkload, Snapshot, Agreement, BenchmarkResult,
)
from ..snapshot import SNAPSHOT_MANIFEST_ALGORITHM, load_tokenizer, resolve_snapshot
if TYPE_CHECKING:
    from .engine import MlxRunner

_PROMPT_PREFIX = "<|im_start|>user\n"


_NO_THINK_ASSISTANT = (
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


_PROMPT_SUFFIX = (
    "\nBased on the context above, summarize the main engineering principles "
    "in three concise points. /no_think" + _NO_THINK_ASSISTANT
)


_CONTEXT_PARAGRAPHS = (
    "A useful inference benchmark fixes one model, one hardware target, and one "
    "workload before measuring. Batch size, prompt length, output length, "
    "precision, and the latency statistic are part of the claim rather than "
    "incidental settings.",
    "Correctness comes from a slow reference implementation whose semantics do "
    "not move when a faster backend is evaluated. Both implementations should "
    "receive the same reference-token trajectory so one rounding difference "
    "cannot turn into an unrelated cascade.",
    "Lazy execution requires an explicit evaluation trigger before a timer is "
    "trusted. Synchronization closes the measured interval, while compilation "
    "and cache warming belong in separately reported warm-up observations.",
    "Apple silicon uses unified memory, so allocator counters describe active, "
    "cached, and peak buffers but do not by themselves prove bandwidth, "
    "residency, or a kernel roofline. Those distinctions must remain visible in "
    "the report.",
    "A profile should name measured wall roles before proposing an optimization. "
    "Host graph construction, command scheduling, device execution, scalar "
    "control, and first-use compilation are different mechanisms even when a "
    "single synchronization call waits for several of them.",
    "Public backend APIs are preferred because their model support, cache "
    "semantics, and maintenance history are already exercised by a wider "
    "community. Custom kernels are justified only after evidence identifies a "
    "recoverable share that the public path cannot address.",
    "Raw samples, package versions, the immutable model revision, and hardware "
    "identity make a result reproducible. A median is useful for noisy latency "
    "data, but hiding individual samples would erase important calibration "
    "evidence.",
    "A negative control deliberately damages the candidate and must be rejected. "
    "It demonstrates that a green gate can distinguish a faithful backend from "
    "a corrupted one instead of merely printing success for every run.",
)


def add_workload_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument(
        "--candidate-variant",
        "--mlx-variant",
        dest="mlx_variant",
        choices=("public", "fusion"),
        default="fusion",
        help=(
            "candidate-only MLX implementation selected by a frozen task; "
            "does not alter reference prompts, trajectories, or thresholds "
            "(--mlx-variant is a compatibility alias)"
        ),
    )
    return parser


def workload_from_args(args: argparse.Namespace) -> MlxWorkload:
    return MlxWorkload(
        model=args.model,
        revision=args.revision,
        prompt_tokens=args.prompt_tokens,
        steps=args.steps,
        max_context=args.max_context,
    ).validate()


def _encode(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    return [int(x) for x in ids]


def build_prompt_ids(tokenizer: Any, n_tokens: int, row: int = 0) -> list[int]:
    """Build an exact-length deterministic chat prompt ending in ``/no_think``.

    The prefix, filler, and suffix are tokenized separately so the final special
    token suffix is never truncated merely to hit the requested workload shape.
    Both runtimes consume this exact integer list, so tokenizer behavior cannot
    differ across frameworks.
    """

    prefix = _encode(tokenizer, _PROMPT_PREFIX)
    suffix = _encode(tokenizer, _PROMPT_SUFFIX)
    room = n_tokens - len(prefix) - len(suffix)
    if room < 1:
        raise ValueError(
            f"n_tokens={n_tokens} is too small for the Qwen chat/no_think envelope"
        )
    pivot = row % len(_CONTEXT_PARAGRAPHS)
    ordered = _CONTEXT_PARAGRAPHS[pivot:] + _CONTEXT_PARAGRAPHS[:pivot]
    pattern = _encode(tokenizer, "\n\n".join(ordered) + "\n\n")
    if not pattern:
        raise ValueError("tokenizer produced an empty filler")
    filler: list[int] = []
    offset = row % len(pattern)
    while len(filler) < room:
        rotated = pattern[offset:] + pattern[:offset]
        filler.extend(rotated)
        offset = (offset + 1) % len(pattern)
    ids = prefix + filler[:room] + suffix
    if len(ids) != n_tokens:
        raise AssertionError(f"prompt builder made {len(ids)} tokens, expected {n_tokens}")
    return ids


def build_no_think_chat_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Official Qwen3 ``enable_thinking=False`` chat-template token sequence."""

    return _encode(
        tokenizer,
        f"{_PROMPT_PREFIX}{user_text} /no_think{_NO_THINK_ASSISTANT}",
    )


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in (
        "torch",
        "mlx",
        "mlx-lm",
        "transformers",
        "tokenizers",
        "safetensors",
        "huggingface-hub",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "missing"
    return out


def environment_manifest(
    snapshot: Snapshot | None = None,
    *,
    mlx_variant: str = "fusion",
    runtime_weight_dtypes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Reproducibility block used verbatim by gate and benchmark."""

    manifest: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "mlx_variant": mlx_variant,
    }
    try:
        import mlx.core as mx

        manifest["mlx_device"] = dict(mx.device_info())
    except Exception as exc:  # pragma: no cover - diagnostic on non-MLX hosts
        manifest["mlx_device_error"] = f"{type(exc).__name__}: {exc}"
    if snapshot is not None:
        manifest["model"] = {
            "repo": snapshot.repo,
            "requested_revision": snapshot.requested_revision,
            "revision": snapshot.revision,
            "path": str(snapshot.path),
            "snapshot_size_bytes": snapshot.size_bytes,
            "manifest_algorithm": SNAPSHOT_MANIFEST_ALGORITHM,
            "manifest_sha256": snapshot.manifest_sha256,
            "manifest_file_count": snapshot.manifest_file_count,
            "identity_policy": snapshot.identity_policy,
            "safetensors_weight_dtypes": {
                dtype: {"tensor_count": count, "element_count": elements}
                for dtype, count, elements in snapshot.weight_dtypes
            },
        }
    if runtime_weight_dtypes is not None:
        manifest["runtime_weight_dtypes"] = dict(
            sorted(runtime_weight_dtypes.items())
        )
    return manifest


def teacher_forced_predictions(
    session_factory: Callable[[], Any],
    prompt_ids: Sequence[int],
    reference_tokens: Sequence[int],
    *,
    corrupt: bool = False,
) -> list[int]:
    """Predict on one immutable reference trajectory, never candidate outputs."""

    refs = [int(x) for x in reference_tokens]
    if not refs:
        raise ValueError("reference_tokens must not be empty")
    session = session_factory()
    predictions = [session.prefill_top1(prompt_ids, corrupt=corrupt)]
    for previous_reference_token in refs[:-1]:
        predictions.append(
            session.decode_top1(previous_reference_token, corrupt=corrupt)
        )
    return predictions


def agreement(predictions: Sequence[int], reference_tokens: Sequence[int]) -> Agreement:
    refs = [int(x) for x in reference_tokens]
    preds = [int(x) for x in predictions]
    if len(preds) != len(refs):
        raise ValueError(f"prediction/reference length mismatch: {len(preds)} != {len(refs)}")
    return Agreement(sum(p == r for p, r in zip(preds, refs)), len(refs))


def greedy_tokens(
    session_factory: Callable[[], Any],
    prompt_ids: Sequence[int],
    steps: int,
    eos_ids: Iterable[int] = (),
) -> list[int]:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    eos = {int(x) for x in eos_ids}
    session = session_factory()
    token = session.prefill_top1(prompt_ids)
    out = [token]
    for _ in range(steps - 1):
        if token in eos:
            break
        token = session.decode_top1(token)
        out.append(token)
    return out


def _decode_sample(
    runner: MlxRunner,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
) -> float:
    session = runner.new_session()
    token = session.prefill_top1(prompt_ids)
    runner.mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(workload.timed_decode_tokens):
        token = session.decode_top1(token)
    runner.mx.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed * 1e3 / workload.timed_decode_tokens


def benchmark_decode(
    runner: MlxRunner,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
) -> BenchmarkResult:
    """Synchronized fresh-cache samples; prefill stays outside the interval."""

    workload.validate()
    if len(prompt_ids) != workload.prompt_tokens:
        raise ValueError(
            f"prompt has {len(prompt_ids)} tokens, expected {workload.prompt_tokens}"
        )
    if warmup != DEFAULT_WARMUP:
        raise ValueError(f"the task contract requires warmup={DEFAULT_WARMUP}")
    if repeats != DEFAULT_REPEATS:
        raise ValueError(f"the task contract requires repeats={DEFAULT_REPEATS}")
    runner.reset_peak_memory()
    for _ in range(warmup):
        _decode_sample(runner, prompt_ids, workload)
    samples = tuple(
        _decode_sample(runner, prompt_ids, workload) for _ in range(repeats)
    )
    median = statistics.median(samples)
    peak = runner.memory_stats().get("peak_bytes")
    return BenchmarkResult(
        samples_ms_per_token=samples,
        median_ms_per_token=median,
        tokens_per_second=1000.0 / median,
        peak_memory_bytes=int(peak) if peak is not None else None,
        timed_decode_tokens=workload.timed_decode_tokens,
        warmup=warmup,
    )
