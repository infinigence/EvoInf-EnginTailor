"""Trusted MLX adapter shared by the Qwen3-0.6B Metal gate and benches.

The repository's PyTorch ``Qwen3.forward`` remains the reference oracle.  This
module is deliberately only an adapter around the public ``mlx-lm`` model and
cache APIs; it does not contain a second local model implementation.

MLX imports stay lazy so the repository-wide CPU smoke import sweep remains
portable to hosts where the optional Apple runtime is not installed.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import statistics
import sys
import time
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .contracts import (
    DEFAULT_MODEL as DEFAULT_MODEL,
    DEFAULT_REVISION as DEFAULT_REVISION,
    DEFAULT_PROMPT_TOKENS as DEFAULT_PROMPT_TOKENS,
    DEFAULT_STEPS as DEFAULT_STEPS,
    DEFAULT_MAX_CONTEXT as DEFAULT_MAX_CONTEXT,
    DEFAULT_WARMUP as DEFAULT_WARMUP,
    DEFAULT_REPEATS as DEFAULT_REPEATS,
    AGREE_THRESHOLD as AGREE_THRESHOLD,
    MlxWorkload as MlxWorkload,
    Snapshot as Snapshot,
    Agreement as Agreement,
    SplitPrefillResult as SplitPrefillResult,
    BenchmarkResult as BenchmarkResult,
)

from .variants import (
    DEFAULT_MLX_VARIANT as DEFAULT_MLX_VARIANT,
    SHORT_QKV_FUSE_MAX_CONTEXT as SHORT_QKV_FUSE_MAX_CONTEXT,
    ROPE_TABLE_ROW_GRANULARITY as ROPE_TABLE_ROW_GRANULARITY,
    EXTERNAL_MLX_CANDIDATE_MODULES as EXTERNAL_MLX_CANDIDATE_MODULES,
    EXTERNAL_MLX_CANDIDATE_PROTOCOL as EXTERNAL_MLX_CANDIDATE_PROTOCOL,
    _VariantSpec as _VariantSpec,
    _variant_public as _variant_public,
    _variant_public_baseline as _variant_public_baseline,
    _variant_fused_qkv_all as _variant_fused_qkv_all,
    _variant_fused_gate_up_all as _variant_fused_gate_up_all,
    _variant_fused_qkv_gate_up_all as _variant_fused_qkv_gate_up_all,
    _variant_fused_qkv_short_context as _variant_fused_qkv_short_context,
    _variant_oracle_rmsnorm as _variant_oracle_rmsnorm,
    _variant_oracle_rope as _variant_oracle_rope,
    _variant_oracle_norm_rope as _variant_oracle_norm_rope,
    _variant_cached_rope_tables as _variant_cached_rope_tables,
    _variant_cached_norm_weight as _variant_cached_norm_weight,
    _variant_cached_norm_rope as _variant_cached_norm_rope,
    _variant_cached_norm_rope_gate_up as _variant_cached_norm_rope_gate_up,
    _variant_cached_norm_rope_gate_up_compiled as _variant_cached_norm_rope_gate_up_compiled,
    _variant_cached_norm_rope_gate_up_compiled_w8_scoped as _variant_cached_norm_rope_gate_up_compiled_w8_scoped,
    _variant_cached_norm_rope_gate_up_compiled_w8_scoped_lmhead as _variant_cached_norm_rope_gate_up_compiled_w8_scoped_lmhead,
    _variant_metal_qk_norm_rope as _variant_metal_qk_norm_rope,
    _variant_external_public_base as _variant_external_public_base,
    MLX_VARIANTS as MLX_VARIANTS,
)

from .snapshot import (
    SNAPSHOT_MANIFEST_ALGORITHM as SNAPSHOT_MANIFEST_ALGORITHM,
    _SNAPSHOT_PATTERNS as _SNAPSHOT_PATTERNS,
    _is_commit_revision as _is_commit_revision,
    _content_revision_digest as _content_revision_digest,
    _is_huggingface_cache_snapshot as _is_huggingface_cache_snapshot,
    _snapshot_files as _snapshot_files,
    _file_sha256 as _file_sha256,
    snapshot_manifest as snapshot_manifest,
    _safetensor_dtype_summary as _safetensor_dtype_summary,
    resolve_snapshot as resolve_snapshot,
    load_tokenizer as load_tokenizer,
)

from .runtime import (
    MlxSession as MlxSession,
)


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
        choices=tuple(MLX_VARIANTS),
        default=DEFAULT_MLX_VARIANT,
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


def build_split_prefill_cases(tokenizer: Any) -> tuple[list[int], list[list[int]]]:
    """Two full-vs-incremental prefill cases with a common token segment.

    The cases exercise chunk-boundary equivalence in independent sessions.
    They do not clone a populated cache or reuse it across suffix branches.
    """

    common = _encode(
        tokenizer,
        "<|im_start|>system\nYou are a concise factual assistant.<|im_end|>\n"
        "<|im_start|>user\nUse the shared context carefully: ",
    )
    suffixes = [
        _encode(
            tokenizer,
            "What is the capital of France? /no_think" + _NO_THINK_ASSISTANT,
        ),
        _encode(
            tokenizer,
            "What is two plus two? /no_think" + _NO_THINK_ASSISTANT,
        ),
    ]
    return common, suffixes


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


def _external_candidate_source_provenance(
    variant: str,
) -> dict[str, Any] | None:
    """Describe one pre-registered module without importing it.

    Candidate files are intentionally allowed to be absent on ``main``.  The
    selected worker adds exactly its pre-registered module; unselected modules
    must never become import-time dependencies of the trusted runner.
    """

    module_path = EXTERNAL_MLX_CANDIDATE_MODULES.get(variant)
    if module_path is None:
        return None
    module_name = module_path.rsplit(".", 1)[-1]
    source_path = Path(__file__).resolve().with_name(f"{module_name}.py")
    source_exists = source_path.is_file()
    return {
        "protocol": EXTERNAL_MLX_CANDIDATE_PROTOCOL,
        "module": module_path,
        "source_path": str(source_path),
        "source_exists": source_exists,
        "source_sha256": _file_sha256(source_path) if source_exists else None,
        "candidate_variant_attribute": "CANDIDATE_VARIANT",
        "candidate_variant_expected": variant,
        "install_entrypoint": "install(runner)",
        "install_return": "cleanup callable or None",
        # The base every external candidate is installed over is
        # ``_variant_external_public_base``, i.e. ``public`` -- NOT whichever
        # variant is currently the default.  Reading ``DEFAULT_MLX_VARIANT``
        # here silently mislabelled the block (and broke the frozen assertion in
        # tests/test_gate_mlx.py) the moment the default moved off ``public``.
        "base_variant": "public",
        "base_spec": {
            "oracle_rmsnorm": True,
            "oracle_rope": True,
        },
        "global_class_patch_allowed": False,
        "lazy_import": "only MlxRunner selected with this external variant imports it",
    }


def environment_manifest(
    snapshot: Snapshot | None = None,
    *,
    mlx_variant: str = DEFAULT_MLX_VARIANT,
    runtime_weight_dtypes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Reproducibility block used verbatim by gate, bench, profile, and RESULT."""

    manifest: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "mlx_variant": mlx_variant,
        "short_qkv_fuse_max_context": SHORT_QKV_FUSE_MAX_CONTEXT,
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
    external_candidate = _external_candidate_source_provenance(mlx_variant)
    if external_candidate is not None:
        manifest["external_candidate"] = external_candidate
    return manifest


def _fused_qkv_attention(self, x, mask=None, cache=None):
    """Oracle-shaped projection using only public MLX/``mlx-lm`` operations."""

    import mlx.core as mx
    import mlx_lm.models.qwen3 as qwen3_module

    B, L, _ = x.shape
    head_dim = int(self.q_norm.weight.shape[0])
    q_size = self.n_heads * head_dim
    kv_size = self.n_kv_heads * head_dim
    qkv_weight = getattr(self, "_enginetailor_qkv_weight", None)
    if qkv_weight is None:
        qkv_weight = mx.concatenate(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
            axis=0,
        )
        self._enginetailor_qkv_weight = qkv_weight
    qkv = x @ qkv_weight.T
    queries, keys, values = mx.split(
        qkv, [q_size, q_size + kv_size], axis=-1
    )
    queries = self.q_norm(
        queries.reshape(B, L, self.n_heads, -1)
    ).transpose(0, 2, 1, 3)
    keys = self.k_norm(
        keys.reshape(B, L, self.n_kv_heads, -1)
    ).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
    if cache is not None:
        queries = self.rope(queries, offset=cache.offset)
        keys = self.rope(keys, offset=cache.offset)
        keys, values = cache.update_and_fetch(keys, values)
    else:
        queries = self.rope(queries)
        keys = self.rope(keys)
    output = qwen3_module.scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=self.scale,
        mask=mask,
    )
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return self.o_proj(output)


def _fused_gate_up_mlp(self, x):
    """Oracle-shaped gate/up projection using public MLX array operations.

    VERDICT (ENABLE, default-ON): the memo releases the redundant BF16 halves.

    This call memoizes ``concat(gate_proj.weight, up_proj.weight)`` and the two
    halves used to stay resident behind it -- 352.32 MB of pure duplicate BF16
    on Qwen3-0.6B, the side-finding ``runs/mlx-w8-scope-by-m/`` measured (M4M).
    They are now dropped once the memo is materialized.

    MEASURED (this task, ``evidence/``, isolated one-variant-per-process peaks
    on an instrument that reproduces the archived anchor byte-for-byte):

    - process peak 2491766484 -> 2139444948 bytes, a delta of **exactly
      352321536** -- the ``gate_up_halves`` census figure to the byte, 14.14%
      of peak -- independently corroborated by the gate's own counter
      (``peak_memory_bytes=2139443060``);
    - resident weights 1559.36 -> 1207.04 MB, halves 352.32 -> 0.00 MB;
    - bit-exact: the gate reproduced the anchor EXACTLY -- 126/128, sequential
      B4 63/64, split-prefill 2/2, Paris -- control convicted 0/128 + 0/64.

    The wall does not move: measured before/after in one build, back-to-back,
    decode -0.29% and request e2e -0.45%, both inside the +/-1% guardrail.  Nor
    is there a mechanism for it to -- every statement below runs inside the
    one-time memo fill, which each instrument here places in warm-up, ahead of
    its timed region; the steady-state path is the ``mx.split`` line, unchanged.

    Recorded caveat: the contract's *paired* product A/B read median block B/A
    1.022185 against a 0.010 bar, on a run whose block CV was 2.6453% versus a
    calibrated clean 0.3976%.  That A/B is a NULL for this change -- it lives in
    the seam BOTH arms call, so it cancels in the ratio and cannot attribute the
    number to it.  See ``RESULT.md`` §5.
    """

    import mlx.core as mx
    import mlx_lm.models.qwen3 as qwen3_module

    gate_up_weight = getattr(self, "_enginetailor_gate_up_weight", None)
    if gate_up_weight is None:
        gate_up_weight = mx.concatenate(
            [self.gate_proj.weight, self.up_proj.weight], axis=0
        )
        self._enginetailor_gate_up_weight = gate_up_weight
        # Materialize the memo on this one memo-filling call so the
        # concatenation stops holding its inputs, then drop the two references
        # so the bytes are returned instead of merely unread.  Without the eval
        # the halves are released only as the lazy graph drains, and MLX's
        # deferred free lags far enough behind that ~8.9 layers stay
        # co-resident and pin the peak 111.59 MB above the freed steady state
        # (measured: -240.73 MB instead of -352.32 MB).  This is
        # materialization, not arithmetic: the fused buffer's contents,
        # construction, and op order are untouched, and it is the order
        # ``mlx_candidate_w8_transformer`` already uses before its own del of
        # these two weights.  The memo is dropped only by a candidate
        # ``cleanup``, and ``MlxRunner.close`` discards the model on the next
        # line -- the same lifetime that candidate already relies on.
        mx.eval(gate_up_weight)
        del self.gate_proj.weight
        del self.up_proj.weight
    gate, up = mx.split(x @ gate_up_weight.T, 2, axis=-1)
    return self.down_proj(qwen3_module.swiglu(gate, up))


def _oracle_ordered_rmsnorm(self, x):
    """RMSNorm with the frozen oracle's FP32 weight-multiply boundary."""

    import mlx.core as mx

    x_fp32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
    normed = x_fp32 * mx.rsqrt(variance + self.eps)
    return (normed * self.weight.astype(mx.float32)).astype(x.dtype)


def _oracle_ordered_rope(self, x, offset=0):
    """NeoX RoPE with the frozen oracle's explicit BF16 operation order."""

    import mlx.core as mx

    dims = int(self.dims)
    positions = mx.arange(
        offset, offset + x.shape[-2], dtype=mx.float32
    ) * float(self.scale)
    inv_freq = 1.0 / (
        float(self.base)
        ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
    )
    freqs = positions[:, None] * inv_freq[None, :]
    emb = mx.concatenate((freqs, freqs), axis=-1)
    cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
    sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]
    x_rot = x[..., :dims]
    half = dims // 2
    rotate_half = mx.concatenate(
        (-x_rot[..., half:], x_rot[..., :half]), axis=-1
    )
    rotated = x_rot * cos + rotate_half * sin
    if x.shape[-1] == dims:
        return rotated
    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _cached_weight_rmsnorm(self, x):
    """``_oracle_ordered_rmsnorm`` with the FP32 weight cast hoisted per norm.

    Algebraically identical: the same FP32 reduction and the same multiply
    order on the same values.  Only ``weight.astype(float32)`` moves out of the
    decode step, where it was rebuilt on all 113 norm calls per model call.
    """

    import mlx.core as mx

    weight_fp32 = getattr(self, "_enginetailor_norm_weight_fp32", None)
    if weight_fp32 is None:
        weight_fp32 = self.weight.astype(mx.float32)
        mx.eval(weight_fp32)
        self._enginetailor_norm_weight_fp32 = weight_fp32
    x_fp32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
    normed = x_fp32 * mx.rsqrt(variance + self.eps)
    return (normed * weight_fp32).astype(x.dtype)


def _cached_table_rope(self, x, offset=0):
    """``_oracle_ordered_rope`` with the cos/sin tables memoized per instance.

    Algebraically identical: row ``p`` of the cached table is built by the same
    FP32 ``p * scale`` and inverse-frequency arithmetic the per-call version
    applies to ``arange(offset, offset + L)``, so slicing ``[offset:offset+L]``
    reproduces it value for value.  The tables are grown to a row granularity
    so a decode run rebuilds them at most once per context bucket instead of on
    every one of its 56 rope calls per model call.
    """

    import mlx.core as mx

    dims = int(self.dims)
    end = offset + int(x.shape[-2])
    tables = getattr(self, "_enginetailor_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        rows = -(-end // ROPE_TABLE_ROW_GRANULARITY) * ROPE_TABLE_ROW_GRANULARITY
        positions = mx.arange(0, rows, dtype=mx.float32) * float(self.scale)
        inv_freq = 1.0 / (
            float(self.base)
            ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        )
        freqs = positions[:, None] * inv_freq[None, :]
        emb = mx.concatenate((freqs, freqs), axis=-1)
        cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
        sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]
        mx.eval(cos, sin)
        tables = (x.dtype, rows, cos, sin)
        self._enginetailor_rope_tables = tables
    cos = tables[2][:, :, offset:end, :]
    sin = tables[3][:, :, offset:end, :]
    x_rot = x[..., :dims]
    half = dims // 2
    rotate_half = mx.concatenate(
        (-x_rot[..., half:], x_rot[..., :half]), axis=-1
    )
    rotated = x_rot * cos + rotate_half * sin
    if x.shape[-1] == dims:
        return rotated
    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


# One compiled trace per distinct seam constant, shared by every instance that
# carries it (Qwen3 uses a single ``rms_norm_eps`` and a single RoPE ``dims``),
# so the whole model costs two traced functions rather than 169.
_COMPILED_RMSNORM: dict[float, Callable[..., Any]] = {}
_COMPILED_ROPE: dict[int, Callable[..., Any]] = {}


def _compiled_rmsnorm_body(eps: float) -> Callable[..., Any]:
    """``mx.compile`` of the arithmetic of ``_cached_weight_rmsnorm``.

    Same ops in the same order on the same values: the FP32 cast, the FP32
    ``square``/``mean`` reduction, ``rsqrt(variance + eps)``, the FP32 weight
    multiply, and the final cast back to ``x.dtype``.
    """

    compiled = _COMPILED_RMSNORM.get(eps)
    if compiled is None:
        import mlx.core as mx

        def body(x, weight_fp32):
            x_fp32 = x.astype(mx.float32)
            variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
            normed = x_fp32 * mx.rsqrt(variance + eps)
            return (normed * weight_fp32).astype(x.dtype)

        compiled = mx.compile(body)
        _COMPILED_RMSNORM[eps] = compiled
    return compiled


def _compiled_rope_body(dims: int) -> Callable[..., Any]:
    """``mx.compile`` of the rotation of ``_cached_table_rope``.

    The table build, the offset slice, and the ``dims`` tail concatenate stay
    outside: they are host bookkeeping or offset-dependent, and baking a moving
    offset into the trace would retrace every decode step.
    """

    compiled = _COMPILED_ROPE.get(dims)
    if compiled is None:
        import mlx.core as mx

        half = dims // 2

        def body(x, cos, sin):
            x_rot = x[..., :dims]
            rotate_half = mx.concatenate(
                (-x_rot[..., half:], x_rot[..., :half]), axis=-1
            )
            return x_rot * cos + rotate_half * sin

        compiled = mx.compile(body)
        _COMPILED_ROPE[dims] = compiled
    return compiled


def _compiled_weight_rmsnorm(self, x):
    """``_cached_weight_rmsnorm`` with its arithmetic issued as one fused op.

    The memo fill is delegated to ``_cached_weight_rmsnorm`` itself and its
    (never evaluated) result discarded; the populated memo is the point, so no
    host-side seam logic is re-implemented here.
    """

    state = getattr(self, "_enginetailor_compiled_norm", None)
    if state is None:
        if getattr(self, "_enginetailor_norm_weight_fp32", None) is None:
            _cached_weight_rmsnorm(self, x)
        state = (
            self._enginetailor_norm_weight_fp32,
            _compiled_rmsnorm_body(float(self.eps)),
        )
        self._enginetailor_compiled_norm = state
    weight_fp32, compiled = state
    return compiled(x, weight_fp32)


def _compiled_table_rope(self, x, offset=0):
    """``_cached_table_rope`` with its rotation issued as one fused op.

    Same delegation as the norm: ``_cached_table_rope`` owns the table growth
    policy, and only the per-call rotation is issued through the compiled body.
    """

    dims = int(self.dims)
    end = offset + int(x.shape[-2])
    tables = getattr(self, "_enginetailor_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        _cached_table_rope(self, x, offset)
        tables = self._enginetailor_rope_tables
    cos = tables[2][:, :, offset:end, :]
    sin = tables[3][:, :, offset:end, :]
    rotated = _compiled_rope_body(dims)(x, cos, sin)
    if x.shape[-1] == dims:
        return rotated

    import mlx.core as mx

    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _seam_norm_instances(model: Any) -> list[Any]:
    """The RMSNorm instances the oracle-seam variants patch."""

    norms = [model.model.norm]
    for layer in model.layers:
        norms.extend(
            (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.self_attn.q_norm,
                layer.self_attn.k_norm,
            )
        )
    return norms


def _seam_rope_instances(model: Any) -> list[Any]:
    """The per-layer RoPE instances the oracle-seam variants patch."""

    return [layer.self_attn.rope for layer in model.layers]


def _assert_bits_equal(mx, reference, candidate, label: str) -> None:
    if reference.dtype != candidate.dtype or reference.shape != candidate.shape:
        raise RuntimeError(
            f"compile-seams {label}: compiled seam returned "
            f"{candidate.shape}/{candidate.dtype}, runner returned "
            f"{reference.shape}/{reference.dtype}"
        )
    if reference.dtype != mx.bfloat16:
        raise RuntimeError(
            f"compile-seams {label}: expected an official BF16 activation, "
            f"got {reference.dtype}"
        )
    identical = bool(
        mx.all(
            mx.view(reference, mx.uint16) == mx.view(candidate, mx.uint16)
        ).item()
    )
    if not identical:
        raise RuntimeError(
            f"compile-seams {label} is NOT bit-identical to the runner's own "
            "seam; the compiled fusion reordered a cast and would forfeit the "
            "B4 63/64 parity fix"
        )


def _assert_order_preserving(norms: list[Any], ropes: list[Any]) -> None:
    """Prove the compiled seams reproduce the runner's calls bit for bit.

    Runs once at install on the real 1024-wide and 128-wide norm weights and on
    a real RoPE instance, at a decode and a prefill sequence length, against
    ``_cached_weight_rmsnorm`` / ``_cached_table_rope``.  A drift raises instead
    of quietly costing the gate.
    """

    import mlx.core as mx

    def probe(shape: tuple[int, ...]):
        size = 1
        for dim in shape:
            size *= dim
        ramp = mx.arange(size, dtype=mx.float32) / float(size) - 0.5
        return ramp.reshape(shape).astype(mx.bfloat16)

    for norm in (norms[0], norms[-1]):
        width = int(norm.weight.shape[-1])
        for shape in ((1, 1, width), (1, 512, width)):
            x = probe(shape)
            _assert_bits_equal(
                mx,
                _cached_weight_rmsnorm(norm, x),
                _compiled_weight_rmsnorm(norm, x),
                f"rmsnorm{shape}",
            )

    rope = ropes[0]
    dims = int(rope.dims)
    for shape, offset in (((1, 4, 1, dims), 7), ((1, 4, 512, dims), 0)):
        x = probe(shape)
        _assert_bits_equal(
            mx,
            _cached_table_rope(rope, x, offset),
            _compiled_table_rope(rope, x, offset),
            f"rope{shape}@{offset}",
        )


def _install_scoped_w8_projections(runner: "MlxRunner") -> dict[str, Any]:
    """Install the M-scoped W8 projections of the accepted default.

    Every value that decides what is computed -- the bit width, the affine
    group size, the packing call, the ``M`` threshold, both dispatch bodies and
    the two install-time assertions -- is *imported from*
    ``enginetailor.mlx_candidate_w8_scoped`` (which in turn imports the quantization
    constants from the merged ``w8-transformer`` lane), exactly as
    ``enginetailor.mlx_candidate_gemv_projection`` reuses this module's own seam calls.
    Only the per-layer install walk is restated here, so the native default and
    the external packaging cannot drift numerically.

    The seams this lane sits on are already installed by
    ``_install_builtin_variant``; the external module installs them itself only
    because ``_variant_external_public_base`` starts it from the bare ``public``
    spec.  Returns the quantization provenance block.
    """

    import mlx.core as mx

    from enginetailor.models.mlx import candidate_w8_scoped as w8

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("scoped W8 projections require a Qwen3 model with layers")

    group_size = w8.quant_group_size()
    bits = w8.QUANT_BITS
    linear_call = w8._make_scoped_linear_call(group_size, bits)
    mlp_call = w8._make_scoped_gate_up_mlp(group_size, bits)

    packed_bytes = 0
    bf16_fused_bytes = 0
    for layer in model.layers:
        attention = layer.self_attn
        for name in w8.ATTENTION_PROJECTIONS:
            projection = getattr(attention, name)
            packed_bytes += w8._attach_packed(projection, group_size, bits)
            runner.install_private_call(projection, linear_call, f"w8s_{name}")
        mlp = layer.mlp
        packed_bytes += w8._attach_packed(mlp.down_proj, group_size, bits)
        runner.install_private_call(mlp.down_proj, linear_call, "w8s_down_proj")
        fused, gate_up_packed = w8._attach_fused_gate_up(mlp, group_size, bits)
        bf16_fused_bytes += fused
        packed_bytes += gate_up_packed
        runner.install_private_call(mlp, mlp_call, "w8s_gate_up_mlp")

    probe = model.layers[0].self_attn.q_proj
    w8._assert_quantized_matmul_consistent(
        w8._PackedProbe(probe._enginetailor_w8_packed), group_size, bits
    )
    w8._assert_scoped_dispatch(probe, group_size, bits)
    # Return the concatenation transients to the system, as the external
    # packaging does, so the residency claim stays measurable.
    mx.clear_cache()

    return {
        "lane": "cached-norm-rope-gate-up-compiled-w8-scoped",
        "bits": bits,
        "group_size": group_size,
        "mode": w8.QUANT_MODE,
        "quantized_roles": list(w8.ATTENTION_PROJECTIONS)
        + ["gate_up_fused", "down_proj"],
        "bf16_roles": ["embed_tokens (tied lm_head)", "rmsnorm weights"],
        "scope": {
            "quantized_when": (
                f"tokens_per_forward <= {w8.W8_MAX_TOKENS_PER_FORWARD}"
            ),
            "bf16_when": (
                f"tokens_per_forward > {w8.W8_MAX_TOKENS_PER_FORWARD}"
            ),
        },
        "resident_packed_bytes": packed_bytes,
        "resident_bf16_fused_gate_up_bytes": bf16_fused_bytes,
        "layers": len(model.layers),
        "shared_source": w8.__name__,
    }


def _install_w8_lmhead_table(runner: "MlxRunner") -> dict[str, Any]:
    """Install the tied ``embed_tokens``/``lm_head`` W8 table of the accepted
    default.

    Every value that decides what is computed -- the bit width, the affine
    group size, MLX's ``QuantizedEmbedding.from_embedding`` conversion and the
    install-time faithfulness assertions -- is *imported from*
    ``enginetailor.mlx_candidate_w8_lmhead`` (which itself imports :data:`QUANT_BITS`
    and :data:`QUANT_MODE` from the merged ``w8-transformer`` lane and
    :func:`table_group_size` from the scoped lane), exactly as
    :func:`_install_scoped_w8_projections` reuses ``enginetailor.mlx_candidate_w8_scoped``.
    Only the runner-state bookkeeping is restated here, so the native default
    and the external packaging cannot drift numerically.

    The scoped projections this lane sits on are already installed by
    :meth:`_install_builtin_variant` (``scoped_w8_projections=True``); this hook
    adds only the tied table, which the scoped lane deliberately leaves BF16.
    The rebind is one-way for the runner's lifetime, matching the candidate's
    own contract -- ``MlxRunner.close`` discards the model.  Returns the merged
    quantization provenance block.
    """

    import mlx.core as mx

    from enginetailor.models.mlx import candidate_w8_lmhead as lmh

    bits = lmh.QUANT_BITS
    group_size = lmh.table_group_size()
    table = lmh._quantize_tied_table(runner.model, group_size, bits)
    # Return the released BF16 table and the probe transients to the system so
    # the residency claim is measurable rather than merely argued.
    mx.clear_cache()

    quantization = dict(getattr(runner, "w8_quantization", None) or {})
    quantization["lane"] = "cached-norm-rope-gate-up-compiled-w8-scoped-lmhead"
    quantization["quantized_roles"] = list(
        quantization.get("quantized_roles", ())
    ) + ["embed_tokens (tied lm_head)"]
    quantization["bf16_roles"] = ["rmsnorm weights"]
    quantization["tied_table"] = {
        "group_size": group_size,
        "bits": bits,
        "mode": lmh.QUANT_MODE,
        "module": "mlx.nn.QuantizedEmbedding",
        "scoped_by_m": False,
        "consumers": ["embed_tokens gather", "tied lm_head as_linear"],
        **table,
    }
    return quantization


def mlx_parameter_dtype_summary(model: Any) -> dict[str, int]:
    """Return loaded MLX parameter dtype counts for provenance checks."""

    from mlx.utils import tree_flatten

    counts: Counter[str] = Counter()
    for _name, value in tree_flatten(model.parameters()):
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            counts[str(dtype).rsplit(".", 1)[-1].lower()] += 1
    if not counts:
        raise ValueError("MLX model exposed no typed parameters")
    return dict(sorted(counts.items()))


class MlxRunner:
    """Public-API MLX/``mlx-lm`` backend for one pinned snapshot."""

    def __init__(
        self,
        snapshot: Snapshot,
        *,
        variant: str = DEFAULT_MLX_VARIANT,
    ):
        import mlx.core as mx
        from mlx_lm import load as mlx_lm_load
        from mlx_lm.models.cache import make_prompt_cache

        self.mx = mx
        self.snapshot = snapshot
        if variant not in MLX_VARIANTS:
            raise ValueError(
                f"unknown MLX variant {variant!r}; choose from {tuple(MLX_VARIANTS)}"
            )
        self.variant = variant
        self._variant_spec = MLX_VARIANTS[variant]()
        self._instance_class_restores: list[tuple[Any, type]] = []
        self._external_candidate_cleanup: Callable[[], Any] | None = None
        self.external_candidate_provenance: dict[str, Any] | None = None
        self._make_prompt_cache = make_prompt_cache
        before = self.memory_stats()
        t0 = time.perf_counter()
        model, _tokenizer, config = mlx_lm_load(
            str(snapshot.path),
            lazy=False,
            return_config=True,
        )
        mx.eval(model.parameters())
        mx.synchronize()
        self.load_seconds = time.perf_counter() - t0
        self.model = model
        self.config = config
        self.weight_dtypes = mlx_parameter_dtype_summary(self.model)
        if set(self.weight_dtypes) != {"bfloat16"}:
            raise ValueError(
                "this trusted target requires MLX-loaded BF16 parameters; "
                f"observed {self.weight_dtypes}"
            )
        try:
            self._install_variant()
        except BaseException:
            # _install_variant restores every per-instance class before
            # propagating. Release the otherwise unreachable loaded model too.
            self.model = None
            mx.synchronize()
            mx.clear_cache()
            raise
        self.memory_before_load = before
        self.memory_after_load = self.memory_stats()

    def _install_variant(self) -> None:
        """Install the neutral base, then one optional external candidate."""

        try:
            self._install_builtin_variant()
            self._install_external_candidate()
        except BaseException:
            try:
                self._cleanup_external_candidate()
            finally:
                self._restore_variant_classes()
            raise

    def _install_builtin_variant(self) -> None:
        """Install candidate calls on per-instance dynamic subclasses.

        Mutating the public mlx-lm class would make two runners in one process
        affect each other and make close order observable. Each model component
        instead receives a private subclass which is restored on close.
        """

        spec = self._variant_spec
        if not (
            spec.fuse_qkv
            or spec.fuse_gate_up
            or spec.oracle_rmsnorm
            or spec.oracle_rope
            or spec.scoped_w8_projections
            or spec.w8_lmhead_table
            or spec.metal_qk_norm_rope
        ):
            return
        if not getattr(self.model, "layers", None):
            raise ValueError("MLX variant requires a Qwen3 model with layers")

        if spec.compile_seams:
            # The compiled bodies transcribe the memoized seams' arithmetic and
            # delegate their memo fills, so both memoized seams must be active.
            if not (
                spec.oracle_rmsnorm
                and spec.cache_norm_weight
                and spec.oracle_rope
                and spec.cache_rope_tables
            ):
                raise ValueError(
                    "compile_seams requires the memoized oracle RMSNorm and "
                    "RoPE seams it compiles"
                )
            # Prove the transcription bit-identical before any instance is
            # patched; a drift raises here instead of costing the B4 parity fix.
            _assert_order_preserving(
                _seam_norm_instances(self.model),
                _seam_rope_instances(self.model),
            )

        if spec.oracle_rmsnorm:
            norms = _seam_norm_instances(self.model)
            for norm in norms:
                norm_class = type(norm)
                private_class = type(
                    f"EngineTailorOracleRmsNorm_{norm_class.__name__}_{id(norm):x}",
                    (norm_class,),
                    {
                        "__call__": (
                            _compiled_weight_rmsnorm
                            if spec.compile_seams
                            else _cached_weight_rmsnorm
                            if spec.cache_norm_weight
                            else _oracle_ordered_rmsnorm
                        ),
                        "__module__": norm_class.__module__,
                    },
                )
                self._instance_class_restores.append((norm, norm_class))
                norm.__class__ = private_class

        if spec.oracle_rope:
            for layer in self.model.layers:
                rope = layer.self_attn.rope
                rope_class = type(rope)
                private_class = type(
                    f"EngineTailorOracleRope_{rope_class.__name__}_{id(rope):x}",
                    (rope_class,),
                    {
                        "__call__": (
                            _compiled_table_rope
                            if spec.compile_seams
                            else _cached_table_rope
                            if spec.cache_rope_tables
                            else _oracle_ordered_rope
                        ),
                        "__module__": rope_class.__module__,
                    },
                )
                self._instance_class_restores.append((rope, rope_class))
                rope.__class__ = private_class

        if spec.fuse_qkv:
            for layer in self.model.layers:
                attention = layer.self_attn
                attention_class = type(attention)
                original_attention = attention_class.__call__

                def attention_dispatch(
                    instance,
                    x,
                    mask=None,
                    cache=None,
                    *,
                    _original=original_attention,
                ):
                    total_context = int(x.shape[1])
                    if cache is not None:
                        total_context += int(cache.offset)
                    if (
                        spec.qkv_max_context is None
                        or total_context <= spec.qkv_max_context
                    ):
                        return _fused_qkv_attention(instance, x, mask, cache)
                    return _original(instance, x, mask, cache)

                attention_dispatch.__name__ = "enginetailor_qkv_variant_dispatch"
                private_class = type(
                    f"EngineTailorQkvVariant_{attention_class.__name__}_{id(attention):x}",
                    (attention_class,),
                    {
                        "__call__": attention_dispatch,
                        "__module__": attention_class.__module__,
                    },
                )
                self._instance_class_restores.append(
                    (attention, attention_class)
                )
                attention.__class__ = private_class

        if spec.fuse_gate_up:
            for layer in self.model.layers:
                mlp = layer.mlp
                mlp_class = type(mlp)
                private_class = type(
                    f"EngineTailorGateUpVariant_{mlp_class.__name__}_{id(mlp):x}",
                    (mlp_class,),
                    {
                        "__call__": _fused_gate_up_mlp,
                        "__module__": mlp_class.__module__,
                    },
                )
                self._instance_class_restores.append((mlp, mlp_class))
                mlp.__class__ = private_class

        if spec.scoped_w8_projections:
            # Last, so the scoped projection calls sit outermost on the MLP and
            # on the five quantized Linears, exactly as in the external
            # packaging.  ``install_private_call`` registers each restore.
            self.w8_quantization = _install_scoped_w8_projections(self)

        if spec.w8_lmhead_table:
            # After the scoped projections: quantize the tied embed_tokens /
            # lm_head table -- the one large BF16 role the scoped lane leaves in
            # place -- importing every deciding value from the candidate module
            # so the native default and the external packaging cannot drift.
            self.w8_quantization = _install_w8_lmhead_table(self)

        if spec.metal_qk_norm_rope:
            # The promoted default reuses the exact candidate module that won
            # the product draw.  Its cleanup shares the runner's existing
            # variant-lifecycle slot, but no external-candidate provenance is
            # attached: this is now a native MLX_VARIANTS entry.
            from enginetailor.models.mlx import candidate_metal_qk_norm_rope as metal_qk

            cleanup = metal_qk.install(self)
            if cleanup is not None and not callable(cleanup):
                raise TypeError(
                    "metal-qk-norm-rope install(runner) must return a cleanup "
                    "callable or None"
                )
            self._external_candidate_cleanup = cleanup

    def install_private_call(
        self,
        instance: Any,
        call: Callable[..., Any],
        label: str,
    ) -> None:
        """Install ``call`` on one object without mutating its public class.

        External candidate modules must use this helper instead of assigning
        ``type(instance).__call__``. Repeated installation on one instance is
        supported: every prior class is retained and restored in strict reverse
        order.
        """

        if not callable(call):
            raise TypeError("private candidate call must be callable")
        if (
            not isinstance(label, str)
            or not label
            or len(label) > 64
            or any(
                not (character.isalnum() or character in "_-")
                for character in label
            )
        ):
            raise ValueError(
                "private candidate label must be 1-64 alphanumeric, "
                "'_' or '-' characters"
            )
        original_class = type(instance)
        safe_label = label.replace("-", "_")
        private_class = type(
            f"EngineTailorCandidate_{safe_label}_{original_class.__name__}_{id(instance):x}",
            (original_class,),
            {
                "__call__": call,
                "__module__": original_class.__module__,
            },
        )
        restore = (instance, original_class)
        self._instance_class_restores.append(restore)
        try:
            instance.__class__ = private_class
        except BaseException:
            registered_instance, registered_class = (
                self._instance_class_restores.pop()
            )
            if (
                registered_instance is not instance
                or registered_class is not original_class
            ):
                raise RuntimeError(
                    "private class restore stack changed during installation"
                )
            if type(instance) is not original_class:
                instance.__class__ = original_class
            raise

    def _install_external_candidate(self) -> None:
        variant = getattr(self, "variant", None)
        module_path = EXTERNAL_MLX_CANDIDATE_MODULES.get(variant)
        if module_path is None:
            return

        module = importlib.import_module(module_path)
        declared_variant = getattr(module, "CANDIDATE_VARIANT", None)
        if declared_variant != variant:
            raise RuntimeError(
                f"external candidate {module_path} declares "
                f"CANDIDATE_VARIANT={declared_variant!r}, expected {variant!r}"
            )
        install = getattr(module, "install", None)
        if not callable(install):
            raise RuntimeError(
                f"external candidate {module_path} must define callable install(runner)"
            )

        cleanup = install(self)
        if cleanup is not None and not callable(cleanup):
            raise TypeError(
                f"external candidate {module_path} install(runner) must return "
                "a cleanup callable or None"
            )
        self._external_candidate_cleanup = cleanup
        static_provenance = _external_candidate_source_provenance(variant)
        self.external_candidate_provenance = {
            **(static_provenance or {}),
            "candidate_variant_declared": declared_variant,
            "install_callable": (
                f"{getattr(install, '__module__', module_path)}."
                f"{getattr(install, '__qualname__', 'install')}"
            ),
            "cleanup_registered": cleanup is not None,
            "protocol_validated": True,
        }

    def _cleanup_external_candidate(self) -> None:
        cleanup = getattr(self, "_external_candidate_cleanup", None)
        self._external_candidate_cleanup = None
        if cleanup is not None:
            cleanup()

    def new_session(self) -> "MlxSession":
        return MlxSession(self)

    def memory_stats(self) -> dict[str, int | None]:
        mx = self.mx

        def read(name: str) -> int | None:
            fn = getattr(mx, name, None)
            if fn is None:
                return None
            try:
                return int(fn())
            except Exception:
                return None

        return {
            "active_bytes": read("get_active_memory"),
            "cache_bytes": read("get_cache_memory"),
            "peak_bytes": read("get_peak_memory"),
        }

    def reset_peak_memory(self) -> None:
        fn = getattr(self.mx, "reset_peak_memory", None)
        if fn is not None:
            fn()

    def _restore_variant_classes(self) -> None:
        for instance, original_class in reversed(self._instance_class_restores):
            instance.__class__ = original_class
        self._instance_class_restores.clear()

    def close(self) -> None:
        try:
            self._cleanup_external_candidate()
        finally:
            try:
                self._restore_variant_classes()
            finally:
                self.model = None
                self.mx.synchronize()
                self.mx.clear_cache()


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


def sequential_batch_agreement(
    session_factory: Callable[[], Any],
    prompts: Sequence[Sequence[int]],
    references: Sequence[Sequence[int]],
    *,
    corrupt: bool = False,
) -> Agreement:
    if len(prompts) != len(references):
        raise ValueError("prompts/references row mismatch")
    agree_count = 0
    total = 0
    for prompt, refs in zip(prompts, references):
        result = agreement(
            teacher_forced_predictions(
                session_factory, prompt, refs, corrupt=corrupt
            ),
            refs,
        )
        agree_count += result.agree
        total += result.total
    return Agreement(agree_count, total)


def split_prefill_regression(
    session_factory: Callable[[], Any],
    prefix: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    oracle_top1: Sequence[int] | None = None,
) -> SplitPrefillResult:
    """Compare full prompt prefill with independent prefix-then-suffix append."""

    if oracle_top1 is not None and len(oracle_top1) != len(suffixes):
        raise ValueError("oracle_top1/suffix row mismatch")
    identical = 0
    oracle_matches = 0
    for idx, suffix in enumerate(suffixes):
        full_session = session_factory()
        full = full_session.prefill_top1([*prefix, *suffix])
        split_session = session_factory()
        split_session.prefill_top1(prefix)
        split = split_session.append_top1(suffix)
        identical += int(full == split)
        expected = full if oracle_top1 is None else int(oracle_top1[idx])
        oracle_matches += int(full == expected and split == expected)
    return SplitPrefillResult(len(suffixes), identical, oracle_matches)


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


def negative_control_convicted(
    main_result: Agreement,
    batch_result: Agreement,
) -> bool:
    """The control passes only when both deliberately corrupted paths fail."""

    return (
        main_result.total > 0
        and batch_result.total > 0
        and not main_result.passed
        and not batch_result.passed
    )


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
