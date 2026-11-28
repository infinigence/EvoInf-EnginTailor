"""Declared MLX candidate portfolio; installation stays with MlxRunner.

The registry is shared by identity with the historical runner import surface.
No MLX framework is imported to inspect a target or select a variant.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


# The verified gemv candidate subsumes the memoized norm/RoPE seams and the
# gate/up projection fusion; the verified ``compile-seams`` candidate adds the
# order-preserving ``mx.compile`` of those two seams on top of it; the verified
# ``w8-scoped`` candidate adds weight-only W8 projections dispatched on M --
# quantized GEMV at M=1 decode, the same BF16 arithmetic at M>1 prefill.  Owner
# explicitly promotes the composition to the default MLX/Metal product path;
# ``public`` remains available as the comparison arm.
# It is carried by the *native* variant spec below, not by the external
# candidate staging protocol: the accepted default must never carry
# ``external_candidate_provenance``, or every product A/B fails closed on the
# harness's arm-A invariant.  ``gemv-projection`` (the first default's
# packaging), ``compile-seams`` and ``w8-scoped`` (each the packaging of a
# later default, and arm B of its own graduation A/B) stay registered as the
# equivalent external packagings for archived reproducibility.  The verified
# ``w8-lmhead`` candidate extends that scoped W8 lane with the tied
# embed_tokens/lm_head table -- the last large BF16 role -- and owner promotes
# the composition to the default MLX/Metal product path.  The verified
# ``metal-qk-norm-rope`` lane installs that accepted product verbatim and
# replaces only the eligible decode Q/K norm-to-RoPE seams with its fixed
# TG256 Metal call; it is the native default, while its environment kill switch
# restores the complete captured pre-candidate Attention path.
DEFAULT_MLX_VARIANT = "metal-qk-norm-rope"

SHORT_QKV_FUSE_MAX_CONTEXT = 128

ROPE_TABLE_ROW_GRANULARITY = 1024

EXTERNAL_MLX_CANDIDATE_MODULES: dict[str, str] = {
    "gemv-projection": "enginetailor.models.mlx.candidate_gemv_projection",
    "fusion": "enginetailor.models.mlx.candidate_fusion",
    "attention-kv": "enginetailor.mlx_candidate_attention_kv",
    "compile-seams": "enginetailor.models.mlx.candidate_compile_seams",
    "w8-transformer": "enginetailor.models.mlx.candidate_w8_transformer",
    "w8-scoped": "enginetailor.models.mlx.candidate_w8_scoped",
    "w8-lmhead": "enginetailor.models.mlx.candidate_w8_lmhead",
}

EXTERNAL_MLX_CANDIDATE_PROTOCOL = "enginetailor.mlx_candidate.v1"


@dataclass(frozen=True)
class _VariantSpec:
    fuse_qkv: bool = False
    qkv_max_context: int | None = None
    fuse_gate_up: bool = False
    oracle_rmsnorm: bool = False
    oracle_rope: bool = False
    cache_rope_tables: bool = False
    cache_norm_weight: bool = False
    compile_seams: bool = False
    scoped_w8_projections: bool = False
    w8_lmhead_table: bool = False
    metal_qk_norm_rope: bool = False


def _variant_public() -> _VariantSpec:
    """VERDICT (MERGED): public mlx-lm Qwen3 with uniform oracle-ordered
    RMSNorm and RoPE seams.  The exact full gate held main at 126/128, repaired
    B4 62/64 -> 63/64 PASS, kept split-prefill 2/2 and Paris green, and the
    negative control convicted both paths.  Projections, attention, and cache
    semantics remain public and unchanged."""

    return _VariantSpec(oracle_rmsnorm=True, oracle_rope=True)


def _variant_public_baseline() -> _VariantSpec:
    """VERDICT (KEPT BASELINE): unmodified public mlx-lm Qwen3 scored main
    126/128 PASS but sequential B=4 62/64 = 96.875% FAIL.  It remains runnable
    as the frozen neutral comparison after the uniform seam remedy qualified."""

    return _VariantSpec()


def _variant_fused_qkv_all() -> _VariantSpec:
    """VERDICT (REJECTED): concatenate Q/K/V weights into the oracle-shaped
    BF16 GEMM at every context. Fixed-trajectory diagnostic moved batch 62/64
    -> 64/64 but main 126/128 -> 125/128 FAIL. Kept; no speed claim."""

    return _VariantSpec(fuse_qkv=True)


def _variant_fused_gate_up_all() -> _VariantSpec:
    """VERDICT (REJECTED): concatenate gate/up weights into one BF16 GEMM at
    every context. Fixed-trajectory diagnostic was unchanged from public:
    main 126/128 PASS, batch 62/64 FAIL. Kept; no speed claim."""

    return _VariantSpec(fuse_gate_up=True)


def _variant_fused_qkv_gate_up_all() -> _VariantSpec:
    """VERDICT (REJECTED): compose universal QKV and gate/up fusion. Fixed
    diagnostic matched QKV-only: main 125/128 FAIL, batch 64/64 PASS. Kept; no
    speed claim."""

    return _VariantSpec(fuse_qkv=True, fuse_gate_up=True)


def _variant_fused_qkv_short_context() -> _VariantSpec:
    """VERDICT (REJECTED): use oracle-shaped QKV BF16 projection only at total
    context <=128 after observing that public passed the long primary stage
    while universal QKV fusion passed the short batch stage. The composition
    passed main 126/128, sequential B=4 64/64, split-prefill 2/2, and Paris,
    but it is gate-tailored and therefore not a neutral trusted default. Kept
    runnable for a future pre-registered, held-out task; no speed claim."""

    return _VariantSpec(
        fuse_qkv=True,
        qkv_max_context=SHORT_QKV_FUSE_MAX_CONTEXT,
    )


def _variant_oracle_rmsnorm() -> _VariantSpec:
    """VERDICT (KEPT, NOT SELECTED): matching the oracle's RMSNorm cast
    boundary uniformly moved B4 62/64 -> 64/64 and held main at 126/128, but
    the held-out 512x16 slice moved 15/16 -> 14/16.  The norm+RoPE composition
    preserves that slice, so this standalone remedy remains default-OFF."""

    return _VariantSpec(oracle_rmsnorm=True)


def _variant_oracle_rope() -> _VariantSpec:
    """VERDICT (REJECTED): explicit oracle-ordered RoPE alone left main at
    126/128 and B4 at the failing 62/64, while boundary 128 moved 16/16 ->
    15/16.  Kept default-OFF; offset and cache update semantics were unchanged."""

    return _VariantSpec(oracle_rope=True)


def _variant_oracle_norm_rope() -> _VariantSpec:
    """VERDICT (KEPT ALIAS): explicit name for the operation-order composition
    selected by the public default.  Diagnostic e2e held main at 126/128,
    repaired B4 62/64 -> 63/64 PASS, and preserved every frozen public
    boundary-matrix count."""

    return _VariantSpec(oracle_rmsnorm=True, oracle_rope=True)


def _variant_cached_rope_tables() -> _VariantSpec:
    """VERDICT (KEPT, NOT GATED): memoize the public seams' RoPE cos/sin tables
    instead of rebuilding them on all 56 rope calls per model call.  Bit
    identical to ``_oracle_ordered_rope`` by the offset-sweep unit check, so it
    carries no numerical risk of its own.  Same-session relaxed A/B moved
    synchronized decode 16.428271 -> 15.489536 ms/token (-5.714%), i.e. nearly
    all of the ``cached-norm-rope`` composition's win.  It spent no gate of the
    task's two-positive budget; re-run the e2e before ever preferring it to the
    gated composition."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
    )


def _variant_cached_norm_weight() -> _VariantSpec:
    """VERDICT (KEPT, REJECTED AS A LEVER): memoize the public seams' RMSNorm
    FP32 weight cast.  Bit identical by unit check, but the cast is one cheap
    op against the norm's own FP32 reduction, so the same-session relaxed A/B
    moved decode only 16.428271 -> 16.386753 ms/token (-0.253%) against 0.100%
    measured session drift.  Kept runnable as the isolation that proves the
    RoPE table rebuild -- not the weight cast -- is the recoverable role."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_norm_weight=True,
    )


def _variant_cached_norm_rope() -> _VariantSpec:
    """VERDICT (KEPT, ARCHIVE-ONLY): compose both memoized public seams.  The
    unchanged gate reproduced every accepted ``public`` count -- teacher-forced
    126/128 = 98.438%, sequential B=4 63/64 = 98.438%, split-prefill 2/2,
    Paris -- and the negative control convicted it 0/128 and 0/64.  Its
    back-to-back gate timing moved 16.438178 -> 15.400977 ms/token (-6.310%);
    the separate bench A/B agreed at -5.996%.  This is a relaxed-host
    exploratory result on the synchronized ``MlxRunner`` path, NOT a product
    claim: the contract's stock ``generate_step`` denominator installs no
    variant and cannot be moved from this file.  Default stays ``public``."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
    )


def _variant_cached_norm_rope_gate_up() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``gemv-projection`` content -- both memoized public seams plus the fused
    gate/up MLP projection.  Identical computation, not a re-implementation:
    these flags drive ``_install_builtin_variant`` to install the runner's own
    ``_cached_weight_rmsnorm`` on the same norms (final + per-layer input/post/
    q/k), ``_cached_table_rope`` on the same per-layer RoPE instances, and
    ``_fused_gate_up_mlp`` on the same per-layer MLPs that
    ``enginetailor.mlx_candidate_gemv_projection.install`` patches.  None of the three
    calls invokes ``super()``, so stacking them over the oracle-ordered base
    (external arm) and installing them directly (this arm) compute the same
    values.  Exists so the accepted default is *native*: an external variant
    name carries ``external_candidate_provenance``, which
    ``enginetailor.models.mlx.bench_product_ab`` rejects on arm A by design."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        fuse_gate_up=True,
    )


def _variant_cached_norm_rope_gate_up_compiled() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``compile-seams`` content -- the previous default's flags plus the
    order-preserving ``mx.compile`` of the two parity-mandated seams.

    Identical computation, not a re-implementation: ``compile_seams`` swaps the
    per-instance ``__call__`` from ``_cached_weight_rmsnorm`` /
    ``_cached_table_rope`` to ``_compiled_weight_rmsnorm`` /
    ``_compiled_table_rope``, which issue *the same ops on the same values in
    the same order* through ``mx.compile`` and delegate every memo fill (RoPE
    table growth, FP32 weight cast) back to those same runner calls.
    ``_assert_order_preserving`` proves the transcription bit-identical at
    install, at a decode and a prefill shape, for the 1024-wide and 128-wide
    norms and for RoPE -- so the oracle cast/order that repaired sequential B4
    62/64 -> 63/64 cannot silently drift.

    Measured on the archived candidate (branch ``task/mlx-compile-parity-seams``,
    ``59ad058``): 1748 -> 1071 non-view decode primitives/token (-677, -38.7%),
    median product block B/A 0.874252 = -12.575%, gate anchor unmoved, control
    convicted.  Disclosed accepted cost: peak MLX memory +~163 MiB from the
    compiled graph.  Exists so the accepted default is *native*: an external
    variant name carries ``external_candidate_provenance``, which
    ``enginetailor.models.mlx.bench_product_ab`` rejects on arm A by design."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        fuse_gate_up=True,
        compile_seams=True,
    )


def _variant_cached_norm_rope_gate_up_compiled_w8_scoped() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``w8-scoped`` content -- the previous default's compiled seams plus
    weight-only W8 projections dispatched on M: the quantized GEMV at M=1
    decode, the previous default's own BF16 fused gate/up arithmetic at M>1
    prefill.

    Identical computation, not a re-implementation.  The seams are the same
    ``_compiled_weight_rmsnorm`` / ``_compiled_table_rope`` function objects the
    external module installs over its ``public`` base (neither calls
    ``super()``, so stacking them there and installing them directly here
    computes the same values), and every projection call, packing helper and
    install-time assertion is *imported from*
    ``enginetailor.mlx_candidate_w8_scoped`` by ``_install_scoped_w8_projections`` --
    same bits (8), same group size (64, affine), same quantized roles (q/k/v/o,
    the fused gate/up concat, down_proj) and the same ``M <= 1`` threshold.

    ``fuse_gate_up`` stays False on purpose: the scoped MLP call *is* the fused
    gate/up projection with its GEMM scoped by M, and it builds the same
    ``_enginetailor_gate_up_weight`` concat ``_fused_gate_up_mlp`` memoizes, so
    installing the unscoped call underneath would be shadowed dead code.

    Measured on the archived candidate (branch ``task/mlx-w8-scope-by-m``,
    ``a9f550b``): median product block B/A 0.812391 = -18.76% decode, TTFT back
    inside noise (+7.535 / +1.408 / -6.499 ms), gate anchor 126/128 and B4
    63/64 unmoved, control convicted.  Disclosed accepted cost: peak MLX memory
    +115.61 MB from holding both weight sets, which ``6890405`` converts from a
    STOP into an owner allowance.  Exists so the accepted default is *native*:
    an external variant name carries ``external_candidate_provenance`` and a
    static ``external_candidate`` manifest block, which ``enginetailor.models.mlx.bench_product``
    requires to be a dict and ``enginetailor.models.mlx.bench_product_ab`` requires to be
    absent on arm A -- a contradiction that blocked the product A/B for every
    MLX candidate while the default was carried by the staging protocol."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        compile_seams=True,
        scoped_w8_projections=True,
    )


def _variant_cached_norm_rope_gate_up_compiled_w8_scoped_lmhead() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``w8-lmhead`` content -- the previous default's scoped W8 projections plus
    the tied ``embed_tokens``/``lm_head`` table quantized to W8, the last large
    BF16 role on the scoped lane.

    Identical computation, not a re-implementation.  The scoped projections are
    the same native install as the previous default, and every value that
    decides the table quantization -- the bits (8), the affine group size (the
    scoped lane's), MLX's ``QuantizedEmbedding.from_embedding`` conversion and
    the install-time faithfulness assertions -- is *imported from*
    ``enginetailor.mlx_candidate_w8_lmhead`` by ``_install_w8_lmhead_table``.  The BF16
    table is released at install (one-way for the runner's lifetime), so the
    lane returns ~145.86 MB against the default it extends.

    The table is quantized at every M while the transformer roles stay scoped:
    on this target the tied projection is only ever evaluated at M=1 (both
    prefill paths take the final token through a one-token forward and MLX drops
    the un-evaluated M>1 ``as_linear`` graph), so the M>1 path is neither made
    slower nor less faithful.  TTFT is measured rather than argued.

    Measured on the archived candidate (branch ``task/mlx-w8-lmhead-land``,
    ``8b76bb8``): two independent paired A/B medians 0.891348 and 0.903283
    (5/5 negative blocks each), synchronized 11.934547 ms/token beating the
    wall-token anchor by -22.08%, gate 127/128 and sequential B4 64/64 --
    strictly better than the scoped lane it extends (126/128, 63/64).  Exists so
    the accepted default is *native*: an external variant name carries
    ``external_candidate_provenance``, which ``enginetailor.models.mlx.bench_product_ab``
    rejects on arm A by design."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        compile_seams=True,
        scoped_w8_projections=True,
        w8_lmhead_table=True,
    )


def _variant_metal_qk_norm_rope() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): native packaging of the verified
    ``metal-qk-norm-rope`` lane.  Its installer composes the exact accepted
    W8/lm-head product and patches only the 28 Attention instances with the
    fixed TG256/head-dim-128 call.  The pre-graduation product draw measured
    9.198437 -> 7.960359 ms/token (B/A 0.865403), with all six paired blocks
    negative, 1.884% ratio CV, TTFT B/A 1.013112, request-e2e B/A 0.894029,
    gate 127/128 plus B4 64/64, and control 0/128 plus 0/64.  The exact trace
    cut 1046 -> 626 dispatches and preserved W8/SDPA/KV-copy counts.  The
    candidate module remains the single implementation; this native registry
    entry prevents accepted-default external-candidate provenance."""

    return _VariantSpec(metal_qk_norm_rope=True)


def _variant_external_public_base() -> _VariantSpec:
    """Neutral base for Owner-frozen external performance candidates.

    External candidates may deepen one performance role, but they start from
    the accepted public candidate's oracle-ordered RMSNorm and RoPE seams.
    """

    return _variant_public()


MLX_VARIANTS: dict[str, Callable[[], _VariantSpec]] = {
    "public": _variant_public,
    "public-baseline": _variant_public_baseline,
    "fused-qkv-all": _variant_fused_qkv_all,
    "fused-gate-up-all": _variant_fused_gate_up_all,
    "fused-qkv-gate-up-all": _variant_fused_qkv_gate_up_all,
    "fused-qkv-short-context": _variant_fused_qkv_short_context,
    "oracle-rmsnorm": _variant_oracle_rmsnorm,
    "oracle-rope": _variant_oracle_rope,
    "oracle-norm-rope": _variant_oracle_norm_rope,
    "cached-rope-tables": _variant_cached_rope_tables,
    "cached-norm-weight": _variant_cached_norm_weight,
    "cached-norm-rope": _variant_cached_norm_rope,
    "cached-norm-rope-gate-up": _variant_cached_norm_rope_gate_up,
    "cached-norm-rope-gate-up-compiled": (
        _variant_cached_norm_rope_gate_up_compiled
    ),
    "cached-norm-rope-gate-up-compiled-w8-scoped": (
        _variant_cached_norm_rope_gate_up_compiled_w8_scoped
    ),
    "cached-norm-rope-gate-up-compiled-w8-scoped-lmhead": (
        _variant_cached_norm_rope_gate_up_compiled_w8_scoped_lmhead
    ),
    "metal-qk-norm-rope": _variant_metal_qk_norm_rope,
    **{
        name: _variant_external_public_base
        for name in EXTERNAL_MLX_CANDIDATE_MODULES
    },
}
