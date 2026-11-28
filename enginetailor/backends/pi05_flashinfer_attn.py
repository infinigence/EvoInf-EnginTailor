"""FlashInfer paged/ragged attention backend for the Pi05 L-prefill on Orin (sm_87).

VERDICT: ENABLE (durable substrate). Env-gated `ENGINETAILOR_PI05_ATTN_L=flashinfer`;
default OFF (tip keeps compiled-eager L attention). Kill-switch: unset the knob
or set it to ``eager``/``sdpa``.

Why this exists (mechanism, not a re-run of a loser). The fair-anchor ENABLE
(cell 10, 2026-07-25) measured a **+31.9 ms flashinfer-only residual** — enginetailor
matched-M=968 364.7 ms vs PhyAI flashinfer+graph 332.8 ms. PhyAI's pi0.5 stack
REJECTS sdpa and runs flashinfer paged L-prefill attention under a whole-step
CUDA graph. This module lands the FlashInfer path on this box so the residual is
attackable at all: FlashInfer was ABSENT from the tip env `.venv-gr00t`.

Screening finding (TASK §0 — the gate that decides the lever):
  * head_dim **256** bf16 batch_prefill IS supported on sm_87. The JIT-compiled
    kernel ``batch_prefill_..._head_dim_qk_256_head_dim_vo_256_...`` for arch 87
    already exists in the shared FlashInfer JIT cache — NOT dead-on-arrival (the
    prior ``triton-flash-headdim256-sm87-shared-mem-floor`` ANTI was a *hand*
    Triton flash; FlashInfer's tuned FA2-class kernel is a different mechanism).
  * §2 microbench on the REAL L shape (M=968, hd256, 1 KV head, GQA 8:1, enginetailor
    block-causal mask, mask packed once at plan): FlashInfer ragged prefill
    13.3 ms/×18 vs mem-eff SDPA 20.0 ms/×18 → **1.497× ≥ 1.2×**, relerr 1.47e-3.
    (single_prefill's per-call dense-mask packing is a 0.35× trap — use the
    wrapper and amortize the mask at plan.)

Why it's ENABLE not WIN (the honest e2e limit): the tip `torch.compile`s the
WHOLE L-prefix over *eager* attention (inductor fuses attn into the surrounding
GEMMs/norms — ~66% of wall). FlashInfer is an opaque custom op → it graph-breaks
that fusion, so selecting it forces the L-prefix to run eager (uncompiled). L
attention is only ~15-20 ms of the ~236 ms L-prefix, so buying a 1.5× on attn
while losing whole-prefix fusion is a net wash/loss at e2e. The +31.9 ms residual
is therefore **graph-coverage** (PhyAI graphs the full step; enginetailor compiles L +
graphs A separately), NOT a swappable attention kernel. The durable direction is
"full-step CUDA graph over the L-prefill", for which this wired+gate-safe
FlashInfer backend is the substrate. See RESULT.md.

Env / provenance (recorded per docs/library-source-fusion.md — layer B, OSS
precompiled, API-reuse; NOT a source patch):
  * flashinfer-python **0.6.12**, torch 2.11.0+cu130, CUDA 13.2, arch sm_87.
  * The active worker env `.venv-gr00t` lacks flashinfer. We make it importable
    by APPENDING a pinned flashinfer install to ``sys.path`` at the TAIL, so the
    active env's own torch always wins — the shared `.venv-gr00t` is NEVER
    mutated (no pip install/upgrade of any tip package). Default pinned build =
    the on-box PhyAI reference `.venv` (read-only; identical torch/py stack);
    override with ``ENGINETAILOR_FLASHINFER_SITE=<site-packages>``. JIT kernels are cached
    in ``~/.cache/flashinfer/0.6.12/87`` (shared, already populated for hd256).
"""
from __future__ import annotations

import functools
import os
import sys

import torch

# Documented editable pin. The active env has no flashinfer; this pinned build
# (same torch 2.11.0+cu130 / py3.12 stack) is appended at the TAIL of sys.path so
# `.venv-gr00t`'s own torch is never shadowed. Override via ENGINETAILOR_FLASHINFER_SITE.
_DEFAULT_FLASHINFER_SITE = (
    ""  # site-specific; supply it via ENGINETAILOR_FLASHINFER_SITE
)

_MASK_NEG = -1e30  # enginetailor additive mask uses -2.38e38 for "masked"; > this == attend.


def _ensure_on_path() -> None:
    site = os.environ.get("ENGINETAILOR_FLASHINFER_SITE", _DEFAULT_FLASHINFER_SITE).strip()
    if site and site not in sys.path:
        sys.path.append(site)  # TAIL: active-env torch keeps priority.


@functools.lru_cache(maxsize=1)
def flashinfer_available() -> bool:
    """True iff flashinfer imports (via the pinned path) with the active torch."""
    try:
        _ensure_on_path()
        import flashinfer  # noqa: F401

        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _flashinfer():
    _ensure_on_path()
    import flashinfer

    return flashinfer


class _RaggedPrefill:
    """Cached single-request ragged-prefill wrapper (mask packed once at plan).

    The 18 L layers share one block-causal prefix mask per forward, so we re-plan
    only when the (M, mask-identity) changes — one plan/forward, reused across
    layers. Workspace is allocated once (128 MiB is ample for M=968 × hd256).
    """

    def __init__(self) -> None:
        self._wr = None
        self._key = None  # (M, num_qo_heads, num_kv_heads, head_dim)
        self._mask_tag = None  # (data_ptr, sum) — cheap change detector
        self._ws = None

    def _plan(self, M, HQ, HKV, D, mask_bool, scaling, dtype, device):
        fi = _flashinfer()
        if self._ws is None:
            self._ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        key = (M, HQ, HKV, D)
        if self._wr is None or self._key != key:
            self._wr = fi.BatchPrefillWithRaggedKVCacheWrapper(self._ws, kv_layout="NHD")
            self._key = key
            self._mask_tag = None
        tag = (mask_bool.data_ptr(), int(mask_bool.sum().item()))
        if self._mask_tag != tag:
            qo_indptr = torch.tensor([0, M], dtype=torch.int32, device=device)
            kv_indptr = torch.tensor([0, M], dtype=torch.int32, device=device)
            self._wr.plan(
                qo_indptr, kv_indptr, HQ, HKV, D, D,
                custom_mask=mask_bool, sm_scale=float(scaling),
                q_data_type=dtype, kv_data_type=dtype,
            )
            self._mask_tag = tag
        return self._wr

    def run(self, query, key, value, attention_mask, scaling):
        # query [B,HQ,M,D], key/value [B,HKV,M,D]; B==1 for the Pi05 L-prefill.
        B, HQ, M, D = query.shape
        HKV = key.shape[1]
        if B != 1:
            raise ValueError(f"flashinfer L attn expects B=1, got {B}")
        dtype, device = query.dtype, query.device
        # enginetailor additive mask [B,1,M,Mk] → boolean [M,Mk] (True == attend).
        Mk = key.shape[2]
        am = attention_mask[:, :, :, :Mk]
        mask_bool = (am[0, 0] > _MASK_NEG).contiguous()
        wr = self._plan(M, HQ, HKV, D, mask_bool, scaling, dtype, device)
        qf = query[0].transpose(0, 1).contiguous()  # [M,HQ,D]
        kf = key[0].transpose(0, 1).contiguous()     # [M,HKV,D]
        vf = value[0].transpose(0, 1).contiguous()
        out = wr.run(qf, kf, vf)                      # [M,HQ,D]
        # HF contract: return [B, M, HQ, D] (caller reshapes to [B,M,HQ*D]).
        return out.unsqueeze(0), None


_PREFILL = _RaggedPrefill()


def flashinfer_attention_forward(module, query, key, value, attention_mask,
                                 dropout: float = 0.0, scaling=None, **kwargs):
    """HF ``ALL_ATTENTION_FUNCTIONS['flashinfer']`` interface for Gemma (hd256).

    Same math as ``sdpa``/``eager`` (bf16 softmax attention), GQA handled natively
    by FlashInfer (no repeat_kv expand). Returns ``(attn_output, None)``.
    """
    if scaling is None:
        scaling = module.head_dim ** -0.5
    return _PREFILL.run(query, key, value, attention_mask, scaling)


@functools.lru_cache(maxsize=1)
def register_flashinfer_attention() -> bool:
    """Register the ``flashinfer`` backend into HF's attention registry (idempotent).

    Returns False (no-op) if flashinfer is unavailable, so callers can fall back.
    """
    if not flashinfer_available():
        return False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register("flashinfer", flashinfer_attention_forward)
        return True
    except Exception:
        return False
