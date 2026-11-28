"""RoPE backends — community fused rotary kernels behind a stable contract.

Oracle (`ops.rope.reference`, called per-tensor by `Qwen3.forward`) stays on the
hand-written rotate_half path. These backends serve only the *task* side: the
graph / batched decode paths, toggled via `ENGINETAILOR_ROPE_BACKEND`.

    reference   — the per-tensor rotate_half reference, applied to q and k.
    flashinfer  — ONE fused flashinfer.rope kernel rotating q AND k together
                  (GPU-only), collapsing the many pointwise rope launches/token.
"""

from __future__ import annotations

import os
import weakref

import torch

from ..ops.rope import reference as _rope_reference


def reference_qk(q, k, cos, sin, positions, theta):
    """Per-tensor reference RoPE on both q and k — the fallback / A-B path.
    Same math (and same bf16 rounding) as the oracle's rope, just applied to the
    two tensors in one call site. Returns (q_rot, k_rot)."""
    return _rope_reference(q, cos, sin), _rope_reference(k, cos, sin)


def flashinfer_qk(q, k, cos, sin, positions, theta):
    """Single fused RoPE kernel over ALL q and k heads for one decode step.

    flashinfer.rope.apply_rope_pos_ids(q, k, pos_ids, interleave=False, ...) applies
    the NeoX / rotate_half rotation (interleave=False == the HF reference form) to
    both tensors in one launch, computing cos/sin internally from `pos_ids` + theta.
    q/k must be 3-D (nnz, n_heads, head_dim); pos_ids is (nnz,) int32.

    Numerics (bf16, decode shape — see ops.rope.rope_selftest): faithful-fusion
    class — max_err ~1 bf16 ULP (1.6e-2) on ~20% of elements, exact at pos 0. The
    kernel rounds cos/sin once at fp32; the reference rounds them to bf16 first.
    Same 1-ULP class the teacher-forced top-1 gate (>=98%) is built to accept.
    GPU-only. Returns (q_rot, k_rot) with the input shapes restored."""
    import flashinfer

    if not q.is_cuda:
        raise ValueError("flashinfer rope backend expects a cuda device")
    pos_ids = positions.to(torch.int32)
    q_rot, k_rot = flashinfer.rope.apply_rope_pos_ids(
        q.contiguous(), k.contiguous(), pos_ids,
        interleave=False, rope_theta=float(theta),
    )
    return q_rot.view_as(q), k_rot.view_as(k)


def get(name: str):
    return {"reference": reference_qk, "flashinfer": flashinfer_qk}[name]


# --------------------------------------------------------------------------- #
# Llama-3.1 prefill fused q+k RoPE  (task/llama31-sm100-pp-rope-fuse)
#
# The post-SwiGLU-fusion prefill attribution
# (runs/llama31-sm100-pp-postfuse-confirm/RESULT.md) names RoPE as the top
# reducible residual: 14.9%/15.1% of wall (7.87/16.72 ms @4k/8k), issued as a
# 320-kernel cat+mul+add reference — `ops.rope.reference` called twice per layer
# (once for q, once for k) x 32 layers. This collapses those two per-layer calls
# into ONE fused flashinfer kernel over q AND k.
#
# The math must stay faithful to the Llama-3.1 *scaled* RoPE: enginetailor's `_cos_sin`
# already bakes the frozen `_llama3_inv_freq` low/high-freq wavelength bands into
# the cos/sin tables, so we feed the fused kernel *those exact per-position
# angles* via the cos/sin-CACHE API (`apply_rope_with_cos_sin_cache`) — which
# does NOT recompute inv_freq from a scalar theta (that is the WRONG math for
# llama3 scaling; the old `flashinfer_qk` / `apply_rope_pos_ids` path recomputes
# and must not be reused here). is_neox=True == the reference's rotate_half
# ([-x2, x1]) convention.
#
# Kill switch: ENGINETAILOR_LLAMA_PP_ROPE_FUSED=0 (default ON). In-process A/B toggle:
# set_llama_pp_rope_fused(False) — runs the byte-for-byte `_rope_reference(q)` /
# `_rope_reference(k)` fallback (same math + bf16 rounding as the oracle rope),
# for paired same-session measurement on one resident model.
# --------------------------------------------------------------------------- #

# Runtime enable state: None = read the env kill switch lazily on first use.
_PP_ROPE_STATE = {"enabled": None}
_PP_ROPE_AVAIL = None
# Per-forward memo: `_cos_sin` builds one cos/sin pair reused across all 32
# layers, so build the flashinfer cache view once per forward, not 32x.
_PP_CACHE_MEMO: dict[int, tuple] = {}
_PP_POS_MEMO: dict[tuple, torch.Tensor] = {}


def _pp_env_enabled() -> bool:
    v = os.environ.get("ENGINETAILOR_LLAMA_PP_ROPE_FUSED", "1").strip().lower()
    return v not in ("0", "false", "off", "no")


def set_llama_pp_rope_fused(on: bool) -> None:
    """In-process A/B toggle for the fused prefill RoPE (matches the env kill
    switch ENGINETAILOR_LLAMA_PP_ROPE_FUSED). Flip per-rep on one resident model so the
    OFF arm is the byte-identical reference-rope fallback."""
    _PP_ROPE_STATE["enabled"] = bool(on)


def llama_pp_rope_enabled() -> bool:
    if _PP_ROPE_STATE["enabled"] is None:
        _PP_ROPE_STATE["enabled"] = _pp_env_enabled()
    return _PP_ROPE_STATE["enabled"]


def llama_pp_rope_available() -> bool:
    """flashinfer present with the cos/sin-cache rope entrypoint."""
    global _PP_ROPE_AVAIL
    if _PP_ROPE_AVAIL is None:
        try:
            import flashinfer
            _PP_ROPE_AVAIL = hasattr(flashinfer.rope, "apply_rope_with_cos_sin_cache")
        except Exception:
            _PP_ROPE_AVAIL = False
    return _PP_ROPE_AVAIL


def _pp_cos_sin_cache(cos, sin, head_dim):
    """flashinfer cos_sin_cache = [cos_half | sin_half] in fp32, one row per
    token. enginetailor `_cos_sin` returns the FULL [T, head_dim] tables (duplicated
    halves), so slice the first half of each and concat. Upcasting the *bf16*
    cos/sin (flashinfer requires fp32) preserves the reference's bf16 angle
    rounding exactly — the faithful-fusion class (op-level: <=1 bf16 ULP on
    ~20% of elements). Memoized on the cos tensor's identity (built once per
    forward, reused across all 32 layers)."""
    key = id(cos)
    ent = _PP_CACHE_MEMO.get(key)
    if ent is not None and ent[0]() is cos:
        return ent[1]
    half = head_dim // 2
    cache = torch.cat([cos[:, :half].float(), sin[:, :half].float()],
                      dim=-1).contiguous()
    _PP_CACHE_MEMO[key] = (weakref.ref(cos), cache)
    if len(_PP_CACHE_MEMO) > 8:  # drop entries whose cos tensor was freed
        for dead in [k for k, (r, _) in _PP_CACHE_MEMO.items() if r() is None]:
            _PP_CACHE_MEMO.pop(dead, None)
    return cache


def _pp_local_positions(T, device):
    """Cache rows are indexed 0..T-1 (they already carry the absolute-position
    angles from `_cos_sin`), so the fused kernel indexes with local positions."""
    key = (T, str(device))
    p = _PP_POS_MEMO.get(key)
    if p is None:
        p = torch.arange(T, device=device, dtype=torch.int64)
        _PP_POS_MEMO[key] = p
    return p


def llama_apply_rope_fused(q, k, cos, sin, *, enabled=None):
    """ONE fused flashinfer RoPE kernel over q AND k for the Llama-3.1 BF16
    prefill fast path — replaces the two per-layer `_rope_reference` calls.

    q: (T, n_heads, head_dim), k: (T, n_kv, head_dim); cos/sin: (T, head_dim)
    the FULL duplicated-half tables from `Llama._cos_sin` (llama3-scaled).
    Returns (q_rot, k_rot) as fresh tensors with the input shapes restored — the
    reference rope also returns copies, so q/k are left untouched for the KV
    write. Faithful to the reference: fed the reference's own per-position
    angles via the cos/sin-cache API (no inv_freq recompute), is_neox=True.

    VERDICT (KEPT, default-ON behind ENGINETAILOR_LLAMA_PP_ROPE_FUSED=0): see RESULT.md
    for task/llama31-sm100-pp-rope-fuse — op-level max|Δ| ~1 bf16 ULP vs
    `ops.rope.reference` at 4k/8k GQA 32/8, teacher-forced gate stays PASS, and
    the fused kernel collapses the 2x32 cat+mul+add rope launches to one kernel.
    Falls back to the byte-identical reference rope when disabled / unavailable /
    on CPU (so the smoke gate and the OFF A/B arm are exact)."""
    selected = llama_pp_rope_enabled() if enabled is None else bool(enabled)
    if not selected or not q.is_cuda or not llama_pp_rope_available():
        return _rope_reference(q, cos, sin), _rope_reference(k, cos, sin)
    import flashinfer

    T, nh, d = q.shape
    nkv = k.shape[1]
    cache = _pp_cos_sin_cache(cos, sin, d)
    pos = _pp_local_positions(T, q.device)
    q_rot, k_rot = flashinfer.rope.apply_rope_with_cos_sin_cache(
        pos,
        q.reshape(T, nh * d).contiguous(),
        k.reshape(T, nkv * d).contiguous(),
        d, cache, is_neox=True,
    )
    return q_rot.view(T, nh, d), k_rot.view(T, nkv, d)


# --------------------------------------------------------------------------- #
# Llama-3.1 batched DECODE fused q+k RoPE  (task/llama31-sm100-serve-postoverlap-
# rope-reland; re-land of task/llama31-sm100-serve-b16-rope-fuse under the flipped
# post-overlap precondition).
#
# The served B=16 continuous-batch decode step (`Llama.forward_static_batched`,
# driven by `BatchedGraphDecoder`) applies RoPE to q AND k with the per-tensor
# `ops.rope.reference` — 2 calls x 32 layers => ~320 pointwise kernels/step, a
# reconfirmed 0.85 ms/step / ~16% of the B=16 decode GPU union. This collapses
# those two per-layer reference calls into ONE fused flashinfer cos/sin-cache
# kernel over q AND k, exactly as the accepted prefill fusion does.
#
# The decode shapes map ONTO the prefill fusion 1:1: q (B,nh,d), k (B,nkv,d),
# and cos/sin are (B,head_dim) — one row per batch element carrying that row's
# distinct nonuniform position angle (from the frozen `Llama._cos_sin(idx)`,
# already llama3-scaled). So batch element b uses cos/sin row b, i.e. local
# position `arange(B)`. We therefore reuse the SAME proven core helpers
# (`_pp_cos_sin_cache`, `_pp_local_positions`, `apply_rope_with_cos_sin_cache`,
# is_neox=True). No inv_freq recompute (that would break llama3 scaling), no new
# kernel, no vendored header, no q/k norm (Llama has none).
#
# Kill switch ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED (SEPARATE from the prefill switch):
# ON (default, after the post-overlap c16 WIN) = the fused path; OFF (=0) = the
# byte-identical two `_rope_reference` calls = exact pre-fusion tip. In-process
# A/B toggle: set_llama_batch_rope_fused(bool).
# --------------------------------------------------------------------------- #

_BATCH_ROPE_STATE = {"enabled": None}
_BATCH_ROPE_AVAIL = None


def _batch_env_enabled() -> bool:
    # Default ON after the post-overlap c16 WIN (task llama31-sm100-serve-
    # postoverlap-rope-reland: focused 0.5587 ms/step decode saving + pooled
    # +5.64% c16, both opposite-order pairs >=3%). Rollback: set =0 (or off/
    # false/no) for the byte-identical reference-rope decode path.
    v = os.environ.get("ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED", "1").strip().lower()
    return v not in ("0", "false", "off", "no")


def set_llama_batch_rope_fused(on: bool) -> None:
    """In-process A/B toggle for the fused batched-decode RoPE (matches the env
    kill switch ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED). Flip per round-block on one resident
    model so the OFF arm is the byte-identical reference-rope fallback."""
    _BATCH_ROPE_STATE["enabled"] = bool(on)


def llama_batch_rope_enabled() -> bool:
    if _BATCH_ROPE_STATE["enabled"] is None:
        _BATCH_ROPE_STATE["enabled"] = _batch_env_enabled()
    return _BATCH_ROPE_STATE["enabled"]


def llama_batch_rope_available() -> bool:
    """flashinfer present with the cos/sin-cache rope entrypoint."""
    global _BATCH_ROPE_AVAIL
    if _BATCH_ROPE_AVAIL is None:
        try:
            import flashinfer
            _BATCH_ROPE_AVAIL = hasattr(
                flashinfer.rope, "apply_rope_with_cos_sin_cache")
        except Exception:
            _BATCH_ROPE_AVAIL = False
    return _BATCH_ROPE_AVAIL


def llama_apply_rope_fused_batched(q, k, cos, sin):
    """ONE fused flashinfer RoPE kernel over q AND k for the Llama-3.1 BF16
    served B=16 batched-decode path (`Llama.forward_static_batched`) — replaces
    the two per-layer `ops.rope.reference` calls.

    q: (B, n_heads, head_dim), k: (B, n_kv, head_dim); cos/sin: (B, head_dim)
    the FULL duplicated-half tables from `Llama._cos_sin(idx)` (llama3-scaled),
    one row per batch element's distinct nonuniform position. Cache row b holds
    idx[b]'s angles, so batch row b indexes cache row b (pos = arange(B)).
    Returns (q_rot, k_rot) as fresh tensors with the input shapes restored — the
    reference rope also returns copies, so q/k are left untouched for the KV
    write. Faithful to the reference: fed the reference's own per-position angles
    via the cos/sin-cache API (no inv_freq recompute), is_neox=True.

    VERDICT (WIN, default-ON behind ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED=0 rollback; see
    RESULT.md for task/llama31-sm100-serve-postoverlap-rope-reland): a re-land of
    the LS4 faithful fusion (op-level max|Δ| ~1 bf16 ULP vs `ops.rope.reference`,
    teacher-forced gate PASS 99.2%) under the post-overlap GPU-bound decode step
    — focused 0.5587 ms/step decode saving that now translates to pooled +5.64%
    exact VibeSys c16 aggregate output tok/s (both opposite-order pairs +4.76% /
    +6.61%, >=3%). Falls back to the byte-identical reference rope when disabled /
    unavailable / on CPU (so the OFF A/B arm and the smoke gate are exact)."""
    if (not llama_batch_rope_enabled() or not q.is_cuda
            or not llama_batch_rope_available()):
        return _rope_reference(q, cos, sin), _rope_reference(k, cos, sin)
    import flashinfer

    B, nh, d = q.shape
    nkv = k.shape[1]
    cache = _pp_cos_sin_cache(cos, sin, d)
    pos = _pp_local_positions(B, q.device)
    q_rot, k_rot = flashinfer.rope.apply_rope_with_cos_sin_cache(
        pos,
        q.reshape(B, nh * d).contiguous(),
        k.reshape(B, nkv * d).contiguous(),
        d, cache, is_neox=True,
    )
    return q_rot.view(B, nh, d), k_rot.view(B, nkv, d)
