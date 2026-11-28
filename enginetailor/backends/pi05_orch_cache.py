"""Per-call orchestration cache for π₀.₅ (Pi05) on Jetson Orin (sm_87).

VERDICT: ENABLE (env-gated, tip default **ON**; kill switch ``ENGINETAILOR_PI05_ORCH_CACHE=0``).
Reclaim the per-call *orchestration* the ``phyai-stage-gemm-attr`` attribution
(#1) measured as an ~18.4 ms bucket that is enginetailor host/glue overhead (full-step
wall minus the V/L/A stage-sum) while the reference engine caches it to ~0.

The mechanism (engineering, already measured — not discovery)
-------------------------------------------------------------
For the FIXED libero contract (B=1, 3 cameras, dense prefix M=968, 10 flow
steps) the observation layout + attention masks enginetailor rebuilds on **every**
``forward_candidate`` call are **invariant** — they are pure functions of the
padding pattern (``prefix_pad_masks`` / ``prefix_att_masks``) and the frozen
shapes, not of the image pixels / language token ids / initial noise. enginetailor still
rebuilds them every call:

  * ``make_att_2d_masks`` + ``_prepare_attention_masks_4d`` → the block-causal
    prefix additive mask ``[1,1,M,M]`` (bf16) and ``prefix_position_ids`` — the
    L-stage layout.
  * ``_denoise_cache`` → the A-stage suffix→prefix additive mask ``[1,1,H,M+H]``,
    the suffix ``position_ids`` and the expert RoPE ``(cos, sin)`` — all constant
    across the 10 denoise steps AND across calls.
  * ``_all_conds`` → the deterministic Euler-schedule AdaRMS conditioning table
    (a function of ``num_flow_steps`` only). Under ``ENGINETAILOR_PI05_ADARMS_TABLE=1`` it
    is *dead at run time* (the captured norms read the modulation table via
    ``step_idx``; ``all_conds`` is only consumed on the non-table branch), so
    recomputing it every call is pure waste on the tip.
  * the ``torch.compile`` entry ``.clone()``s of those masks (the compile path
    needs NORMAL, non-inference tensors) and the ``refresh_denoise_cache`` copy
    into the persistent graph buffers.

Build them **once** for the frozen contract and **reuse** them across calls
(rebuild only when the contract key changes). This is exactly what the reference
engine does (~0 per-call orchestration).

Faithfulness (the whole point)
------------------------------
The cache is keyed on ``(prefix_len, bsize, dtype, device)`` AND validated by an
**exact** ``torch.equal`` on ``prefix_pad_masks`` / ``prefix_att_masks`` — so a
changed padding pattern (or shape) *rebuilds*, never silently reuses a stale
mask. The cached tensors are built by the **same** frozen helpers the per-call
path uses, so ``cached == rebuilt`` to the bit at every element
(``faithfulness_maxdiff`` must report ``0.0``). This lever adds **zero** numeric
drift: the candidate-vs-oracle gate relerr stays 5.859e-3 (from the down_proj +
sdpa levers). The kill-switch path (``ENGINETAILOR_PI05_ORCH_CACHE=0``) is byte-identical.

Normal-tensor building. ``forward_candidate`` runs under ``@torch.inference_mode``
so its intermediates are *inference* tensors, which ``torch.compile`` cannot
consume ("Inference tensors cannot be saved for backward"). The cache builds its
tensors under ``inference_mode(False)+no_grad()`` (reading the inference-mode
inputs is fine; the outputs are NORMAL tensors) — so the compile path can use the
cached masks **directly, without the per-call clone**. Reading a NORMAL tensor on
the eager / manual-graph paths under ``inference_mode`` is likewise fine.

Env gate
--------
``ENGINETAILOR_PI05_ORCH_CACHE`` = ``1``/on (DEFAULT tip, build-once/reuse) |
``0``/off (rebuild-per-call). Kill switch OFF restores the pre-lever tip.
"""
from __future__ import annotations

import os

import torch

from ..models.pi05.model import make_att_2d_masks


def orch_cache_enabled() -> bool:
    """Is the per-call orchestration cache on? DEFAULT **ON** (tip).

    ``ENGINETAILOR_PI05_ORCH_CACHE`` = ``1``/on (default) → build-once/reuse the invariant
    layout + masks; ``0``/off → rebuild every call.
    """
    return os.environ.get("ENGINETAILOR_PI05_ORCH_CACHE", "1").strip().lower() not in (
        "", "0", "off", "false", "no")


def get_orch_cache(net) -> "Pi05OrchCache":
    """The net's persistent orchestration cache (created on first use)."""
    oc = getattr(net, "_pi05_orch_cache", None)
    if oc is None:
        oc = Pi05OrchCache()
        net._pi05_orch_cache = oc
    return oc


class Pi05OrchCache:
    """Holds the invariant per-call orchestration tensors for the frozen contract.

    All cached tensors are NORMAL (non-inference) so the ``torch.compile`` entry
    path can consume them without a clone. Keyed on a cheap shape/dtype signature
    plus an exact content match on the padding masks (``torch.equal``), so any
    contract change rebuilds rather than reusing a stale layout.
    """

    def __init__(self):
        self._key = None                 # (prefix_len, bsize, dtype, device_str)
        self._pad_key = None             # NORMAL clone of prefix_pad_masks (exact key)
        self._att_key = None             # NORMAL clone of prefix_att_masks (exact key)
        self.prefix_mask_4d = None       # [1,1,M,M] bf16 additive L-stage mask (NORMAL)
        self.prefix_position_ids = None  # [1,M] int64 L-stage positions (NORMAL)
        self.denoise_cache = None        # (mask_4d, pos_ids, (cos, sin)) A-stage (NORMAL)
        self._denoise_nsteps = None
        self.all_conds = None            # (num_steps, width) AdaRMS conditioning (NORMAL)
        self._refreshed_graph_id = None  # id() of the graph the denoise_cache was copied into

    # ---- key / validity ---------------------------------------------------- #
    @staticmethod
    def _sig(prefix_pad_masks) -> tuple:
        bsize, prefix_len = int(prefix_pad_masks.shape[0]), int(prefix_pad_masks.shape[1])
        return (prefix_len, bsize, str(prefix_pad_masks.dtype), str(prefix_pad_masks.device))

    def _matches(self, prefix_pad_masks, prefix_att_masks) -> bool:
        if self._key is None or self._key != self._sig(prefix_pad_masks):
            return False
        if self._pad_key is None or self._att_key is None:
            return False
        if self._pad_key.shape != prefix_pad_masks.shape or \
                self._att_key.shape != prefix_att_masks.shape:
            return False
        # exact content match — a changed padding pattern rebuilds (faithful).
        return bool(torch.equal(self._pad_key, prefix_pad_masks)) and \
            bool(torch.equal(self._att_key, prefix_att_masks))

    def _reset_to(self, net, prefix_pad_masks, prefix_att_masks):
        """(Re)build the invariant prefix layout for a new contract key. Builds
        NORMAL tensors via the frozen helpers, identical to the per-call rebuild."""
        with torch.inference_mode(False), torch.no_grad():
            pad = prefix_pad_masks.clone()          # NORMAL key + build input
            att = prefix_att_masks.clone()
            prefix_att_2d = make_att_2d_masks(pad, att)
            position_ids = torch.cumsum(pad, dim=1) - 1
            mask_4d = net._prepare_attention_masks_4d(prefix_att_2d)
        self._key = self._sig(prefix_pad_masks)
        self._pad_key = pad
        self._att_key = att
        self.prefix_mask_4d = mask_4d.contiguous()
        self.prefix_position_ids = position_ids.contiguous()
        # invalidate the A-stage caches — they are rebuilt lazily on demand.
        self.denoise_cache = None
        self._denoise_nsteps = None
        self.all_conds = None
        self._refreshed_graph_id = None

    # ---- prefix (L-stage) layout ------------------------------------------- #
    def prefix(self, net, prefix_pad_masks, prefix_att_masks):
        """Return (prefix_mask_4d, prefix_position_ids) for the contract, building
        once and reusing across calls. NORMAL tensors (no compile-entry clone)."""
        if not self._matches(prefix_pad_masks, prefix_att_masks):
            self._reset_to(net, prefix_pad_masks, prefix_att_masks)
        return self.prefix_mask_4d, self.prefix_position_ids

    # ---- denoise (A-stage) cache + AdaRMS conditioning --------------------- #
    def denoise(self, net, prefix_pad_masks, kv_buffer, ref_tensor, num_flow_steps):
        """Return (denoise_cache, all_conds) for the contract, building once and
        reusing. denoise_cache = (mask_4d, position_ids, (cos, sin)); all_conds =
        the Euler-schedule AdaRMS table. NORMAL tensors.

        The A-stage denoise cache depends ONLY on ``prefix_pad_masks`` (+ the fixed
        suffix shape / kv max-len / dtype), not on the att masks — so it validates
        independently on an exact ``torch.equal`` of the padding mask. On the tip
        ``prefix`` runs first and has already set the pad key; this rebuilds the
        denoise cache only when that key drifts (or on first use)."""
        stale = (self._pad_key is None
                 or self._pad_key.shape != prefix_pad_masks.shape
                 or not bool(torch.equal(self._pad_key, prefix_pad_masks)))
        if stale:
            with torch.inference_mode(False), torch.no_grad():
                self._pad_key = prefix_pad_masks.clone()
            self.denoise_cache = None
            self._denoise_nsteps = None
            self._refreshed_graph_id = None
        if self.denoise_cache is None:
            with torch.inference_mode(False), torch.no_grad():
                dc = net._denoise_cache(self._pad_key, kv_buffer, ref_tensor)
                self.denoise_cache = (
                    dc[0].contiguous(), dc[1].contiguous(),
                    (dc[2][0].contiguous(), dc[2][1].contiguous()),
                )
        if self.all_conds is None or self._denoise_nsteps != int(num_flow_steps):
            with torch.inference_mode(False), torch.no_grad():
                self.all_conds = net._all_conds(int(num_flow_steps), ref_tensor.device).contiguous()
                self._denoise_nsteps = int(num_flow_steps)
        return self.denoise_cache, self.all_conds

    # ---- persistent-graph refresh bookkeeping ------------------------------ #
    def needs_refresh(self, graph) -> bool:
        """True iff the (invariant) denoise_cache has not yet been copied into
        THIS graph's persistent buffers. After the first copy the values are
        constant, so later calls skip the ``refresh_denoise_cache`` copy."""
        return self._refreshed_graph_id != id(graph)

    def mark_refreshed(self, graph):
        self._refreshed_graph_id = id(graph)


def faithfulness_maxdiff(net, prefix_pad_masks, prefix_att_masks, kv_buffer,
                         ref_tensor, num_flow_steps):
    """Unit check: max|Δ| between the cached orchestration tensors and a fresh
    per-call rebuild, over the prefix mask/positions, the denoise cache
    (mask / positions / cos / sin) and ``all_conds``. Bit-identical ⇒ ``0.0``.

    Returns ``(maxdiff, n_tensors)``.
    """
    oc = Pi05OrchCache()
    pm4, ppos = oc.prefix(net, prefix_pad_masks, prefix_att_masks)
    dc, allc = oc.denoise(net, prefix_pad_masks, kv_buffer, ref_tensor, num_flow_steps)
    with torch.inference_mode():
        r_att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        r_ppos = torch.cumsum(prefix_pad_masks, dim=1) - 1
        r_pm4 = net._prepare_attention_masks_4d(r_att2d)
        r_dc = net._denoise_cache(prefix_pad_masks, kv_buffer, ref_tensor)
        r_allc = net._all_conds(int(num_flow_steps), ref_tensor.device)
    pairs = [
        (pm4, r_pm4), (ppos, r_ppos),
        (dc[0], r_dc[0]), (dc[1], r_dc[1]),
        (dc[2][0], r_dc[2][0]), (dc[2][1], r_dc[2][1]),
        (allc, r_allc),
    ]
    maxdiff = 0.0
    for got, ref in pairs:
        maxdiff = max(maxdiff, (got.float() - ref.float()).abs().max().item())
    return maxdiff, len(pairs)
