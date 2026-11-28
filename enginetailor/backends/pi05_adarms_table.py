"""AdaRMS modulation-table precompute for π₀.₅ (Pi05) on Jetson Orin (sm_87).

VERDICT: ENABLE (env-gated, tip default **ON**; kill switch ``ENGINETAILOR_PI05_ADARMS_TABLE=0``).
The single largest CLEAN, bit-identical A-stage lever measured by
``phyai-stage-gemm-attr`` (ev78): reclaim the per-step AdaRMS modulation recompute.

The mechanism (engineering, already measured — not discovery)
-------------------------------------------------------------
The Gemma-300M action expert uses **AdaRMSNorm**: every ``GemmaRMSNorm.forward``
with a conditioning ``cond`` computes ``modulation = self.dense(cond)`` (a
``cond_dim → 3*dim`` linear), then ``scale, shift, gate = chunk(modulation, 3)``
(reuse-boundary patched transformers ``modeling_gemma.py`` GemmaRMSNorm). enginetailor
recomputes that projection **inside every norm on every one of the 10 denoise
steps** — 18 layers × 2 norms + 1 final = **37 sites × 10 steps = 370 tiny
1024→3072 GEMMs**, memory-bound weight reloads (~2.33 GB traffic) = ~16.45 ms of
the 125.7 ms in-graph A-stage.

But the AdaRMS ``cond`` for step ``i`` is a **deterministic** function of the
frozen Euler schedule (``Pi0Network._all_conds`` → sinusoidal(1 - i/N) → time-MLP
→ silu), and each site's ``dense`` is a fixed linear. So
``modulation[site][i] == dense_site(all_conds[i])`` can be **projected ONCE** at
graph-build and per step just **indexed** — exactly PhyAI's
``build_modulation_tables`` / ``bind_euler_schedule`` mechanism
(``model_runner_pi05.py:545``, ``modeling_pi05.py:882`` in the read-only PhyAI ref;
its ``_mod_tables.step(i)`` indexer). project-once ≈ 1.64 ms → **~14.8 ms
reclaimable**, and because it is the *same* linear over the *same* deterministic
cond values just hoisted out of the loop, it is **bit-identical**.

Faithfulness (the whole point)
------------------------------
Each table row is built by calling the **real** ``dense`` with the **same M=1
input** the oracle uses per step (``dense(all_conds[i:i+1])``), then the captured
step reads that row via ``index_select`` — so the candidate norm output equals the
oracle norm output to the *bit* at every (site, step). ``faithfulness_maxdiff`` must
report ``0.0``; the candidate-vs-oracle gate relerr stays unchanged (5.859e-3 from
the down_proj + sdpa levers — this lever adds **zero** drift). The oracle path
(``ENGINETAILOR_PI05_ADARMS_TABLE`` off → real ``self.dense(cond)``) is left byte-identical.

Composition / graph
-------------------
Wired into the **manual A CUDA-graph** (``Pi05DenoiseGraph``), which is the tip
A-stage under ``STAGES=LA CUSTOM_OPS=down`` (custom-ops drops A-fusion → manual
graph). The per-site ``dense`` is swapped to a cached step-indexer **only for the
duration of graph CAPTURE** (mirroring ``pi05_bf16_ops.swap_l_down_proj``) and
restored in ``finally`` — so the frozen oracle ``forward`` and the default path stay
byte-for-byte intact. The captured step then reads ``M[step_idx]`` (a tiny gather)
instead of the memory-bound dense GEMM; the persistent per-site tables + the shared
``step_idx`` device tensor live on the graph object so the captured graph's
``index_select`` reads valid fixed addresses across all replays. "The dense GEMMs
leave the captured graph" (PhyAI). Under a CUDA graph, launch overhead is already
collapsed, so this recovers real **GPU execution** time (the memory-bound weight
reloads), consistent with the ``gemma_rmsnorm`` / ``iterative-denoise-graph-replay``
lesson.

Env gate
--------
``ENGINETAILOR_PI05_ADARMS_TABLE`` = ``1``/on (DEFAULT tip, project-once table) |
``0``/off (per-step recompute — oracle math). Kill switch OFF restores the pre-lever tip.
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn


def adarms_table_enabled() -> bool:
    """Is the AdaRMS modulation-table precompute on? DEFAULT **ON** (tip).

    ``ENGINETAILOR_PI05_ADARMS_TABLE`` = ``1``/on (default) → project-once table;
    ``0``/off → per-step ``self.dense(cond)`` recompute (oracle math).
    """
    return os.environ.get("ENGINETAILOR_PI05_ADARMS_TABLE", "1").strip().lower() not in (
        "", "0", "off", "false", "no")


def adarms_norm_sites(net) -> list[nn.Module]:
    """The action-expert (gemma_expert) AdaRMSNorm sites that own a ``.dense``.

    Only the Gemma-300M action expert is AdaRMS (``use_adarms=[False, True]`` in
    ``PaliGemmaWithExpertModel``); the Gemma-2B language model has ``use_adarms``
    False and its norms carry ``dense=None`` (they are skipped). Each expert layer
    contributes ``input_layernorm`` + ``post_attention_layernorm``, plus the final
    ``model.norm`` — 18×2 + 1 = 37 sites on the libero contract.
    """
    ex = net.paligemma_with_expert.gemma_expert.model
    sites: list[nn.Module] = []
    for layer in ex.layers:
        sites.append(layer.input_layernorm)
        sites.append(layer.post_attention_layernorm)
    sites.append(ex.norm)
    return [s for s in sites if getattr(s, "dense", None) is not None]


class _CachedModulationDense(nn.Module):
    """Drop-in for a ``GemmaRMSNorm.dense`` (the ``cond_dim → 3*dim`` AdaRMS linear)
    that returns a PRECOMPUTED per-step modulation row instead of recomputing.

    ``forward(cond)`` ignores ``cond``'s *value* (the modulation is a deterministic
    function of the denoise step) and returns ``table[step_idx]`` via a gather — the
    same ``(1, 3*dim)`` tensor ``dense(cond)`` would produce, because ``table[i]`` was
    built by calling the real ``dense`` on the same ``all_conds[i:i+1]``. ``step_idx``
    is a shared persistent ``int64`` device tensor the graph advances each step
    (graph-capturable: a fixed-shape ``index_select`` over fixed addresses).

    ``table`` / ``step_idx`` are held as PLAIN attributes (not Parameters/buffers) so
    ``nn.Module.to()`` / ``.parameters()`` never touch them; their lifetime is owned
    by the graph object, not this transient wrapper.
    """

    def __init__(self, table: torch.Tensor, step_idx: torch.Tensor):
        super().__init__()
        self._table = table        # (num_steps, 3*dim), dtype == dense.weight.dtype
        self._step_idx = step_idx   # (1,) int64 device tensor, shared across sites

    def forward(self, cond):  # noqa: ARG002 — cond is intentionally unused
        return self._table.index_select(0, self._step_idx)


def build_modulation_tables(net, all_conds: torch.Tensor):
    """Project the whole ``(num_steps, cond)`` AdaRMS modulation table ONCE per site.

    Returns ``[(site, orig_dense, table)]`` where ``table[i] == orig_dense(
    all_conds[i:i+1])`` — built with the **real** ``dense`` at **M=1** so each row is
    bit-identical to the per-step recompute the oracle runs. ``all_conds`` is
    ``Pi0Network._all_conds(num_steps, device)`` (shape ``(num_steps, width)``); it is
    consumed in whatever grad/inference mode the caller is in (the compile path is
    ``inference_mode(False)+no_grad``, the manual-graph path is ``inference_mode``),
    so the table tensors match the surrounding path.
    """
    sites = adarms_norm_sites(net)
    num_steps = int(all_conds.shape[0])
    built = []
    with torch.no_grad():
        for site in sites:
            orig = site.dense
            rows = [orig(all_conds[i:i + 1]) for i in range(num_steps)]
            table = torch.cat(rows, dim=0).contiguous()
            built.append((site, orig, table))
    return built


@contextlib.contextmanager
def install_modulation_tables(built, step_idx: torch.Tensor):
    """Swap each site's ``.dense`` → a cached step-indexer for the block, then restore.

    Candidate-only, mirroring ``pi05_bf16_ops.swap_l_down_proj``: the caller wraps the
    graph CAPTURE (warmup + ``torch.cuda.graph``) in this, and the ``finally`` restores
    the frozen originals before the gate re-runs the oracle. The captured graph keeps
    working after restore because it reads the persistent ``table`` / ``step_idx``
    memory (kept alive by the graph object), not these transient wrappers.
    """
    swapped = []
    try:
        for site, orig, table in built:
            site.dense = _CachedModulationDense(table, step_idx)
            swapped.append((site, orig))
        yield
    finally:
        for site, orig in swapped:
            site.dense = orig


def faithfulness_maxdiff(net, all_conds: torch.Tensor):
    """Unit check: max|Δ| between the cached-table modulation and the live recompute
    across every (site, step). Bit-identical ⇒ returns exactly ``0.0``.

    Returns ``(maxdiff, n_sites, n_steps)``.
    """
    built = build_modulation_tables(net, all_conds)
    step_idx = torch.zeros(1, dtype=torch.long, device=all_conds.device)
    num_steps = int(all_conds.shape[0])
    maxdiff = 0.0
    with torch.no_grad():
        for site, orig, table in built:
            cached = _CachedModulationDense(table, step_idx)
            for i in range(num_steps):
                step_idx.fill_(i)
                got = cached(all_conds[i:i + 1]).float()
                ref = orig(all_conds[i:i + 1]).float()
                maxdiff = max(maxdiff, (got - ref).abs().max().item())
    return maxdiff, len(built), num_steps
