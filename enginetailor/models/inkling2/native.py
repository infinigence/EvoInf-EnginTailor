# SPDX-License-Identifier: Apache-2.0
"""In-tree Inkling-2-Mini execution: load, prompt and greedy generation (no oMLX).

The forward pass is the vendored oMLX 0.8.2 text engine under ``vendor/``. This module
owns everything around it that the oMLX server used to own:

* loading: ``config.json`` + safetensors -> ``vendor.model_impl.Model``, with the same
  quantization handling as ``mlx_lm.utils.load_model`` (called through its public helpers,
  nothing registered into ``mlx_lm``), and the ModelOpt NVFP4 declaration of the original
  release dropped exactly as oMLX's ``normalize_inkling2_modelopt_quant`` does;
* prompting: the checkpoint's own ``chat_template.jinja`` with a generation prompt;
* thinking budget 0: the close pattern ``<|end_message|><|message_model|><|content_text|>``
  is forced as the first generated tokens, as oMLX's ``ThinkingBudgetProcessor`` does;
* greedy decoding with ``ignore_eos`` semantics (the frozen workload never stops on EOS).

MTP (the DSpark draft, ``vendor/mtp_draft.py``) runs behind ``RUNTIME_MTP`` (default ON since
TASK native-mtp-exact-verify-a): with the exact verify (``RUNTIME_MTP_EXACT``) greedy MTP-on is
token-identical to the MTP-off engine; ``runtime={"mtp": False}`` is the MTP-off engine,
token-identical to ``f5f341aa``/``f9d088a4``. Unit 2's non-exact flip was REJECTED by full judge
trial 22 (see ``RUNTIME_MTP``).

Runs under an interpreter that has ``mlx`` and ``mlx_lm`` (today the oMLX-bundled
cpython-3.11 with ``framework-mlx-base`` on ``sys.path``; see ``python_env()``).
"""

from __future__ import annotations

import glob
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

THINK_CLOSE = ("<|end_message|>", "<|message_model|>", "<|content_text|>")
APP_PYTHON = Path("/Applications/oMLX.app/Contents/Resources/Python")


def python_env() -> dict:
    """The interpreter that provides mlx/mlx_lm for this lane (no omlx package on the path)."""
    return {
        "PYTHONHOME": str(APP_PYTHON / "cpython-3.11"),
        "python": str(APP_PYTHON / "cpython-3.11" / "bin" / "python3"),
        "site_packages": str(APP_PYTHON / "framework-mlx-base" / "lib" / "python3.11" / "site-packages"),
    }


def _normalize_config(config: dict) -> dict:
    from .vendor import INKLING2_MODEL_TYPES

    if config.get("model_type") in INKLING2_MODEL_TYPES and not isinstance(config.get("quantization"), dict):
        qc = config.get("quantization_config")
        if isinstance(qc, dict) and qc.get("quant_method") == "modelopt":
            # The release declares its native NVFP4/MXFP8 experts as ModelOpt NVFP4; the
            # Inkling-2 loader builds the expert carriers itself (vendor.loader).
            del config["quantization_config"]
    return config


def load(model_dir: str | Path):
    """Build the vendored model from a checkpoint directory; returns ``(model, tokenizer, config)``."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import utils as lu

    from .vendor.model_impl import Model, ModelArgs

    path = Path(model_dir)
    config = _normalize_config(lu.load_config(path))
    weights: dict = {}
    for wf in sorted(glob.glob(str(path / "model*.safetensors"))):
        weights.update(mx.load(wf))
    if not weights:
        raise FileNotFoundError(f"no model*.safetensors in {path}")
    model = Model(ModelArgs.from_dict(config))
    weights = model.sanitize(weights)

    quantization = config.get("quantization")
    if quantization is not None:
        def class_predicate(p, m):
            if p in quantization:
                return quantization[p]
            if not hasattr(m, "to_quantized") or f"{p}.scales" not in weights:
                return False
            params = lu.infer_quant_config(p, m, weights)
            if f"{p}.global_scale" in weights and lu._takes_global_scale(m):
                params["global_scale"] = True
            return params

        nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"],
                    mode=quantization.get("mode", "affine"), class_predicate=class_predicate)
    model.eval()
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    tokenizer = lu.load_tokenizer(path)
    if RUNTIME_MTP:
        attach_draft(model, path)
    return model, tokenizer, config


def attach_draft(model, model_dir: str | Path):
    """Load ``mtp.safetensors`` (the DSpark draft) once and bind it to ``model``
    (``RUNTIME_MTP``; the draft shares the target's embedding and LM head)."""
    draft = getattr(model, "_et_mtp_draft", None)
    if draft is None:
        from .vendor.mtp_draft import DSparkDraft

        draft = DSparkDraft.load(model_dir, model)
        model._et_mtp_draft = draft
    # TASK native-mtp-draft-cost-a, R2: the draft-only quantized head copy, built once here
    # (``vendor.mtp_draft.RUNTIME_D_HEAD_BITS``; 0 builds nothing).
    from .vendor import mtp_draft as _md

    if _md.RUNTIME_D_HEAD_BITS:
        draft.model.prepare_draft_head(_md.RUNTIME_D_HEAD_BITS)
    # TASK native-verify-lmhead-screen-a: the exact verify's head tables and q8 screen copy,
    # built once here (``model_impl.RUNTIME_V_ARGMAX_PAR`` / ``RUNTIME_V_HEAD_SCREEN``).
    from .vendor import model_impl as _mi

    if _mi.RUNTIME_V_ARGMAX_PAR or _mi.RUNTIME_V_HEAD_SCREEN:
        model.prepare_verify_head()
    return draft


def prompt_ids(tokenizer, messages: Sequence[dict]) -> list[int]:
    """Chat-templated prompt ids, the in-tree equivalent of the server's ``/v1/tokenize``."""
    ids = tokenizer.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return [int(t) for t in ids]


def forced_prefix(tokenizer) -> list[int]:
    out = []
    for piece in THINK_CLOSE:
        tid = tokenizer.convert_tokens_to_ids(piece)
        if not isinstance(tid, int) or tid < 0:
            raise ValueError(f"tokenizer has no id for {piece!r}")
        out.append(tid)
    return out


@dataclass
class Generation:
    prompt_tokens: int
    tokens: list[int]
    text: str
    ttft_s: float
    decode_s: float
    peak_memory_gb: float
    forced: int = 0
    step_ms: list[float] = field(default_factory=list)
    mtp: dict | None = None

    @property
    def tpot_ms(self) -> float:
        n = len(self.tokens) - 1
        return 1000.0 * self.decode_s / n if n > 0 else float("nan")


# Runtime kill switches (TASK native-runtime-parity-a, mechanisms K/P/W). The default
# is the new path; ``generate(..., runtime={...})`` or these module constants flip one
# mechanism back to the tip behaviour for the paired A/B. The judge passes neither.
RUNTIME_K_PRESIZE_KV = True  # reserve whole-request KV capacity before the first chunk
RUNTIME_P_PIPELINED_DECODE = True  # one token of lookahead via mx.async_eval
# TASK native-decode-true-lookahead-a, mechanism T (refines P): build step t+1 from the
# lazy on-device argmax of step t and submit it before the host reads token t, as
# mlx-lm's ``generate_step`` does. Off = the P loop of be1dfb80 byte-for-byte.
RUNTIME_T_TRUE_LOOKAHEAD = True
RUNTIME_W_WIRED_LIMIT = False  # recommended working-set limit; off until measured
# TASK native-mtp-port-a (Stage 2, unit 1): DSpark MTP draft + greedy verify cycle.
# VERDICT REJECTED as the default (TASK native-mtp-verify-envelope-a, unit 2). Flipped ON
# under the pre-registered paired rule (86c4ee3b depth 3: TPOT e1k/256 +6.35%, e100k/128
# +16.92%; f2de8cdc depth 2: +4.35% / +17.93%; every pair positive, TTFT within 2%), but
# full judge trial 22 on f2de8cdc was REJECTED: suite 526.50 s (-12.6% vs trial 19's
# 602.47), semantic PASS, every cell TTFT/TPOT better than trial 19, yet 3 garbled requests
# (e1k/o8192 in all 3 repeats). Cause (runs/native-mtp-verify-envelope-a/t2/garble-diag.json):
# the MTP-on greedy trajectory leaves MTP-off's at a near-tie (pos 29, gap 0.062), ends its
# answer itself at token 2234 (<|end_message|><|content_model_end_sampling|>, which the
# MTP-off path also picks given that prefix), and under the workload's ignore_eos picks
# <|endoftext|> where MTP-off picks <|message_model|> (both logits ~ -2, gap 0.82; a flat
# post-end distribution); the post-EOS continuation degenerates into an unrelated document
# and a repeated directory tree (alpha-word fraction 0.48). Teacher-forced, MTP-off agrees
# with 8140/8188 MTP-on tokens, median disagreement gap 0.073: no state corruption. Default
# OFF again in unit 2.
# VERDICT candidate default ON (TASK native-mtp-exact-verify-a, unit 3), on the exact verify
# (``RUNTIME_MTP_EXACT``): verify logits and KV/conv state array_equal to sequential decode
# steps (r1b/exactness-xattn.json, e1k/e10k/e100k, L = 2/3/4, rollback included); R2 greedy
# MTP-on (depth 2) token-identical to MTP-off on all six judge cells at full length (e1k/e10k/
# e100k x o1024/o8192) and p1024/p4096/p16384 x128 (r2/identity-all.json; o8192 TPOT 17.64 ->
# 14.38 / 18.01 -> 13.38 / 22.29 -> 19.09 ms); R3 pre-registered paired AB BA AB BA AB TPOT
# e1k/256 17.46 -> 14.32 ms (+17.96% median, 5/5 positive), e100k/128 22.21 -> 18.47 ms
# (+16.87%, 5/5), e1k TTFT/64 +0.007%; 1.85 / 2.00 tokens per cycle. ``load`` attaches the
# draft when this is True; ``runtime={"mtp": False}`` is the MTP-off engine.
RUNTIME_MTP = True
# Drafts verified per cycle (L = depth + 1 target rows). R2 sweep (one block per k, R1
# envelope; TPOT gain e1k / e100k): k=2 +1.64/+15.15%, k=3 +4.12/+15.17%, k=4 +1.48/+7.48%,
# k=7 -8.84/-5.35%: the verify is GPU-bound and its MoE expert streaming grows with the
# distinct experts L rows touch, while acceptance saturates (~2 tokens per cycle).
# VERDICT candidate depth 2 (second pre-registered protocol, run because production-length
# o1024 decode showed k=3 marginal -- TPOT off/k3/k2 e1k 17.57/17.18/17.14, e10k
# 17.96/18.19/16.60, e100k 22.28/21.70/20.39 ms, one sample each; tokens per cycle ~1.8 at
# both): paired AB BA AB BA AB on 86c4ee3b with depth 2, TPOT e1k/256 17.63 -> 16.86 ms
# (+4.35% median, 5/5 positive), e100k/128 22.35 -> 18.34 ms (+17.93%, 5/5), e1k TTFT/64
# -0.42%; 1.81 / 1.97 tokens per cycle; identity divergences only at the same near-ties.
RUNTIME_MTP_DEPTH = 2
# TASK native-mtp-verify-envelope-a (Stage 2, unit 2), R1: the verify forward takes the
# L-row decode envelope (``vendor.model_impl.Inkling2Layer._verify_step``). Off
# (``runtime={"mtp_envelope": False}``) = unit 1's generic L > 1 verify. Only the MTP loop
# reads it; with ``RUNTIME_MTP`` off nothing changes.
RUNTIME_MTP_ENVELOPE = True
# TASK native-mtp-exact-verify-a (Stage 2, unit 3), R1: the verify forward takes the EXACT
# L-row envelope (``vendor.model_impl.Inkling2Layer._verify_step_exact``, verify="exact"):
# every verify row's logits and the KV/conv state it writes are bit-equal to the single-token
# decode step, so greedy MTP-on is token-identical to MTP-off. Default ON whenever MTP is on;
# ``runtime={"mtp_exact": False}`` restores unit 2's (faster, not bit-equal) envelope. Only
# the MTP loop reads it; with ``RUNTIME_MTP`` off nothing changes.
RUNTIME_MTP_EXACT = True
_KV_STEP = 256


def _reserve_kv_capacity(model, cache, tokens: int) -> None:
    """Mechanism K: move every step-grown KVCache into one buffer sized for the whole
    request (``tokens`` rounded up to the cache step), as oMLX's
    ``_reserve_prefill_capacity`` does. Later chunk writes land in place instead of
    concatenating a fresh buffer per 256-token step. Runs inside the TTFT clock."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    want = ((tokens + _KV_STEP - 1) // _KV_STEP) * _KV_STEP
    bufs = []
    for visit in cache:
        for c in getattr(visit, "caches", (visit,)):
            if isinstance(c, KVCache) and c.keys is None:
                c.keys = mx.zeros((1, 8, want, 128), mx.bfloat16)
                c.values = mx.zeros((1, 8, want, 128), mx.bfloat16)
                bufs += [c.keys, c.values]
    mx.eval(bufs)


def generate(model, tokenizer, ids: Sequence[int], max_tokens: int, *, prefill_step: int = 2048,
             thinking_budget_zero: bool = True, runtime: dict | None = None) -> Generation:
    """Greedy generation, ``max_tokens`` tokens, EOS ignored; fresh cache per call.

    VERDICT candidate K/P/W: K reserves whole-request KV (removes the e100k prefill
    ramp: tip chunks grow 0.56s -> 2.84s, 460 GB of grow-copies); P pipelines one
    token of lookahead with ``mx.async_eval`` (tip: 2.3 ms/step Python construction +
    0.4 ms/step argmax round trip serial after eval); W sets the recommended wired
    limit (default off until measured). Token outputs are identical to the tip when
    K/P are the only changes (allocation and scheduling only, same math).

    VERDICT candidate T (TASK native-decode-true-lookahead-a, default on, kill switch
    ``runtime={"t_true_lookahead": False}`` / ``RUNTIME_T_TRUE_LOOKAHEAD``): P still
    read ``tok_arr.item()`` before building step t+1, so the host idled through step
    t's GPU tail (loop split: ``.item()`` 1.72/1.85 ms of a 20.06/24.42 ms step at
    e1k/e100k; ``mx.async_eval`` is 16-20 ms, i.e. the host encode is the critical
    path). T builds step t+1 from the lazy argmax and submits it before ``.item()``:
    tokens identical (gate p1024/p4096/p16384 x128, e1k x256, e100k x64); paired AB BA
    AB BA AB TPOT -6.45% e1k / -5.89% e100k, every pair positive; e1k TTFT -0.18%.
    """
    import mlx.core as mx

    runtime = runtime or {}
    if bool(runtime.get("mtp", RUNTIME_MTP)):
        return _generate_mtp(model, tokenizer, ids, max_tokens, prefill_step=prefill_step,
                             thinking_budget_zero=thinking_budget_zero, runtime=runtime)
    k_on = bool(runtime.get("k_presize_kv", RUNTIME_K_PRESIZE_KV))
    p_on = bool(runtime.get("p_pipelined_decode", RUNTIME_P_PIPELINED_DECODE))
    t_on = p_on and bool(runtime.get("t_true_lookahead", RUNTIME_T_TRUE_LOOKAHEAD))
    w_on = bool(runtime.get("w_wired_limit", RUNTIME_W_WIRED_LIMIT))

    prompt = mx.array([list(ids)])
    mx.reset_peak_memory()
    start = time.perf_counter()
    old_wired = None
    if w_on:
        from mlx_lm.utils import maybe_set_recommended_wired_limit
        old_wired = maybe_set_recommended_wired_limit()
    cache = model.make_cache()
    if k_on:
        _reserve_kv_capacity(model, cache, prompt.shape[1] + max_tokens)
    for i in range(0, prompt.shape[1] - 1, prefill_step):
        chunk = prompt[:, i: min(i + prefill_step, prompt.shape[1] - 1)]
        model(chunk, cache=cache)
        mx.eval([c.state for c in cache])
    logits = model(prompt[:, -1:], cache=cache)
    forced = forced_prefix(tokenizer) if thinking_budget_zero else []
    out: list[int] = []
    step_ms: list[float] = []
    first_at = None
    if t_on and max_tokens > len(forced):
        # Mechanism T: true lookahead (mlx-lm generate_step order). Entering iteration
        # i, ``y`` is the lazy argmax that yields output i, already submitted. Once
        # sampling has started, step i+1 is built from ``y`` itself (no host value) and
        # submitted with ``mx.async_eval`` *before* ``y.item()``, so Python graph
        # construction and Metal encode of step i+1 overlap the GPU tail of step i.
        # Host-known inputs (the forced thinking-budget prefix) and the first sampled
        # token keep the P order: read/append first, then build, so ``first_at`` is
        # unchanged. No step is built past output ``max_tokens - 1``; greedy argmax is
        # computed on the device either way, so tokens equal the P loop's.
        y = mx.argmax(logits[0, -1])
        mx.async_eval(y)
        for i in range(max_tokens):
            t0 = time.perf_counter()
            if i < len(forced) or first_at is None:
                token = forced[i] if i < len(forced) else int(y.item())
                out.append(token)
                if first_at is None:
                    first_at = time.perf_counter()
                if i + 1 == max_tokens:
                    break
                logits = model(mx.array([[token]]), cache=cache)
                y = mx.argmax(logits[0, -1])
                mx.async_eval(y)
            else:
                nxt = None
                if i + 1 < max_tokens:
                    logits = model(y.reshape(1, 1), cache=cache)
                    nxt = mx.argmax(logits[0, -1])
                    mx.async_eval(nxt)
                out.append(int(y.item()))
                if nxt is None:
                    break
                y = nxt
            step_ms.append(1000.0 * (time.perf_counter() - t0))
    elif p_on and max_tokens > len(forced):
        # Mechanism P: one token of lookahead (mlx-lm generate_step). Steady state
        # invariant: entering each iteration, ``logits`` (position of the next sampled
        # token) and ``tok_arr`` (its lazy argmax) are already submitted with
        # ``mx.async_eval``; the host's ``.item()`` on ``tok_arr`` overlaps the build
        # and submission of the following step.
        tok_arr = mx.argmax(logits[0, -1])
        mx.async_eval(logits, tok_arr)
        while len(out) < max_tokens:
            t0 = time.perf_counter()
            if len(out) < len(forced):
                token = forced[len(out)]
            else:
                token = int(tok_arr.item())
                tok_arr = None
            out.append(token)
            if first_at is None:
                first_at = time.perf_counter()
            if len(out) == max_tokens:
                break
            logits = model(mx.array([[token]]), cache=cache)
            tok_arr = mx.argmax(logits[0, -1])
            mx.async_eval(logits, tok_arr)
            step_ms.append(1000.0 * (time.perf_counter() - t0))
    else:
        while len(out) < max_tokens:
            t0 = time.perf_counter()
            if len(out) < len(forced):
                token = forced[len(out)]
            else:
                token = int(mx.argmax(logits[0, -1]).item())
            out.append(token)
            if first_at is None:
                first_at = time.perf_counter()
            if len(out) == max_tokens:
                break
            logits = model(mx.array([[token]]), cache=cache)
            mx.eval(logits)
            step_ms.append(1000.0 * (time.perf_counter() - t0))
    end = time.perf_counter()
    if w_on and old_wired is not None:
        mx.set_wired_limit(old_wired)
    return Generation(prompt_tokens=prompt.shape[1], tokens=out,
                      text=tokenizer.decode(out[len(forced):]),
                      ttft_s=(first_at or end) - start, decode_s=end - (first_at or end),
                      peak_memory_gb=mx.get_peak_memory() / 2**30, forced=len(forced), step_ms=step_ms)


def _tap_rows(hidden_states, start: int = 0):
    """The draft's raw context rows ``[1, n, T*H]`` from one forward's captures (oMLX
    ``_concat_captured``), from row ``start`` on."""
    import mlx.core as mx

    rows = mx.concatenate(list(hidden_states), axis=-1)
    return rows[:, start:] if start else rows


def _verify_forward(model, cache, verify_in, taps, runtime: dict):
    """One MTP verify forward over ``[anchor, d_1..d_k]`` with the draft taps: the exact
    envelope (unit 3, ``RUNTIME_MTP_EXACT``), else unit 2's R1 envelope unless
    ``runtime["mtp_envelope"]`` is False."""
    envelope = bool(runtime.get("mtp_envelope", RUNTIME_MTP_ENVELOPE))
    exact = bool(runtime.get("mtp_exact", RUNTIME_MTP_EXACT))
    mode = "exact" if (envelope and exact) else envelope
    return model(verify_in, cache=cache, capture_layer_ids=taps, verify=mode)


def _generate_mtp(model, tokenizer, ids: Sequence[int], max_tokens: int, *, prefill_step: int,
                  thinking_budget_zero: bool, runtime: dict) -> Generation:
    """Greedy generation with the DSpark draft and a batched verify (``RUNTIME_MTP``).

    VERDICT candidate (TASK native-mtp-port-a, unit 1; default OFF): same prefill chunks,
    timing contract, forced thinking-budget prefix and ``max_tokens`` as ``generate``.

    * Prefill: the chunks that reach the newest ``window - 1`` prompt positions are
      called with the draft's tap capture (visits 5/23/41 + final norm); the taps of
      those rows are evaluated with the cache states and queued as draft context.
      Same arithmetic as the MTP-off prefill (captures only add outputs).
    * Forced prefix: the host-known tokens run as single-token steps (the MTP-off
      decode path, taps captured), so the first sampled token equals MTP-off's.
    * Cycle (anchor = newest committed token, not yet forwarded): the draft proposes a
      block of ``depth`` tokens from its context; one target forward over
      ``[anchor, d_1..d_k]`` (k = min(depth, remaining - 1)) gives the target's argmax
      ``t_0..t_k`` at each row; accept the longest prefix with ``d_{j+1} == t_j``
      (``a`` tokens) plus the bonus ``t_a``. Rollback: every visit's KV is trimmed by
      ``k - a`` and the 4 short-conv states are re-cut from the verify windows at
      ``a + 1`` kept rows (``Model.mtp_partial_rollback``; the attention-residual
      blocks and loop messages are per-forward, nothing to roll back). The kept
      rows' taps become draft context; ``t_a`` is the next anchor.
    * The last token, when only one is left, is a plain single-token step.

    Unit 2 (TASK native-mtp-verify-envelope-a): the verify takes the L-row envelope
    (``_verify_forward``, R1), the draft stops at the k proposals verified (R2), depth 2 --
    MTP-on FASTER in every pair, but the default-ON flip was REJECTED by full judge trial 22
    (3 garbled post-EOS continuations at e1k/o8192; numbers at ``RUNTIME_MTP``); default OFF.

    Unit-1 measurement 2026-11-24 (M5 Ultra, depth 7, paired AB BA AB BA AB, one process): MTP-on was
    SLOWER in every pair -- e1k TPOT/256 17.70 -> 20.38 ms (-15.15% median gain), e100k
    TPOT/128 22.39 -> 27.24 ms (-21.54%), e1k TTFT/64 +0.004% (neutral). Acceptance 0.98 /
    1.26 drafts per cycle (1.98 / 2.26 tokens). The cycle costs 40.4 / 59.7 ms, of which
    the L = 8 verify forward's ``mx.async_eval`` encode is 32.3 / 50.1 ms vs 15.1 / 19.7 ms
    for a single-token step: the verify takes the generic compiled ``_pre``/``_post`` +
    ``_masked_attention`` path, not the ``length == 1`` decode envelopes and primitive cuts
    (Rung A, PC). The draft adds ~3.4 ms (1.1 ms encode). Not identical to MTP-off: the
    target disagrees with itself at width >= 2 with no draft in the loop (teacher-forced
    probe, e1k 5-7/253 rows, all top-2 swaps at gaps <= 0.58), and MTP-on diverges at such
    near-ties (e1k pos 29, p4096 pos 77). Draft bit-equal to oMLX 0.8.2's stock drafter.
    Unit 2: a length-L (L <= 8) decode envelope for the verify, then pipelining.
    """
    import mlx.core as mx

    draft = getattr(model, "_et_mtp_draft", None)
    if draft is None:
        raise RuntimeError("RUNTIME_MTP needs the DSpark draft: native.attach_draft(model, model_dir)")
    depth = max(1, min(int(runtime.get("mtp_depth", RUNTIME_MTP_DEPTH)), draft.depth))
    k_on = bool(runtime.get("k_presize_kv", RUNTIME_K_PRESIZE_KV))
    taps = list(draft.target_layer_ids)
    # Evidence only (identity harness): record the target's top-2 per emitted verify
    # row. Extra reads of the logits; the argmax that decides tokens is unchanged.
    trace = bool(runtime.get("mtp_trace", False))
    pc = time.perf_counter

    prompt = mx.array([list(ids)])
    n_prompt = prompt.shape[1]
    mx.reset_peak_memory()
    start = pc()
    cache = model.make_cache()
    if k_on:
        _reserve_kv_capacity(model, cache, n_prompt + max_tokens)
    keep_from = max(0, n_prompt - draft.ring_slots)
    dstate = draft.new_state(start=keep_from)
    for i in range(0, n_prompt - 1, prefill_step):
        j = min(i + prefill_step, n_prompt - 1)
        chunk = prompt[:, i:j]
        if j > keep_from:
            res = model(chunk, cache=cache, capture_layer_ids=taps)
            rows = _tap_rows(res.hidden_states, max(0, keep_from - i))
            mx.eval([c.state for c in cache] + [rows])
            draft.queue(dstate, rows)
        else:
            model(chunk, cache=cache)
            mx.eval([c.state for c in cache])
    res = model(prompt[:, -1:], cache=cache, capture_layer_ids=taps)
    draft.queue(dstate, _tap_rows(res.hidden_states))
    y = mx.argmax(res.logits[0, -1])
    mx.async_eval(y)
    forced = forced_prefix(tokenizer) if thinking_budget_zero else []
    out: list[int] = []
    step_ms: list[float] = []
    first_at = None
    cycles: list[dict] = []
    # Phase 1: forced prefix and the first sampled token (single-token steps).
    while len(out) < max_tokens:
        t0 = pc()
        token = forced[len(out)] if len(out) < len(forced) else int(y.item())
        out.append(token)
        if first_at is None:
            first_at = pc()
        if len(out) == max_tokens or len(out) > len(forced):
            break
        res = model(mx.array([[token]]), cache=cache, capture_layer_ids=taps)
        draft.queue(dstate, _tap_rows(res.hidden_states))
        y = mx.argmax(res.logits[0, -1])
        mx.async_eval(y)
        step_ms.append(1000.0 * (pc() - t0))
    # Phase 2: draft + verify cycles anchored on the newest committed token.
    anchor = out[-1]
    while len(out) < max_tokens:
        t0 = pc()
        k = min(depth, max_tokens - len(out) - 1)
        if k <= 0:
            logits = model(mx.array([[anchor]]), cache=cache)
            out.append(int(mx.argmax(logits[0, -1]).item()))
            step_ms.append(1000.0 * (pc() - t0))
            break
        anchor_arr = mx.array([anchor], dtype=mx.int32)
        props = draft.propose(dstate, anchor_arr, steps=k).astype(mx.int32)
        # Submit the draft block first: the GPU drafts while the host builds and
        # encodes the verify forward (same graph, so tokens are unchanged).
        mx.async_eval(props)
        verify_in = mx.concatenate([anchor_arr, props])[None]
        res = _verify_forward(model, cache, verify_in, taps, runtime)
        # TASK native-verify-lmhead-screen-a: the exact verify may decide its argmax itself
        # (``model_impl.RUNTIME_V_ARGMAX_PAR`` / ``RUNTIME_V_HEAD_SCREEN``); -1 = the screen's
        # certificate failed and the full pass (``res.argmax_full``) decides.
        target = getattr(res, "argmax", None)
        if target is None:
            target = mx.argmax(res.logits[0], axis=-1)
        rows = _tap_rows(res.hidden_states)
        top2 = None
        if trace:
            top2_i = mx.argpartition(-res.logits[0], kth=1, axis=-1)[:, :2]
            top2 = (top2_i, mx.take_along_axis(res.logits[0], top2_i, axis=-1))
        t1 = pc()
        mx.async_eval(target, props, rows, *(top2 or ()))
        t2 = pc()
        tl = target.tolist()
        pl = props.tolist()
        fell_back = any(t < 0 for t in tl)
        if fell_back:
            full = getattr(res, "argmax_full", None)
            tl = (full if full is not None else mx.argmax(res.logits[0], axis=-1)).tolist()
        t3 = pc()
        a = 0
        while a < k and pl[a] == tl[a]:
            a += 1
        emit = pl[:a] + [tl[a]]
        if trace:
            cycles_top2 = list(zip(top2[0].tolist(), top2[1].tolist()))
            trace_rows = [{"pos": len(out) + j, "top2": [[int(i), float(v)] for i, v in
                                                          sorted(zip(*cycles_top2[j]), key=lambda t: -t[1])]}
                          for j in range(a + 1)]
        out.extend(emit[: max_tokens - len(out)])
        if not model.mtp_partial_rollback(cache, a, k):
            raise RuntimeError("MTP verify rollback found no conv windows")
        draft.queue(dstate, rows[:, : a + 1])
        anchor = tl[a]
        t4 = pc()
        step_ms.append(1000.0 * (t4 - t0))
        cycles.append({"k": k, "a": a, "build_ms": 1000.0 * (t1 - t0), "encode_ms": 1000.0 * (t2 - t1),
                       "wait_ms": 1000.0 * (t3 - t2), "host_ms": 1000.0 * (t4 - t3)})
        if fell_back:
            cycles[-1]["screen_fallback"] = True
        if trace:
            cycles[-1]["rows"] = trace_rows
    end = pc()
    acc = [c["a"] for c in cycles]
    stats = {"depth": depth, "cycles": len(cycles),
             "mean_accepted": (sum(acc) / len(acc)) if acc else None,
             "tokens_per_cycle": (sum(a + 1 for a in acc) / len(acc)) if acc else None,
             "accept_hist": {str(v): acc.count(v) for v in sorted(set(acc))},
             "screen_fallbacks": sum(1 for c in cycles if c.get("screen_fallback")),
             "cycle_log": cycles}
    return Generation(prompt_tokens=n_prompt, tokens=out,
                      text=tokenizer.decode(out[len(forced):]),
                      ttft_s=(first_at or end) - start, decode_s=end - (first_at or end),
                      peak_memory_gb=mx.get_peak_memory() / 2**30, forced=len(forced), step_ms=step_ms,
                      mtp=stats)


def suite_messages() -> Iterable[tuple[dict, list[dict]]]:
    """The frozen gate suite as chat messages (same envelope as ``gate.build_messages``)."""
    from . import contracts

    for prompt in contracts.build_prompts():
        yield prompt, [{"role": "system", "content": contracts.SYSTEM_MESSAGE},
                       {"role": "user", "content": contracts.USER_INSTRUCTION + str(prompt["text"])}]


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="In-tree Inkling-2 generation (default runtime)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--only", nargs="*", help="prompt ids (default: whole frozen suite)")
    ap.add_argument("--tokenize-only", action="store_true", help="check prompt token counts; no model load")
    a = ap.parse_args(argv)
    results = []
    if a.tokenize_only:
        from mlx_lm import utils as lu

        tokenizer = lu.load_tokenizer(Path(a.model_dir))
        for prompt, messages in suite_messages():
            ids = prompt_ids(tokenizer, messages)
            results.append({"id": prompt["id"], "declared": int(prompt["tokens"]), "native": len(ids),
                            "match": len(ids) == int(prompt["tokens"]), "tail": tokenizer.decode(ids[-6:])})
    else:
        model, tokenizer, _ = load(a.model_dir)
        for prompt, messages in suite_messages():
            if a.only and prompt["id"] not in a.only:
                continue
            ids = prompt_ids(tokenizer, messages)
            g = generate(model, tokenizer, ids, a.max_tokens)
            results.append({"id": prompt["id"], "declared": int(prompt["tokens"]), "prompt_tokens": g.prompt_tokens,
                            "tokens": g.tokens, "text": g.text, "ttft_s": round(g.ttft_s, 3),
                            "tpot_ms": round(g.tpot_ms, 3), "peak_memory_gb": round(g.peak_memory_gb, 2)})
            print(json.dumps({k: v for k, v in results[-1].items() if k not in ("tokens", "text")}), flush=True)
    Path(a.out).write_text(json.dumps({"engine": "enginetailor-native (vendored oMLX 0.8.2 text engine, MTP off)",
                                       "model_dir": a.model_dir, "results": results}, ensure_ascii=False, indent=1))
    print(json.dumps([{k: r[k] for k in ("id", "declared", "native", "match", "tail") if k in r} for r in results],
                     ensure_ascii=False) if a.tokenize_only else f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
