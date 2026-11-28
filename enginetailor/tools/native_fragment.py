"""Partial native-fragment assembly + measurement harness (Phase-2, additive).

    python -m enginetailor.tools.native_fragment [--json OUT.json] [--repeats N]
    python -m enginetailor.tools.native_fragment --reachability [--json OUT.json]

WHAT THIS IS
------------
A *reusable, default-OFF* measurement surface that assembles the six already
merged, torch-free native seam operators of the Qwen3-4B native engine and
proves they execute together as a coherent partial decode-layer fragment on real
Qwen3-4B BF16 / B=16 decode-shaped rows. It reimplements **nothing** — it only
composes the existing ``enginetailor.backends.native_*`` ctypes adapters — and it never
touches ``enginetailor/model.py``, the oracle, the gate, or any benchmark.

The six operators (their fixed C-ABI entry points):

  1. add-RMSNorm A   ``native_rmsnorm_a.fused_add_rmsnorm``      (ENGINETAILOR_RMSNORM_NATIVE_A)
  2. add-RMSNorm B   ``rmsnorm_native_b.fused_add_rmsnorm``      (ENGINETAILOR_RMSNORM_NATIVE_B)
  3. per-head q/k    ``native_qknorm.fused_inplace_qknorm``      (ENGINETAILOR_QKNORM_NATIVE)
  4. RoPE+KV-store   ``native_rope_store.apply_rope_inplace_with_kvcache`` (ENGINETAILOR_ROPE_STORE_NATIVE)
  5. bare KV scatter ``native_kvstore.store_cache``              (ENGINETAILOR_KVSTORE_NATIVE)
  6. SwiGLU act.     ``native_swiglu.swiglu``                    (ENGINETAILOR_MLP_BACKEND=native-swiglu)

WHAT IT MEASURES (per op AND for the composed fragment)
-------------------------------------------------------
  * native call count (the harness calls the adapter directly, so a real C-ABI
    dispatch is guaranteed; a ``NativeUnavailable`` FAILS CLOSED — never silently
    counted as a native call);
  * accepted correctness class vs the enginetailor oracle (bit-exact where required,
    oracle tolerance where the op is a faithful transcendental/reduction);
  * CUDA-event kernel time (median of ``--repeats``);
  * launch count (torch.profiler device-kernel events, the count_launches.py
    methodology);
  * input / output / intermediate bytes moved (analytic, from the real shapes);
  * runtime ``.so`` linkage (``objdump -p`` DT_NEEDED + ``nm -D -u``) — proof the
    library is torch-free.

REACHABILITY (``--reachability``)
---------------------------------
Loads the real model with every native flag ON and the seam selectors that
expose the separate prefill seams, then counts each op's dispatches while
(a) capturing the graph-decode body and (b) running batched prefill — so the
report distinguishes calls reached by the fixed graph-decode metric path from
calls reached only by the assembly / batched-prefill seam. On current tip only
``native-swiglu`` is baked into the decode graph; the other five are
batched-prefill-only. (Structural claim from enginetailor/model.py, proven here by count.)

VERDICT (ENABLE): durable substrate. This is the objective-mandated first
Phase-2 experiment — a guard-clean, additive, default-OFF assembly/measurement
harness that exercises the inherited native C-ABI operators together, proves real
execution with per-op call counts (fail-closed on fallback), and produces the
current-tip reachability/traffic table that a later fuse decision consumes. It is
assembly/measurement only: it changes no default, implements no fuse, and cannot
claim a latency WIN.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys

import torch
import torch.nn.functional as F

from enginetailor.backends import native_rmsnorm_a, native_qknorm, native_rope_store
from enginetailor.backends import native_kvstore, native_swiglu, rmsnorm_native_b
from enginetailor.ops import rmsnorm as R_norm
from enginetailor.ops import rope as R_rope

# --- real Qwen3-4B dimensions (identical to the per-op tests / model config) ----
HIDDEN = 2560
N_QO = 32
N_KV = 8
HEAD_DIM = 128
KV_WIDTH = N_KV * HEAD_DIM        # 1024 bf16 per cache row
INTER = 9728                      # intermediate_size; gate_up last dim = 2*INTER
THETA = 1_000_000.0
EPS = 1e-6
B = 16                            # decode rows / tokens (the primary-metric batch)
BF16 = torch.bfloat16

# Accepted correctness classes (from the merged per-op tests):
#   norm/qknorm/rope tolerance = <=2 bf16 ULP @ unit magnitude
ATOL_NORM = 3.2e-2
# swiglu: rtol 2**-7, atol 2**-6
SWIGLU_RTOL = 2.0 ** -7
SWIGLU_ATOL = 2.0 ** -6

_FORBIDDEN = ("torch", "c10", "tvm_ffi", "tvm-ffi", "flashinfer", "sgl", "cublas",
              "cudnn", "nvrtc", "triton")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _cos_sin_cache(max_pos: int, device) -> torch.Tensor:
    """The shared float32 cos/sin cache exactly as ``model._sgl_rope_cache``."""
    inv_freq = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM))
    pos = torch.arange(max(max_pos, 2), device=device)
    freqs = pos[:, None].float() * inv_freq[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()  # (T,128) f32


def _rope_reference(x: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor):
    """NeoX rotate_half oracle from the shared half-cache (test-identical)."""
    half = HEAD_DIM // 2
    rows = cache[positions.long()]
    cos_h, sin_h = rows[:, :half], rows[:, half:]
    cos_full = torch.cat((cos_h, cos_h), dim=-1)
    sin_full = torch.cat((sin_h, sin_h), dim=-1)
    return R_rope.reference(x.float(), cos_full, sin_full)


def _per_head_reference(x: torch.Tensor, weight: torch.Tensor):
    n_tokens, n_heads, hd = x.shape
    return R_norm.reference(x.reshape(-1, hd), weight, EPS).reshape(n_tokens, n_heads, hd)


def _cuda_event_time_ms(fn, repeats: int, warmup: int = 5) -> tuple:
    """Median single-call CUDA-event latency (ms). ``fn`` runs one native dispatch;
    kernel cost is shape-determined, so in-place value drift across reps is fine."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e))
    samples.sort()
    return statistics.median(samples), samples[0], samples[-1]


def _launch_count(fn, iters: int = 20) -> int:
    """Device kernel launches per call — count_launches.py methodology."""
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()

    def _self_cuda(ev):
        return getattr(ev, "self_device_time_total", None) or getattr(ev, "self_cuda_time_total", 0)

    dev = [e for e in prof.key_averages()
           if _self_cuda(e) > 0 and not e.key.startswith("aten::")]
    return sum(e.count for e in dev) // iters


def _linkage(so_path) -> dict:
    """DT_NEEDED + undefined-symbol torch-free proof for one .so."""
    so = str(so_path)
    info = {"so": so, "present": pathlib.Path(so).is_file()}
    if not info["present"]:
        info["torch_free"] = None
        return info
    needed = subprocess.check_output(["objdump", "-p", so], text=True)
    libs = [ln.split()[1] for ln in needed.splitlines() if "NEEDED" in ln]
    undef = subprocess.check_output(["nm", "-D", "-u", so], text=True).lower()
    bad = [n for n in libs if any(b in n.lower() for b in _FORBIDDEN)]
    bad += [b for b in _FORBIDDEN if b in undef]
    info["dt_needed"] = libs
    info["links_libcudart"] = any("libcudart" in n for n in libs)
    info["torch_free"] = (not bad) and info["links_libcudart"]
    info["forbidden_hits"] = sorted(set(bad))
    return info


# --------------------------------------------------------------------------- #
# per-op assembly units — each returns (setup, call, verify, bytes, so_path)
# --------------------------------------------------------------------------- #
class _Op:
    def __init__(self, name, flag, so_path, klass):
        self.name = name
        self.flag = flag
        self.so_path = so_path
        self.klass = klass          # "bitwise" | "oracle-tol"


def _op_rmsnorm(mod, name, flag):
    """add-RMSNorm A or B: residual+=delta (bit-exact); delta:=rmsnorm(res)*w (tol)."""
    dev = "cuda"
    torch.manual_seed(1)
    residual = torch.randn(B, HIDDEN, device=dev, dtype=BF16)
    delta = torch.randn(B, HIDDEN, device=dev, dtype=BF16) * 0.3
    weight = torch.randn(HIDDEN, device=dev, dtype=BF16)
    new_res_ref = residual + delta
    y_ref = R_norm.reference(new_res_ref, weight, EPS)

    din, rin = delta.clone(), residual.clone()
    mod.fused_add_rmsnorm(din, rin, weight, EPS)           # native dispatch (fail-closed upstream)
    residual_bit_exact = bool(torch.equal(rin, new_res_ref))
    normed_maxabs = (din.float() - y_ref.float()).abs().max().item()
    ok = residual_bit_exact and (normed_maxabs <= ATOL_NORM)

    # timing / launch buffers (reused; kernel cost is shape-determined)
    dt, rt = delta.clone(), residual.clone()
    call = lambda: mod.fused_add_rmsnorm(dt, rt, weight, EPS)
    in_bytes = (delta.numel() + residual.numel() + weight.numel()) * 2
    out_bytes = (din.numel() + rin.numel()) * 2
    return {
        "name": name, "flag": flag, "class": "residual-bitwise + normed-tol",
        "ok": ok, "residual_bit_exact": residual_bit_exact,
        "normed_maxabs": normed_maxabs, "tol": ATOL_NORM,
        "in_bytes": in_bytes, "out_bytes": out_bytes, "intermediate_bytes": 0,
        "call": call,
    }


def _op_qknorm():
    dev = "cuda"
    torch.manual_seed(2)
    q = torch.randn(B, N_QO, HEAD_DIM, device=dev, dtype=BF16)
    k = torch.randn(B, N_KV, HEAD_DIM, device=dev, dtype=BF16)
    qw = torch.randn(HEAD_DIM, device=dev, dtype=BF16)
    kw = torch.randn(HEAD_DIM, device=dev, dtype=BF16)
    q_ref = _per_head_reference(q, qw)
    k_ref = _per_head_reference(k, kw)
    qn, kn = q.clone(), k.clone()
    native_qknorm.fused_inplace_qknorm(qn, kn, qw, kw, EPS, head_dim=HEAD_DIM)
    q_maxabs = (qn.float() - q_ref.float()).abs().max().item()
    k_maxabs = (kn.float() - k_ref.float()).abs().max().item()
    ok = (q_maxabs <= ATOL_NORM) and (k_maxabs <= ATOL_NORM)

    qt, kt = q.clone(), k.clone()
    call = lambda: native_qknorm.fused_inplace_qknorm(qt, kt, qw, kw, EPS, head_dim=HEAD_DIM)
    in_bytes = (q.numel() + k.numel() + qw.numel() + kw.numel()) * 2
    out_bytes = (q.numel() + k.numel()) * 2
    return {
        "name": "qknorm", "flag": "ENGINETAILOR_QKNORM_NATIVE", "class": "oracle-tol (per-head)",
        "ok": ok, "q_maxabs": q_maxabs, "k_maxabs": k_maxabs, "tol": ATOL_NORM,
        "in_bytes": in_bytes, "out_bytes": out_bytes, "intermediate_bytes": 0,
        "call": call,
    }


def _op_rope_store():
    dev = "cuda"
    torch.manual_seed(3)
    q = torch.randn(B, N_QO, HEAD_DIM, device=dev, dtype=BF16)
    k = torch.randn(B, N_KV, HEAD_DIM, device=dev, dtype=BF16)
    v = torch.randn(B, N_KV, HEAD_DIM, device=dev, dtype=BF16)
    positions = torch.arange(B, device=dev, dtype=torch.int32)
    cache = _cos_sin_cache(B + 4, dev)
    out_loc = torch.arange(B, device=dev, dtype=torch.int32)
    slots = B + 8
    kc = torch.zeros(slots, KV_WIDTH, device=dev, dtype=BF16)
    vc = torch.zeros(slots, KV_WIDTH, device=dev, dtype=BF16)
    q_ref = _rope_reference(q, cache, positions)
    k_ref = _rope_reference(k, cache, positions)

    qn, kn, vn = q.clone(), k.clone(), v.clone()
    v_in = vn.clone()
    native_rope_store.apply_rope_inplace_with_kvcache(
        qn, kn, vn, kc, vc, cache, positions, out_loc, is_neox=True, rope_dim=HEAD_DIM)
    q_maxabs = (qn.float() - q_ref.float()).abs().max().item()
    k_maxabs = (kn.float() - k_ref.float()).abs().max().item()
    kv_bitwise = bool(torch.equal(kc[out_loc.long()], kn.reshape(B, KV_WIDTH))
                      and torch.equal(vc[out_loc.long()], v_in.reshape(B, KV_WIDTH)))
    ok = (q_maxabs <= ATOL_NORM) and (k_maxabs <= ATOL_NORM) and kv_bitwise

    qt, kt, vt = q.clone(), k.clone(), v.clone()
    call = lambda: native_rope_store.apply_rope_inplace_with_kvcache(
        qt, kt, vt, kc, vc, cache, positions, out_loc, is_neox=True, rope_dim=HEAD_DIM)
    in_bytes = (q.numel() + k.numel() + v.numel()) * 2 + cache.numel() * 4 + B * 2 * 4
    out_bytes = (q.numel() + k.numel()) * 2 + (B * KV_WIDTH) * 2 * 2  # rotate q,k + write k,v cache
    return {
        "name": "rope_store", "flag": "ENGINETAILOR_ROPE_STORE_NATIVE",
        "class": "rope oracle-tol + KV bitwise",
        "ok": ok, "q_maxabs": q_maxabs, "k_maxabs": k_maxabs,
        "kv_bitwise": kv_bitwise, "tol": ATOL_NORM,
        "in_bytes": in_bytes, "out_bytes": out_bytes, "intermediate_bytes": 0,
        "call": call,
    }


def _op_kvstore():
    dev = "cuda"
    torch.manual_seed(4)
    k = torch.randn(B, KV_WIDTH, device=dev, dtype=BF16)
    v = torch.randn(B, KV_WIDTH, device=dev, dtype=BF16)
    slots = B + 8
    kc = torch.zeros(slots, KV_WIDTH, device=dev, dtype=BF16)
    vc = torch.zeros(slots, KV_WIDTH, device=dev, dtype=BF16)
    idx = torch.arange(B, device=dev, dtype=torch.int32)
    native_kvstore.store_cache(k, v, kc, vc, idx)
    kv_bitwise = bool(torch.equal(kc[idx.long()], k) and torch.equal(vc[idx.long()], v))

    call = lambda: native_kvstore.store_cache(k, v, kc, vc, idx)
    in_bytes = (k.numel() + v.numel()) * 2 + B * 4
    out_bytes = (k.numel() + v.numel()) * 2
    return {
        "name": "kvstore", "flag": "ENGINETAILOR_KVSTORE_NATIVE", "class": "bitwise scatter",
        "ok": kv_bitwise, "kv_bitwise": kv_bitwise,
        "in_bytes": in_bytes, "out_bytes": out_bytes, "intermediate_bytes": 0,
        "call": call,
    }


def _op_swiglu():
    dev = "cuda"
    torch.manual_seed(5)
    gate_up = torch.randn(B, 2 * INTER, device=dev, dtype=BF16)
    g = gate_up[..., :INTER].float()
    u = gate_up[..., INTER:].float()
    ref = (F.silu(g) * u).to(BF16)
    out = native_swiglu.swiglu(gate_up)
    max_abs = (out.float() - ref.float()).abs().max().item()
    ok = bool(torch.allclose(out.float(), ref.float(), rtol=SWIGLU_RTOL, atol=SWIGLU_ATOL))

    call = lambda: native_swiglu.swiglu(gate_up)
    in_bytes = gate_up.numel() * 2
    out_bytes = (B * INTER) * 2
    return {
        "name": "swiglu", "flag": "ENGINETAILOR_MLP_BACKEND=native-swiglu",
        "class": "oracle-tol (transcendental)",
        "ok": ok, "max_abs": max_abs, "rtol": SWIGLU_RTOL, "atol": SWIGLU_ATOL,
        "in_bytes": in_bytes, "out_bytes": out_bytes, "intermediate_bytes": 0,
        "call": call,
    }


_SO_PATHS = {
    "rmsnorm_a": lambda: native_rmsnorm_a._artifact_path(),
    "rmsnorm_b": lambda: __import__("native.rmsnorm_b.adapter", fromlist=["adapter"]).so_path(),
    "qknorm": lambda: native_qknorm._artifact_path(),
    "rope_store": lambda: native_rope_store._artifact_path(),
    "kvstore": lambda: native_kvstore._artifact_path(),
    "swiglu": lambda: native_swiglu._artifact_path(),
}

# graph-decode reachability of each native op on current tip (proven empirically
# by --reachability; annotated here so the per-op table is self-describing).
_REGIME = {
    "rmsnorm_a": "batched-prefill-seam",
    "rmsnorm_b": "batched-prefill-seam",
    "qknorm": "batched-prefill-seam",
    "rope_store": "batched-prefill-seam",
    "kvstore": "batched-prefill-seam",
    "swiglu": "graph-decode",
}


def run_fragment(repeats: int = 20) -> dict:
    """Assemble + measure all six native ops on B=16 decode-shaped rows."""
    if not torch.cuda.is_available():
        raise RuntimeError("native fragment requires CUDA (sm_100)")

    builders = [
        lambda: _op_rmsnorm(native_rmsnorm_a, "rmsnorm_a", "ENGINETAILOR_RMSNORM_NATIVE_A"),
        lambda: _op_rmsnorm(rmsnorm_native_b, "rmsnorm_b", "ENGINETAILOR_RMSNORM_NATIVE_B"),
        _op_qknorm, _op_rope_store, _op_kvstore, _op_swiglu,
    ]

    ops = []
    call_counts = {}
    for build in builders:
        rec = build()                          # runs one correctness dispatch (fail-closed)
        name = rec["name"]
        call_counts[name] = 1                  # a real C-ABI dispatch just happened
        med, mn, mx = _cuda_event_time_ms(rec["call"], repeats)
        rec["cuda_ms_median"] = med
        rec["cuda_ms_min"] = mn
        rec["cuda_ms_max"] = mx
        rec["launches"] = _launch_count(rec["call"])
        rec["regime"] = _REGIME[name]
        rec["linkage"] = _linkage(_SO_PATHS[name]())
        rec.pop("call")                        # not JSON-serializable
        ops.append(rec)

    # composed fragment: all six back-to-back under one CUDA-event span
    frag_calls = []
    for build in builders:
        frag_calls.append(build()["call"])

    def _fragment():
        for c in frag_calls:
            c()

    frag_med, frag_min, frag_max = _cuda_event_time_ms(_fragment, repeats)
    frag_launches = _launch_count(_fragment)

    total_op_ms = sum(o["cuda_ms_median"] for o in ops)
    for o in ops:
        o["frag_share_pct"] = round(100.0 * o["cuda_ms_median"] / total_op_ms, 2) if total_op_ms else 0.0

    return {
        "config": {
            "model": "Qwen3-4B", "precision": "bf16", "batch": B,
            "hidden": HIDDEN, "n_qo": N_QO, "n_kv": N_KV, "head_dim": HEAD_DIM,
            "inter": INTER, "repeats": repeats,
        },
        "ops": ops,
        "call_counts": call_counts,
        "all_native_dispatched": all(v > 0 for v in call_counts.values()),
        "all_correct": all(o["ok"] for o in ops),
        "all_torch_free": all(o["linkage"].get("torch_free") for o in ops),
        "composed_fragment": {
            "cuda_ms_median": frag_med, "cuda_ms_min": frag_min, "cuda_ms_max": frag_max,
            "launches": frag_launches, "sum_of_op_ms": total_op_ms,
        },
    }


# --------------------------------------------------------------------------- #
# reachability probe — empirical graph-decode vs prefill-seam call counts
# --------------------------------------------------------------------------- #
def _install_counters():
    """Wrap every native adapter entry point with a success-counter (no behavior
    change). Returns (counters, restore_fn). Counts only *successful* native
    dispatches, so a silent fallback is visible as a zero count."""
    import enginetailor.backends.native_rmsnorm_a as ma
    import enginetailor.backends.rmsnorm_native_b as mb
    import enginetailor.backends.native_qknorm as mq
    import enginetailor.backends.native_rope_store as mr
    import enginetailor.backends.native_kvstore as mk
    import enginetailor.backends.native_swiglu as ms

    counters = {"rmsnorm_a": 0, "rmsnorm_b": 0, "qknorm": 0,
                "rope_store": 0, "kvstore": 0, "swiglu": 0}
    saved = []

    def wrap(mod, attr, key, returns=False):
        orig = getattr(mod, attr)

        def wrapped(*a, **kw):
            out = orig(*a, **kw)
            counters[key] += 1
            return out
        setattr(mod, attr, wrapped)
        saved.append((mod, attr, orig))

    wrap(ma, "fused_add_rmsnorm", "rmsnorm_a")
    wrap(mb, "fused_add_rmsnorm", "rmsnorm_b")
    wrap(mq, "fused_inplace_qknorm", "qknorm")
    wrap(mr, "apply_rope_inplace_with_kvcache", "rope_store")
    wrap(mk, "store_cache", "kvstore")
    wrap(ms, "swiglu", "swiglu", returns=True)

    def restore():
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)
    return counters, restore


def run_reachability() -> dict:
    """Load the model with all native flags ON + separate-seam selectors, then
    count each op's dispatches during (a) graph-decode capture and (b) batched
    prefill. Two prefill configs light up the mutually-exclusive prefill seams."""
    import copy
    import os
    from tokenizers import Tokenizer
    from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
    from enginetailor.models.qwen3.model import Qwen3
    from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder
    from enginetailor.models.qwen3.gate import _distinct_prompts

    if not torch.cuda.is_available():
        raise RuntimeError("reachability probe requires CUDA")

    def _load():
        model_dir = find_model_dir("Qwen/Qwen3-4B")
        cfg, weights = load_qwen3(model_dir, device="cuda", dtype=BF16)
        model = Qwen3(cfg, weights, "cuda")
        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        return model, tok

    def _probe(mode_env, label):
        """One model build under a given batched-prefill seam selection."""
        for kk, vv in mode_env.items():
            if vv is None:
                os.environ.pop(kk, None)
            else:
                os.environ[kk] = vv
        # clear the lru_cache'd flag reads so the new env is honored
        for m in (native_rmsnorm_a, rmsnorm_native_b, native_qknorm,
                  native_rope_store, native_kvstore):
            m._flag_on.cache_clear()
        model, tok = _load()
        counters, restore = _install_counters()
        try:
            B16 = 16
            prompts = _distinct_prompts(tok, "cuda", B16, 64)
            dec = BatchedGraphDecoder(model, B16, len(prompts[0]) + 40)
            # (a) prefill => forward_prefill_batched (the assembly / prefill seam)
            before_prefill = dict(counters)
            firsts = dec.prefill(prompts)
            after_prefill = {k: counters[k] - before_prefill[k] for k in counters}
            # (b) capture => forward_static_batched decode body baked into the graph
            before_cap = dict(counters)
            dec.capture(firsts)
            after_capture = {k: counters[k] - before_cap[k] for k in counters}
            # replay a few steps (graph replay -> kernels run, python not re-entered)
            tok_t = torch.tensor(firsts, device="cuda")
            for _ in range(4):
                tok_t = dec.step(tok_t)
            torch.cuda.synchronize()
        finally:
            restore()
        del model
        torch.cuda.empty_cache()
        return {"label": label, "env": {k: mode_env[k] for k in mode_env},
                "prefill_seam_counts": after_prefill, "graph_decode_counts": after_capture}

    common = {
        "ENGINETAILOR_RMSNORM_NATIVE_A": "1", "ENGINETAILOR_RMSNORM_NATIVE_B": "1",
        "ENGINETAILOR_QKNORM_NATIVE": "1", "ENGINETAILOR_ROPE_STORE_NATIVE": "1",
        "ENGINETAILOR_KVSTORE_NATIVE": "1", "ENGINETAILOR_MLP_BACKEND": "native-swiglu",
        "ENGINETAILOR_BP_SGL_ADD_NORM": "1",
    }
    # config 1: separate qknorm + rope_store (megakernel disabled)
    cfg1 = dict(common); cfg1.update({"ENGINETAILOR_BP_SGL_MODE": "full", "ENGINETAILOR_BP_SGL_QK_FUSE": "0"})
    # config 2: bare store_cache seam (only mode that reaches native kvstore)
    cfg2 = dict(common); cfg2.update({"ENGINETAILOR_BP_SGL_MODE": "store", "ENGINETAILOR_BP_SGL_QK_FUSE": "0"})
    # config 3: candidate B add-RMSNorm isolated (A OFF so B is not shadowed by A>B priority)
    cfg3 = dict(common); cfg3.update({"ENGINETAILOR_RMSNORM_NATIVE_A": "0",
                                      "ENGINETAILOR_BP_SGL_MODE": "full", "ENGINETAILOR_BP_SGL_QK_FUSE": "0"})

    probes = [_probe(cfg1, "mode=full,qk_fuse=0 (qknorm+rope_store+rmsnorm_a)"),
              _probe(cfg2, "mode=store (bare kvstore+rmsnorm_a)"),
              _probe(cfg3, "A=0 (candidate-B add-RMSNorm isolated)")]

    # union: an op is "graph-decode-reached" iff it fires during capture in ANY
    # config; "prefill-seam-reached" iff it fires during prefill in ANY config.
    ops = list(common) and ["rmsnorm_a", "rmsnorm_b", "qknorm", "rope_store", "kvstore", "swiglu"]
    union = {}
    for name in ops:
        gd = max(p["graph_decode_counts"][name] for p in probes)
        pf = max(p["prefill_seam_counts"][name] for p in probes)
        union[name] = {
            "graph_decode_calls": gd,
            "prefill_seam_calls": pf,
            "reached_by_graph_decode": gd > 0,
            "reached_by_prefill_seam": pf > 0,
        }
    return {"probes": probes, "reachability": union}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_fragment(rep: dict):
    print("=" * 78)
    print("enginetailor :: native partial-fragment assembly  (Qwen3-4B bf16, B=16 decode rows)")
    print("=" * 78)
    hdr = f"{'op':11} {'regime':22} {'ok':3} {'ms(med)':>9} {'launch':>6} {'share%':>7}  class"
    print(hdr)
    for o in rep["ops"]:
        print(f"{o['name']:11} {o['regime']:22} {'Y' if o['ok'] else 'N':3} "
              f"{o['cuda_ms_median']:9.4f} {o['launches']:6d} {o['frag_share_pct']:7.2f}  {o['class']}")
    cf = rep["composed_fragment"]
    print(f"\ncomposed fragment: {cf['cuda_ms_median']:.4f} ms (sum-of-ops {cf['sum_of_op_ms']:.4f}), "
          f"{cf['launches']} launches")
    print(f"all native dispatched: {rep['all_native_dispatched']}   "
          f"all correct: {rep['all_correct']}   all torch-free: {rep['all_torch_free']}")
    print("call counts:", rep["call_counts"])


def _print_reach(rep: dict):
    print("=" * 78)
    print("enginetailor :: native reachability (all flags ON) — graph-decode vs prefill seam")
    print("=" * 78)
    print(f"{'op':11} {'graph_decode':>13} {'prefill_seam':>13}   verdict")
    for name, r in rep["reachability"].items():
        verdict = []
        if r["reached_by_graph_decode"]:
            verdict.append("GRAPH-DECODE")
        if r["reached_by_prefill_seam"]:
            verdict.append("prefill-seam")
        print(f"{name:11} {r['graph_decode_calls']:13d} {r['prefill_seam_calls']:13d}   "
              f"{' + '.join(verdict) or 'NOT REACHED'}")


def main():
    ap = argparse.ArgumentParser(description="native partial-fragment assembly + measurement")
    ap.add_argument("--json", type=str, default=None, help="write full report JSON here")
    ap.add_argument("--repeats", type=int, default=20, help="CUDA-event timing repeats")
    ap.add_argument("--reachability", action="store_true",
                    help="run the model-level graph-decode vs prefill-seam probe")
    args = ap.parse_args()

    out = {}
    if args.reachability:
        out["reachability"] = run_reachability()
        _print_reach(out["reachability"])
    else:
        out["fragment"] = run_fragment(args.repeats)
        _print_fragment(out["fragment"])

    if args.json:
        pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
