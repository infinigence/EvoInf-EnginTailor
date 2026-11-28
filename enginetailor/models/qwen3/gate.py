"""THE acceptance gate — every judge, one command, ONE model load.

    python -m enginetailor.models.qwen3.gate [n_tokens] [--strict] [--negative-control]
    python -m enginetailor.models.qwen3.gate 128 --fp8-baseline-attr=_candidate_flag

Acceptance used to be a three-command ritual (bench_graph, run_qwen3, tour),
each paying the 1-3 min model load — a worker trying 10 candidates burned most
of its wall-clock on loading. This runs the same judges in-process:

  0. import sweep (free, before the load — a dead import fails in seconds,
     not 2 minutes into a GPU run)
  1. teacher-forced top-1 >= 98% vs the eager reference (the authority;
     --strict = bit-exact logits, only for algebraically-identical changes)
  2. probe: graph-greedy "capital of France" must contain "Paris"
  3. batched decode: B rows on one prompt must be identical to each other
  4. prefix cache: first tokens with vs without cache must be IDENTICAL
  1b-1d. B>=16 distinct-prompt + batched-prefill coverage (task
     qwen3-4b-sm100-gate-b64-coverage). The B=1 stage-1 and the B=4-identical
     stage-3 never touch `forward_prefill_batched` (uniform-length batched
     prefill) or the distinct-row `forward_static_batched` decode, so those
     default-on paths could regress silently. Three additive stages close it,
     each judged by per-row teacher-forced top-1 vs the SAME eager oracle and
     bar (>=98%) as stage 1, and each proving the identical-row fastpath did
     NOT engage (distinct == B rows):
       distinct-B16   : 16 distinct rows, in=64  out=32 decode
       distinct-B64   : 64 distinct rows, in=64  out=32 decode  (bucket path)
       batched-prefill-B16-T128 : 16 distinct rows, uniform T=128 batched
                        prefill, then 32 decode steps
  1e. qk-backend toggle: the B=64 distinct stage must PASS under BOTH
     ENGINETAILOR_QK_BACKEND=sgl-fused and =separate (the two decode qk paths), when the
     sgl-fused deps are present.
  5. timing: graph decode ms/tok, median of N repeats (each repeat is a fresh
     decoder: prefill+capture excluded, decode loop timed). The eager-vs-graph
     speedup narrative stays in bench_graph; the gate times the METRIC only.

PASS = every correctness stage (1, 1b-1e, probe, batched, prefix) green. Exit 0
iff PASS. Stage 5 is measurement, not a verdict. The op-level `report()` remains
only a fast filter; THIS is the acceptance authority (AGENTS.md "one law").

For a new FP8 implementation, ``--fp8-baseline-attr=_candidate_flag`` adds a
precision-matched implementation gate on batched-prefill-B16-T128. It compares
the candidate (attribute True) with the already-accepted FP8 path (attribute
False) under the SAME BF16-oracle teacher-forcing tokens. The candidate must be
>=99.8% identical to accepted FP8, remain >=97% vs BF16, and lose at most 0.5
percentage points vs accepted-FP8's BF16 agreement. In this explicit mode the
dual gate, rather than a single absolute 98% cut, is the batched-prefill
authority; all other BF16-oracle stages remain mandatory. This separates
implementation regression from quantization quality without letting two FP8
paths jointly drift away from the BF16 oracle.

--negative-control (the gate must convict, not just acquit): wraps the GRAPH
paths with deliberately broken variants — forward_static's key_pos shifted by
one (the causal mask hides the current token, the same off-by-one *class* as the
real is_causal bug this repo already caught once); forward_prefill_batched rolls
each row's KV to its neighbor (cross-row contamination); forward_static_batched
shifts each row's logits to its neighbor (wrong output-row mapping). The
reference oracle (model.forward) is untouched, so the teacher-forcing trajectory
stays honest. In this mode the run PASSES (exit 0) iff EVERY correctness stage
(1 + 1b-1d) correctly REJECTS its broken kernel. Run it after any change to the
gate itself.
"""

from __future__ import annotations

import statistics
import sys
import time

import torch

from enginetailor.models.qwen3.bench_graph import (
    AGREE_THRESHOLD,
    graph_teacher_forced,
    graph_teacher_forced_bit_exact,
    reference_trajectory,
)
from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.prefix_cache import PrefixCache, prefill
from enginetailor.models.qwen3.run import EOS_IDS, chat_prompt

TIMING_REPEATS = 5
PROBE_PROMPT = "What is the capital of France? /no_think"
PROBE_EXPECT = "Paris"
FP8_IMPL_THRESHOLD = 0.998
FP8_QUALITY_FLOOR = 0.97
FP8_QUALITY_MAX_DROP = 0.005


def _manifest(device):
    """Environment block — paste into RESULT.md so every number is
    reproducible-by-description."""
    lines = [
        f"python {sys.version.split()[0]}  torch {torch.__version__}"
        f"  cuda {torch.version.cuda}",
    ]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu {p.name}  {p.total_memory / 2**30:.0f} GiB  sm_{p.major}{p.minor}")
    return lines


def _broken_forward_static(model):
    """The negative control: key_pos+1 shifts the additive mask one row, so a
    query can no longer see its OWN token — same off-by-one class as the
    is_causal bug caught during development. Oracle (model.forward) untouched."""
    orig = model.forward_static

    def wrapped(input_id, idx, k_buf, v_buf, key_pos):
        return orig(input_id, idx, k_buf, v_buf, key_pos + 1)

    return wrapped


def _broken_forward_prefill_batched(model):
    """Negative control for the batched-prefill path: after the (correct)
    forward_prefill_batched writes each row's KV, roll the KV buffers one row so
    row b decodes on row b-1's prefix — a cross-row-contamination / wrong-scatter
    bug. Distinct-prompt rows then diverge from their per-row oracle. The oracle
    forward is untouched."""
    orig = model.forward_prefill_batched

    def wrapped(input_ids, k_bufs, v_bufs, attn=None):
        logits = orig(input_ids, k_bufs, v_bufs, attn=attn)
        for i in range(len(k_bufs)):
            k_bufs[i].copy_(torch.roll(k_bufs[i], 1, 0))
            v_bufs[i].copy_(torch.roll(v_bufs[i], 1, 0))
        return logits

    return wrapped


def _broken_forward_static_batched(model):
    """Negative control for the batched-decode path: shift each row's logits to
    its neighbor (row b gets row b-1's) — a wrong output-row-mapping bug. Distinct
    rows then disagree with their own reference. The oracle forward is untouched."""
    orig = model.forward_static_batched

    def wrapped(input_ids, idx, batch_idx, k_buf, v_buf, key_pos, **kw):
        return torch.roll(
            orig(input_ids, idx, batch_idx, k_buf, v_buf, key_pos, **kw), 1, 0)

    return wrapped


@torch.inference_mode()
def _probe(model, tok, device, max_new=20):
    ids = torch.tensor(tok.encode(chat_prompt(PROBE_PROMPT)).ids, device=device)
    dec = GraphDecoder(model, len(ids) + max_new + 8)
    nxt = dec.prefill(ids)
    dec.capture(nxt)
    out = [nxt]
    for _ in range(max_new - 1):
        if nxt in EOS_IDS:
            break
        nxt = dec.step(nxt)
        out.append(nxt)
    return tok.decode([t for t in out if t not in EOS_IDS]).strip()

@torch.inference_mode()
def _batched_rows_identical(model, n=24, B=4):
    from enginetailor.models.qwen3.bench_batch import batched
    prompt = torch.arange(10, 40, device=model.device)
    rows = batched(model, prompt, B, n, len(prompt) + n + 8)
    return all(r == rows[0] for r in rows)


@torch.inference_mode()
def _prefix_identical(model, tok, device):
    system = "You are a concise assistant. Answer in one short sentence. " * 6
    pre = tok.encode(system).ids
    reqs = [torch.tensor(pre + tok.encode(chat_prompt(s)).ids, device=device)
            for s in ["Capital of France? /no_think", "2+2? /no_think"]]
    ml = max(len(r) for r in reqs) + 8
    dt = model.dtype
    base = [int(model.forward(r, KVCache(model.n_layers, ml, model.n_kv,
                                         model.head_dim, device, dt))[-1].argmax())
            for r in reqs]
    pc = PrefixCache(model, ml)
    warm = KVCache(model.n_layers, ml, model.n_kv, model.head_dim, device, dt)
    pre_t = torch.tensor(pre, device=device)
    model.forward(pre_t, warm)
    pc.insert(pre_t, warm, len(pre))
    cached = [prefill(model, r, pc)[0] for r in reqs]
    return base == cached


@torch.inference_mode()
def _graph_ms_per_tok(model, input_ids, n, max_len):
    """One timing repeat: fresh decoder (prefill+capture excluded), decode loop
    timed. Fresh state per repeat so repeats are i.i.d., not cache-warmed."""
    dec = GraphDecoder(model, max_len)
    nxt = dec.prefill(input_ids)
    dec.capture(nxt)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n - 1):
        nxt = dec.step(nxt)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n - 1) * 1e3


# --- B>=16 distinct-prompt + batched-prefill coverage stages ----------------
# Bank of distinct, realistic, reasonably-peaked prompts. Row b is built by
# concatenating distinct questions starting at index b (wrapping) up to the
# uniform length, so all rows differ across most of their length (the
# identical-row fastpath stays off, and a cross-row bug surfaces) yet stay
# non-degenerate — stable ~99% top-1 vs the oracle, not a false 100% from an
# over-peaked degenerate prompt.
_STEMS = [
    "What is the capital of {}?", "Who wrote the book about {}?",
    "Name a color similar to {}.", "What is {} plus seven?",
    "Translate the word hello into {}.", "Name a fruit starting with {}.",
    "In what year did the {} occur?", "Define the term {} in brief.",
    "What is the chemical symbol for {}?", "Which planet resembles {}?",
]
_FILL = [
    "France", "Japan", "Egypt", "Brazil", "Canada", "Kenya", "Peru", "Nepal",
    "Spain", "Italy", "Norway", "Chile", "Ghana", "Cuba", "Iraq", "Fiji",
    "gold", "iron", "neon", "argon", "carbon", "helium", "sodium", "copper",
    "war", "treaty", "election", "eclipse", "famine", "voyage", "festival", "reform",
    "red", "green", "amber", "violet", "teal", "coral", "indigo", "olive",
    "apricot", "banana", "cherry", "date", "elder", "fig", "guava", "hazel",
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "German", "French", "Latin", "Greek", "Hindi", "Dutch", "Czech", "Thai",
]


def _distinct_prompts(tok, device, B, in_len):
    """B distinct token tensors, each EXACTLY in_len tokens (uniform length ->
    engages forward_prefill_batched). Row b concatenates distinct questions from
    the bank starting at index b; truncated to in_len."""
    bank = [_STEMS[i % len(_STEMS)].format(_FILL[i % len(_FILL)])
            for i in range(len(_FILL))]
    prompts = []
    for b in range(B):
        toks, j = [], b
        while len(toks) < in_len:
            toks += tok.encode(bank[j % len(bank)] + " ").ids
            j += 1
        prompts.append(torch.tensor(toks[:in_len], device=device))
    return prompts


@torch.inference_mode()
def _distinct_setup(model, tok, device, B, in_len, out_len):
    """B distinct uniform-length prompts + their per-row eager-oracle greedy
    trajectories (the teacher-forcing reference, same authority as stage 1)."""
    prompts = _distinct_prompts(tok, device, B, in_len)
    max_len = in_len + out_len + 8
    refs = [reference_trajectory(model, p, out_len, max_len) for p in prompts]
    return prompts, refs, max_len


@torch.inference_mode()
def _batched_distinct_predictions(model, prompts, refs, max_len):
    """Return batched graph predictions under fixed BF16-oracle teacher forcing.

    Keeping teacher tokens fixed is essential for precision-matched comparison:
    accepted FP8 and candidate FP8 see exactly the same token trajectory, so a
    disagreement measures implementation drift rather than free-running
    cascade.
    """
    from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder
    B = len(prompts)
    n = len(refs[0])
    dev = model.device
    dec = BatchedGraphDecoder(model, B, max_len)
    firsts = dec.prefill(prompts)
    dec.capture(firsts)
    fastpath = dec.identical_batch
    predictions = [[firsts[b]] for b in range(B)]
    for i in range(1, n):
        tf = torch.tensor([refs[b][i - 1] for b in range(B)], device=dev)
        nxt = dec.step(tf).tolist()
        for b in range(B):
            predictions[b].append(nxt[b])
    return predictions, fastpath


def _prediction_agreement(predictions, refs):
    agree = sum(
        int(predictions[b][i] == refs[b][i])
        for b in range(len(refs))
        for i in range(len(refs[b]))
    )
    return agree, sum(len(row) for row in refs)


@torch.inference_mode()
def _batched_distinct_agree(model, prompts, refs, max_len):
    """Teacher-force batched graph decode and compare against eager BF16."""
    predictions, fastpath = _batched_distinct_predictions(
        model, prompts, refs, max_len)
    agree, total = _prediction_agreement(predictions, refs)
    firsts_ok = sum(
        int(predictions[b][0] == refs[b][0]) for b in range(len(refs)))
    return agree, total, fastpath, firsts_ok


@torch.inference_mode()
def _fp8_baseline_result(model, prompts, refs, max_len, attr):
    """Dual FP8 gate: candidate-vs-accepted plus both paths vs BF16 quality."""
    if not hasattr(model, attr):
        return False, f"fp8 baseline parity: unknown model attribute {attr!r}"
    saved = getattr(model, attr)
    if not isinstance(saved, bool):
        return False, f"fp8 baseline parity: {attr} is not boolean"
    try:
        setattr(model, attr, False)
        baseline, baseline_fast = _batched_distinct_predictions(
            model, prompts, refs, max_len)
        setattr(model, attr, True)
        candidate, candidate_fast = _batched_distinct_predictions(
            model, prompts, refs, max_len)
    finally:
        setattr(model, attr, saved)

    impl_agree, total = _prediction_agreement(candidate, baseline)
    base_bf16, _ = _prediction_agreement(baseline, refs)
    cand_bf16, _ = _prediction_agreement(candidate, refs)
    impl_frac = impl_agree / total
    base_frac = base_bf16 / total
    cand_frac = cand_bf16 / total
    drop = base_frac - cand_frac
    ok = (
        impl_frac >= FP8_IMPL_THRESHOLD
        and cand_frac >= FP8_QUALITY_FLOOR
        and drop <= FP8_QUALITY_MAX_DROP
        and not baseline_fast
        and not candidate_fast
    )
    desc = (
        f"fp8 baseline parity ({attr} off->on): implementation "
        f"{impl_agree}/{total} = {impl_frac:.1%} "
        f"(bar {FP8_IMPL_THRESHOLD:.1%}); vs BF16 accepted {base_bf16}/{total} "
        f"= {base_frac:.1%}, candidate {cand_bf16}/{total} = {cand_frac:.1%}, "
        f"drop {drop:+.1%} (max {FP8_QUALITY_MAX_DROP:.1%}, "
        f"floor {FP8_QUALITY_FLOOR:.0%})"
    )
    return ok, desc


def _batched_result_from(model, prompts, refs, max_len, B, in_len, out_len, label):
    """Verdict for one batched coverage stage: top-1 vs oracle >= bar AND the
    identical fastpath did NOT engage AND the prompts really are distinct."""
    n_distinct = len({tuple(p.tolist()) for p in prompts})
    agree, total, fastpath, firsts_ok = _batched_distinct_agree(model, prompts, refs, max_len)
    frac = agree / total
    ok = (frac >= AGREE_THRESHOLD) and (not fastpath) and (n_distinct == B)
    desc = (f"{label}: {B} distinct rows in={in_len} out={out_len}, "
            f"top-1 vs oracle {agree}/{total} = {frac:.1%} (bar {AGREE_THRESHOLD:.0%}), "
            f"firsts {firsts_ok}/{B}, distinct {n_distinct}/{B}, "
            f"identical-fastpath {'ENGAGED (bug!)' if fastpath else 'off'}")
    return ok, desc


def _batched_result(model, tok, device, B, in_len, out_len, label):
    prompts, refs, max_len = _distinct_setup(model, tok, device, B, in_len, out_len)
    return _batched_result_from(model, prompts, refs, max_len, B, in_len, out_len, label)


def _qk_toggle_result(model, prompts, refs, max_len, B, in_len, out_len):
    """Config coverage: the B=64 distinct stage must PASS under BOTH
    ENGINETAILOR_QK_BACKEND=sgl-fused and =separate (the two decode qk paths). Reuses the
    already-computed prompts + oracle refs (oracle is qk-independent). Skips with
    PASS when the sgl-fused deps are absent (needs sgl_kernel + flashinfer rope)."""
    from enginetailor.models.qwen3.model import _HAS_SGL
    if not (_HAS_SGL and model.rope_backend == "flashinfer"):
        return True, "qk-backend toggle: SKIP (sgl-fused deps absent)"
    other = "separate" if model.qk_backend == "sgl-fused" else "sgl-fused"
    saved = model.qk_backend
    lines, all_ok = [], True
    try:
        for backend in (saved, other):
            model.qk_backend = backend
            agree, total, fastpath, _ = _batched_distinct_agree(model, prompts, refs, max_len)
            frac = agree / total
            bok = (frac >= AGREE_THRESHOLD) and (not fastpath)
            all_ok &= bok
            lines.append(f"{backend} {frac:.1%}{'' if bok else ' FAIL'}")
    finally:
        model.qk_backend = saved
    return all_ok, f"qk-backend toggle: B={B} distinct both paths [{', '.join(lines)}]"


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    strict = "--strict" in sys.argv
    control = "--negative-control" in sys.argv
    fp8_attr_args = [
        a.split("=", 1)[1] for a in sys.argv[1:]
        if a.startswith("--fp8-baseline-attr=")
    ]
    if len(fp8_attr_args) > 1:
        print("GATE FAIL — duplicate --fp8-baseline-attr is ambiguous.")
        sys.exit(2)
    fp8_baseline_attr = fp8_attr_args[-1] if fp8_attr_args else None
    n = int(pos[0]) if pos else 128
    device = "cuda"

    print("=" * 72)
    print(f"enginetailor :: acceptance gate  (n={n}"
          f"{', STRICT bit-exact' if strict else ''}"
          f"{', NEGATIVE CONTROL' if control else ''})")
    print("=" * 72)

    # stage 0: import sweep BEFORE paying the model load
    from enginetailor.smoke import _import_all
    if _import_all():
        print("\nGATE FAIL — dead imports (see above); not loading the model.")
        sys.exit(1)

    for line in _manifest(device):
        print(f"  {line}")

    print("\nloading Qwen3-4B ...")
    t0 = time.perf_counter()
    import os
    from tokenizers import Tokenizer
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    print(f"loaded in {time.perf_counter() - t0:.0f}s")

    if control:
        # Break EVERY graph path the correctness stages read; the oracle
        # (model.forward) stays untouched so the reference trajectory is honest.
        model.forward_static = _broken_forward_static(model)
        model.forward_prefill_batched = _broken_forward_prefill_batched(model)
        model.forward_static_batched = _broken_forward_static_batched(model)

    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    max_len = len(prompt) + n + 8
    results = {}

    # stage 1: the authority — teacher-forced agreement vs the eager oracle
    ref_toks = reference_trajectory(model, prompt, n, max_len)
    if strict:
        exact, steps = graph_teacher_forced_bit_exact(model, prompt, ref_toks, max_len)
        results["top1"] = (exact == steps,
                          f"bit-exact logit steps {exact}/{steps} = {exact/steps:.1%}")
    else:
        agree, total = graph_teacher_forced(model, prompt, ref_toks, max_len)
        frac = agree / total
        results["top1"] = (frac >= AGREE_THRESHOLD,
                          f"top-1 agreement {agree}/{total} = {frac:.1%}"
                          f" (bar {AGREE_THRESHOLD:.0%})")

    # stages 1b-1d: B>=16 distinct-prompt + batched-prefill coverage. These
    # exercise forward_prefill_batched (uniform-length batched prefill) and the
    # distinct-row forward_static_batched decode — paths the B=1 stage-1 and the
    # B=4-identical stage-3 never touch. Same judge/authority/bar as stage 1
    # (per-row teacher-forced top-1 vs the eager oracle), and each proves the
    # identical-row fastpath did NOT engage. distinct-B64 is captured once and
    # reused by the qk-backend toggle below.
    results["distinct16"] = _batched_result(model, tok, device, 16, 64, 32, "distinct-B16")
    p64, r64, ml64 = _distinct_setup(model, tok, device, 64, 64, 32)
    results["distinct64"] = _batched_result_from(
        model, p64, r64, ml64, 64, 64, 32, "distinct-B64")
    results["bprefill16"] = _batched_result(
        model, tok, device, 16, 128, 32, "batched-prefill-B16-T128")
    if fp8_baseline_attr:
        import os
        if os.getenv("ENGINETAILOR_PREFILL_GEMM") != "fp8":
            results["fp8_parity"] = (
                False,
                "fp8 baseline parity requires ENGINETAILOR_PREFILL_GEMM=fp8",
            )
        else:
            p16, r16, ml16 = _distinct_setup(model, tok, device, 16, 128, 32)
            results["fp8_parity"] = _fp8_baseline_result(
                model, p16, r16, ml16, fp8_baseline_attr)
            if not control:
                # In explicit dual-gate mode this stage's BF16 score remains
                # visible, but the precision-matched + relative-quality result
                # is authority.
                _, bf16_desc = results["bprefill16"]
                results["bprefill16"] = (
                    True,
                    bf16_desc + " [diagnostic; fp8 dual gate is authority]",
                )

    if control:
        # The gate must CONVICT: every correctness stage above must REJECT the
        # broken kernels. (probe/regression/timing are acquittal checks; skipped.)
        keys = ["top1", "distinct16", "distinct64", "bprefill16"]
        if fp8_baseline_attr:
            keys.append("fp8_parity")
        print()
        for k in keys:
            ok, desc = results[k]
            print(f"  {'REJECTED' if not ok else 'PASSED!!'}  {k}: {desc}")
        convicted = all(not results[k][0] for k in keys)
        print("=" * 72)
        print("CONTROL PASS — the gate convicts broken B=1 + batched kernels."
          if convicted else
          "CONTROL FAIL — a deliberately broken kernel passed the gate. The gate"
          " itself is broken; fix it before trusting ANY acceptance.")
        sys.exit(0 if convicted else 1)

    # stage 1e: config coverage — B=64 distinct must PASS under BOTH qk backends.
    results["qk_toggle"] = _qk_toggle_result(model, p64, r64, ml64, 64, 64, 32)

    # stages 2-4: probe + regression checks (each isolated: one crash = one FAIL)
    for key, fn, desc in [
        ("probe", lambda: PROBE_EXPECT in _probe(model, tok, device),
         f'graph-greedy "{PROBE_PROMPT}" contains "{PROBE_EXPECT}"'),
        ("batched", lambda: _batched_rows_identical(model),
         "batched decode: 4 rows identical to each other"),
        ("prefix", lambda: _prefix_identical(model, tok, device),
         "prefix cache: first tokens identical with vs without"),
    ]:
        try:
            results[key] = (bool(fn()), desc)
        except Exception as e:  # noqa: BLE001 — a crashed judge is a FAILED judge
            results[key] = (False, f"{desc} — CRASHED: {type(e).__name__}: {str(e).splitlines()[0][:60]}")

    # stage 5: measurement (median of N fresh-decoder repeats), not a verdict
    reps = [_graph_ms_per_tok(model, prompt, n, max_len) for _ in range(TIMING_REPEATS)]
    med = statistics.median(reps)

    print()
    order = ["top1", "distinct16", "distinct64", "bprefill16"]
    if fp8_baseline_attr:
        order.append("fp8_parity")
    order.extend(["qk_toggle", "probe", "batched", "prefix"])
    for i, key in enumerate(order, 1):
        ok, desc = results[key]
        print(f"  [{i}] {'PASS' if ok else 'FAIL'}  {desc}")
    print(f"\n  graph decode  {med:6.2f} ms/tok  median of {TIMING_REPEATS}"
          f"  (min {min(reps):.2f} / max {max(reps):.2f})   {1000/med:5.1f} tok/s")

    all_ok = all(ok for ok, _ in results.values())
    print("=" * 72)
    print("GATE PASS — eligible for acceptance. Record the numbers in RESULT.md."
          if all_ok else "GATE FAIL — not a win. Debug before claiming anything.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
