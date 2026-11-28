"""Verify + benchmark CUDA-graph decode against the eager reference.

    python -m enginetailor.models.qwen3.bench_graph [n_tokens] [--strict]
    python -m enginetailor.models.qwen3.bench_graph [n_tokens] --dump-logits FILE
    python -m enginetailor.models.qwen3.bench_graph --compare-logits FILE

## Correctness: teacher-forced top-1 agreement (not free-running bit-exact)

The old check free-ran TWO greedy decodes and compared tokens. That measures the
wrong thing: the moment one 1-ULP wiggle flips a single argmax, the two runs get
DIFFERENT inputs and diverge forever — so faithful fused kernels (Triton,
torch.compile, library rms_norm) were rejected for a harmless last-bit change,
while the check said nothing about whether the candidate is actually correct.

Teacher-forcing fixes it: drive BOTH paths with the SAME reference token
trajectory, step by step, and compare the *decision at each step* — does the
candidate's argmax match the reference's? A faithful kernel agrees ~100% (a rare
ULP flip is one isolated step, not a cascade); a real bug disagrees on many.

PASS = top-1 agreement >= AGREE_THRESHOLD. Calibrated on Qwen3-4B/SM100 over a
realistic 256-token decode: faithful kernels score 99-100%, broken kernels 0%.
The current (correct) graph path itself scores ~99.2% — not 100%, because its
attention (enable_gqa sdpa) is ~epsilon off the eager reference's — so the bar
sits at 0.98, well above the broken floor and just below baseline. (For contrast,
the OLD free-running check gave that same correct baseline only ~14% on this
decode — it measured trajectory-lock, not correctness.) Bit-exact remains the
right bar for algebraically-identical changes (concatenating weights into one
GEMM) — use --strict to compare the decode LOGITS per step with torch.equal
(strictly stronger than 100% top-1, which only checks the argmax doesn't flip).

## Verifying an algebraically-identical change: A/B, not --strict

--strict compares the EAGER path against the GRAPH path — two different kernel
stacks (repeat_interleave sdpa vs enable_gqa sdpa), so it is expected to FAIL
even on a fully correct build. Algebraic identity is a *before/after-the-change*
property, per path. The honest check is A/B:

    python -m enginetailor.models.qwen3.bench_graph --dump-logits base.pt 128   # BEFORE
    ... apply the change ...
    python -m enginetailor.models.qwen3.bench_graph --compare-logits base.pt    # AFTER

Dump saves the reference trajectory + per-step decode logits of BOTH paths
(bf16 as computed, ~80 MB/path at n=256). Compare teacher-forces both paths on
the SAVED trajectory and prompt (never recomputed — a changed build must not
get to move the yardstick) and demands torch.equal per step, per path.
"""

from __future__ import annotations

import os
import sys
import time

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.models.qwen3.run import chat_prompt

AGREE_THRESHOLD = 0.98   # min top-1 agreement to PASS in tolerance mode


@torch.inference_mode()
def reference_trajectory(model, input_ids, n, max_len):
    """Greedy-decode with the trusted eager path — the trajectory everything
    else is teacher-forced on. Returns the token list."""
    cache = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, model.device, model.dtype)
    logits = model.forward(input_ids, cache)
    toks = [int(logits[-1].argmax())]
    one = torch.empty(1, dtype=torch.long, device=model.device)
    for _ in range(n - 1):
        one[0] = toks[-1]
        logits = model.forward(one, cache)
        toks.append(int(logits[-1].argmax()))
    return toks


@torch.inference_mode()
def graph_teacher_forced(model, input_ids, ref_toks, max_len):
    """Teacher-force the GRAPH decode path on the reference tokens. At each step
    feed the REFERENCE token (not the graph's own), and compare the graph's
    argmax to the reference's. Returns (agreements, steps)."""
    dec = GraphDecoder(model, max_len)
    first = dec.prefill(input_ids)          # graph's first token (from the prompt)
    dec.capture(first)
    agree = 1 if first == ref_toks[0] else 0
    total = 1
    for i in range(1, len(ref_toks)):
        pred = dec.step(ref_toks[i - 1])    # input = reference's token (teacher forcing)
        agree += 1 if pred == ref_toks[i] else 0
        total += 1
    return agree, total


@torch.inference_mode()
def graph_teacher_forced_bit_exact(model, input_ids, ref_toks, max_len):
    """Strict bar: teacher-force both paths on ref_toks and compare the decode
    LOGITS bit-exactly (torch.equal), not just the argmax. Two logit tensors can
    differ by many ULPs without flipping the top-1 token, so 100% top-1 is a
    *weaker* claim than bit-exact — this is the real bar for an
    algebraically-identical change (e.g. concatenating weights into one GEMM).

    Compares the decode steps only: the first token comes from the shared eager
    prefill on both paths, so it carries no information about the graph kernels.
    Returns (bit_exact_steps, decode_steps)."""
    # Reference decode logits, teacher-forced on its own trajectory (eager path).
    cache = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, model.device, model.dtype)
    model.forward(input_ids, cache)          # prefill; logits[-1] gave ref_toks[0]
    one = torch.empty(1, dtype=torch.long, device=model.device)
    ref_logits = []
    for i in range(1, len(ref_toks)):
        one[0] = ref_toks[i - 1]
        logits = model.forward(one, cache)
        ref_logits.append(logits[-1].clone())

    # Graph decode logits, teacher-forced on the same tokens.
    dec = GraphDecoder(model, max_len)
    dec.capture(dec.prefill(input_ids))
    exact = 0
    for i in range(1, len(ref_toks)):
        dec.step(ref_toks[i - 1])            # replay; static_logits now holds this step
        if torch.equal(dec.static_logits[-1], ref_logits[i - 1]):
            exact += 1
    return exact, len(ref_toks) - 1


@torch.inference_mode()
def _teacher_forced_logits(model, input_ids, ref_toks, max_len):
    """Per-step decode logits from BOTH paths, teacher-forced on ref_toks.
    Returns (eager, graph), each a CPU tensor of shape (len(ref_toks)-1, vocab)
    in the model's dtype — raw bits, for torch.equal comparison."""
    cache = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, model.device, model.dtype)
    model.forward(input_ids, cache)
    one = torch.empty(1, dtype=torch.long, device=model.device)
    eager = []
    for i in range(1, len(ref_toks)):
        one[0] = ref_toks[i - 1]
        eager.append(model.forward(one, cache)[-1].clone())

    dec = GraphDecoder(model, max_len)
    dec.capture(dec.prefill(input_ids))
    graph = []
    for i in range(1, len(ref_toks)):
        dec.step(ref_toks[i - 1])
        graph.append(dec.static_logits[-1].clone())
    return torch.stack(eager).cpu(), torch.stack(graph).cpu()


def dump_logits(model, prompt, n, max_len, path):
    ref_toks = reference_trajectory(model, prompt, n, max_len)
    eager, graph = _teacher_forced_logits(model, prompt, ref_toks, max_len)
    torch.save({
        "prompt_ids": prompt.cpu(),
        "ref_toks": ref_toks,
        "eager": eager,
        "graph": graph,
        # plain str: TorchVersion is rejected by weights_only torch.load
        "torch": str(torch.__version__),
    }, path)
    print(f"dumped {len(ref_toks)-1} decode steps x2 paths -> {path}")
    print("now apply the change, then: python -m enginetailor.models.qwen3.bench_graph "
          f"--compare-logits {path}")


def compare_logits(model, path):
    """A/B verdict. Everything comes from the dump — prompt, trajectory — so
    the changed build cannot move the yardstick. Exit 0 iff BOTH paths are
    bit-exact at every step."""
    saved = torch.load(path)
    prompt = saved["prompt_ids"].to(model.device)
    ref_toks = saved["ref_toks"]
    max_len = len(prompt) + len(ref_toks) + 8
    eager, graph = _teacher_forced_logits(model, prompt, ref_toks, max_len)
    all_ok = True
    for name, now, base in [("eager", eager, saved["eager"]), ("graph", graph, saved["graph"])]:
        exact = sum(torch.equal(now[i], base[i]) for i in range(len(base)))
        ok = exact == len(base)
        all_ok &= ok
        line = f"  {name:<6} bit-exact steps {exact}/{len(base)}  {'PASS' if ok else 'FAIL'}"
        if not ok:
            worst = (now.float() - base.float()).abs().max().item()
            first = next(i for i in range(len(base)) if not torch.equal(now[i], base[i]))
            line += f"   first mismatch step {first}, max |diff| {worst:.3e}"
        print(line)
    print(f"\nA/B [bit-exact logits, both paths]: {'PASS — algebraically identical' if all_ok else 'FAIL — the change is NOT algebraically identical'}")
    sys.exit(0 if all_ok else 1)


@torch.inference_mode()
def eager_decode(model, input_ids, n, max_len):
    cache = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, model.device, model.dtype)
    logits = model.forward(input_ids, cache)
    nxt = int(logits[-1].argmax())
    one = torch.empty(1, dtype=torch.long, device=model.device)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n - 1):
        one[0] = nxt
        logits = model.forward(one, cache)
        nxt = int(logits[-1].argmax())
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n - 1) * 1e3


@torch.inference_mode()
def graph_decode_timed(model, input_ids, n, max_len):
    dec = GraphDecoder(model, max_len)
    first = dec.prefill(input_ids)
    dec.capture(first)
    nxt = first
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n - 1):
        nxt = dec.step(nxt)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n - 1) * 1e3


def _flag_value(args, flag):
    if flag in args:
        i = args.index(flag)
        if i + 1 >= len(args):
            sys.exit(f"{flag} needs a FILE argument")
        return args[i + 1]
    return None


def main():
    args = sys.argv[1:]
    dump_path = _flag_value(args, "--dump-logits")
    comp_path = _flag_value(args, "--compare-logits")
    consumed = {v for v in (dump_path, comp_path) if v}
    pos = [a for a in args if not a.startswith("-") and a not in consumed]
    strict = "--strict" in args
    n = int(pos[0]) if pos else 64
    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir("Qwen/Qwen3-4B"), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)

    if comp_path:
        compare_logits(model, comp_path)  # exits

    # A realistic prompt so the gate exercises real numerics — a degenerate
    # prompt gives over-peaked logits where nothing ever flips (false 100%).
    tok = Tokenizer.from_file(os.path.join(find_model_dir("Qwen/Qwen3-4B"), "tokenizer.json"))
    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    max_len = len(prompt) + n + 8

    if dump_path:
        dump_logits(model, prompt, n, max_len, dump_path)
        return

    ref_toks = reference_trajectory(model, prompt, n, max_len)

    if strict:
        # Bit-exact: compare decode logits per step (torch.equal), not the argmax.
        exact, steps = graph_teacher_forced_bit_exact(model, prompt, ref_toks, max_len)
        ok, bar = (exact == steps), "bit-exact logits (strict)"
        agree, total, frac = exact, steps, exact / steps
    else:
        agree, total = graph_teacher_forced(model, prompt, ref_toks, max_len)
        frac = agree / total
        ok, bar = (frac >= AGREE_THRESHOLD), f"teacher-forced top-1 >= {AGREE_THRESHOLD:.0%}"

    eager_ms = eager_decode(model, prompt, n, max_len)
    graph_ms = graph_decode_timed(model, prompt, n, max_len)

    print(f"\ncorrectness [{bar}]: {'PASS' if ok else 'FAIL'}")
    label = "bit-exact logit steps" if strict else "top-1 agreement"
    print(f"  {label} vs reference: {agree}/{total} = {frac:.1%}")
    print(f"\n  eager decode  {eager_ms:7.2f} ms/tok   ({1000/eager_ms:5.1f} tok/s)")
    print(f"  graph decode  {graph_ms:7.2f} ms/tok   ({1000/graph_ms:5.1f} tok/s)")
    print(f"  speedup       {eager_ms/graph_ms:6.1f}x")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
