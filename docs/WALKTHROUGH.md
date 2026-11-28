# Walkthrough — the guided technical story

This is the narrative companion to the top-level [README](../README.md): the
runnable arc that takes you from a single operator to a full engine, one
verified step at a time, and explains *why* the substrate is shaped the way it
is. Operational instructions (install, task dispatch, campaign mode) live in
the README; this document is for understanding.

Run the whole arc in one command once the model is downloaded:

```bash
python -m enginetailor.models.qwen3.tour          # ★ the whole story in one command (needs the model)
python -m enginetailor.models.qwen3.demo          # just the op harness: auto cuda, else cpu
python -m enginetailor.models.qwen3.demo cpu      # force cpu (runs anywhere, no model needed)
python -m enginetailor.ops.attention # just one op
python -m enginetailor.smoke         # CPU structural floor: imports + op shapes, seconds
python -m enginetailor.models.qwen3.gate          # THE acceptance gate: all judges, one model load
python -m enginetailor.models.qwen3.bench_prefill # prefill latency matrix (mixed workload)
```

`tour.py` loads Qwen3-4B once and walks the arc — op → generate → profile →
CUDA-graph (verified) → batched → prefix cache — printing the key numbers at
each step. It's the fastest way to see what makes this engine agent-native:
every step is a small unit, checked and measured in seconds.

## The ops (start here)

The `ops/` dir holds every op a Qwen3 layer is built from — `rmsnorm`, `rope`,
`mlp` (swiglu), `attention`, and `sampling` — each a self-contained `Op`
(reference + variants + check + bench), each teaching a different class of
optimization. Two are worth reading first:

- **`ops/rmsnorm.py`** — the gentle intro. One reduction, one scale. Teaches the
  harness pattern on math you can trust on sight.
- **`ops/attention.py`** — the main event. Three implementations of the same
  causal attention: the textbook `reference` (materializes the full seq×seq
  score matrix — the O(seq²) memory wall), the fused library `sdpa`, and a
  hand-written `flash_tiled` (FlashAttention's running-softmax, in readable
  Python — O(seq) memory). `check()` proves all three agree to ~1e-6 despite
  completely different algorithms. That agreement *is* the lesson.

  Two lessons fell out of actually measuring this on a SM100:
  1. **Fused kernels are picky.** With 3D `(heads, seq, head_dim)` inputs,
     `sdpa` silently fell back to its slow MATH backend and *lost* to plain
     cuBLAS (0.87×). Switched to the 4D `(batch, heads, seq, head_dim)` layout
     that flash/efficient kernels require and it jumped to **3.10×**. Layout
     decides dispatch. Measure, never assume.
  2. **Algorithm ≠ kernel.** `flash_tiled` is the *correct* flash algorithm but
     0.01× here, because it's a Python loop, not a CUDA kernel. The memory win
     is real; the speed only arrives when you write the kernel (Triton/CUDA).

## Run a real model: Qwen3-4B

The op library is wired into a real engine that loads and runs **Qwen3-4B**
(no `transformers` — just `safetensors` + `tokenizers`):

```bash
hf download Qwen/Qwen3-4B                 # ~8GB, one time
python -m enginetailor.models.qwen3.run "What is the capital of France? /no_think"
# assistant> The capital of France is Paris.
# [prefill 25 tok in 653 ms | decode 12 tok in 3.18s = 3.8 tok/s]
```

The whole model is `model.py` — embeddings, 36 decoder layers, final norm, LM
head — and it runs the **exact same** `rmsnorm` and `rope` you benchmarked in
ops/, with `sdpa` for attention. Qwen3 specifics worth seeing: per-head **q/k
norm** before RoPE, and **GQA** (32 query heads over 8 kv heads). Files:
`loader.py` (weights), `kv_cache.py` (grows per token), `model.py`, `run_qwen3.py`.

That **~3 tok/s decode is the point, not an embarrassment.** It's a correct
engine with every optimization *removed*, so the gap to production is now
legible and measurable. Pass `graph` to run the optimized path:

```bash
python -m enginetailor.models.qwen3.run "..." 200 graph            # ~50 tok/s (default, greedy)
python -m enginetailor.models.qwen3.run "..." 200 eager            # ~3 tok/s baseline
python -m enginetailor.models.qwen3.run "..." 200 graph 0.8 0.95   # temperature 0.8, top_p 0.95
```

**Serving metrics on a fixed real prompt** (TTFT / TPOT / Generation TPS):

```bash
python -m enginetailor.models.qwen3.bench_serving_metrics
# prompt: "summarize the story of War and Peace into 1000 words article"
# reports median TTFT ms, TPOT ms, Generation TPS (tok/s)
```

Task note: [`tasks/qwen3-4b-war-peace-serving-metrics.md` (archived)](ARCHIVE.md).

**llama-bench-style PP + TG@depth** (enginetailor, optional SGLang/vLLM; **auto-records**
to WebUI ledger with MFU/BW):

```bash
python -m enginetailor.models.qwen3.bench_pp_tg --arch qwen35 --depths 4096,8192 --n-gen 128
# → appends docs/progress.jsonl + scratch/bench_results/pp_tg_*.json
python webui/server.py   # http://127.0.0.1:8765/  filter model=Qwen3.5-2B
```

Task note: [`tasks/qwen3-4b-pp-tg-8k.md` (archived)](ARCHIVE.md).

## The optimization loop, on a real model

This is the whole thesis, executed end to end on Qwen3-4B:

```
python -m enginetailor.models.qwen3.profile         # 1. WHERE is the time?
python -m enginetailor.models.qwen3.bench_graph     # 2. fix it, and prove it's still correct
```

1. **Profile** (`profile.py`) measures wall vs *actual kernel time* and finds:
   decode is **launch-bound** — ~14ms of GPU work stretched to ~324ms wall
   because the CPU launches ~4000 tiny kernels per token (96% of wall is the GPU
   sitting idle). (A naive "GPU timeline" metric hides this — the profiler was
   itself debugged to tell the truth.)
2. **Fix**: capture the decode step as a **CUDA graph** and replay it, so the
   thousands of per-token launches become one GPU submission
   (`model.forward_static` + `graph_decode.py`).
3. **Verify + measure** (`bench_graph.py`): drive both the eager reference and the
   graph path over the **same** token trajectory and check **teacher-forced top-1
   agreement ≥98%** (a faithful fused kernel's rare 1-ULP argmax flip is one
   isolated step, not a cascade — see [PHILOSOPHY](PHILOSOPHY.md) for why
   free-running token identity is the wrong bar), *then* report the win:

   ```
   correctness [teacher-forced top-1 >= 98%]: PASS
     top-1 agreement vs reference: 255/256 = 99.6%
     eager decode   364.8 ms/tok   ( 2.7 tok/s)
     graph decode    21.2 ms/tok   (47.2 tok/s)
     speedup         17.2x
   ```

That's the fast, correct, measurable loop — profile names the bottleneck, one
isolated change fixes it, and correctness is proven before the speedup is
trusted. The same loop in 590k-line SGLang needs a GPU cluster and hours; here
it's a couple of commands. (Debugging note baked into `graph_decode.py`: the
first attempt emitted garbage because CUDA stream capture *records without
executing* — every token, including the first, must come from a `replay()`.)

## Throughput: batched decode

Latency (17x via CUDA graph) is one axis; throughput is the other. Decode is
launch/memory-bound, so decoding many sequences at once costs almost the same as
one. `forward_static_batched` + `BatchedGraphDecoder` run B sequences under a
single CUDA graph (`bench_batch.py`):

```
=== decode throughput vs batch size ===
  B=1     14.6 ms/step     68 tok/s   (1.0x)
  B=4     15.0 ms/step    267 tok/s   (3.9x)
  B=16    16.2 ms/step    990 tok/s   (14.5x)
  B=64    17.2 ms/step   3727 tok/s   (54.5x)
```

54x the tokens for ~1.2x the time per step. A nice correctness subtlety falls
out and is worth internalizing: the batched rows are **identical to each other**
(proving no per-row bug) but diverge from a single-sequence decode after ~12
tokens — greedy decoding amplifies the ~1-ULP difference between the B=1 and B=N
attention kernels into a flipped token. That's **batch-size-dependent numerics**,
present in vLLM/SGLang too, not a bug. (True cross-batch determinism needs
"batch-invariant" ops — note SGLang's `batch_invariant_ops/` module.)

## Continuous batching: keep the batch full

Fixed batching decodes B sequences that start and finish together. Real serving
gets requests over time that finish at different lengths. `scheduler.py` runs a
fixed pool of slots and, every step, evicts finished sequences and admits waiting
ones — so the expensive batched-decode graph stays full instead of draining:

```bash
python -m enginetailor.models.qwen3.scheduler 4     # 8 requests through 4 slots
#   Q: What is the capital of France?      A: The capital of France is Paris.
#   Q: Who wrote Romeo and Juliet?         A: ...William Shakespeare...
#   Q: What is the chemical symbol for water?  A: ...H₂O...
#   [8 requests, 260 tokens in 3.48s = 75 tok/s, capacity=4]
```

The captured graph is always B slots wide; the scheduler only decides, per slot
per step, who's active, what token feeds in, and at what position (idle slots are
parked and ignored). Admission eager-prefills a prompt into a freed slot's KV
rows. That eager prefill blocking the decode loop is the next bottleneck the
profiler would flag — real engines overlap/chunk prefill, which is why
`scheduler.py`'s design leaves a clean seam for it.

## Prefix KV caching (RadixAttention-lite)

SGLang's signature feature, at enginetailor scale. Requests that share a prefix (a
system prompt, a few-shot preamble) compute the *same* KV for it — so cache it
once and reuse it; each request only runs the model over its new suffix
(`prefix_cache.py`, `bench_prefix.py`):

```
correctness: first tokens with vs without cache: IDENTICAL
  shared prefix: 121 tokens x 4 requests
  no cache : prefilled 556 tokens in 5164 ms
  cache    : prefilled  72 tokens in  944 ms  (+121 once)
  tokens recomputed: 556 -> 72  (87% less work)
```

This is **exact**, not approximate: attention is causal, so a prefix's KV
depends only on the prefix — computing it alone is bit-identical to computing it
inside the longer sequence (the debug confirmed 0.0 diff). Reuse changes the
work done, not the result — hence first tokens IDENTICAL.

**Third debugging journey, and the sharpest one.** The correctness check first
read DIVERGED, with logits *completely* wrong (cosine −0.03) — clearly a bug, not
fp. The cause: `sdpa(is_causal=True)` builds a **top-left** triangular mask for
non-square shapes, so once a prefix is cached (keys ≫ queries) the suffix
attended the wrong keys. `is_causal` is only correct when keys==queries. Fixed
with an explicit position-aligned mask in `_attn` (query at global position
`past+i` attends keys `0..past+i`) — correct for fresh prefill, cached prefill,
and decode alike. Without the verify step, this ships as silently-wrong output.

## Why this engine is agent-native

"AI-native" usually means an engine that *runs* AI. This one is **agent-native**
in a stronger sense: it's built so an AI *agent* can optimize it — comprehend,
change, verify, measure — on its own, without a human watching. That is not the
same as "human-friendly." An agent works under constraints an engineer doesn't,
and every design choice here answers one of them.

| An agent's constraint | Why SGLang blocks it | What enginetailor (one model one engine) gives it | Where |
|---|---|---|---|
| **Bounded context** — it can't hold 590k lines in its head | one kernel is entangled across ~6 files + `ForwardBatch` + memory pool | one op is one file it can read whole | `ops/*.py` |
| **No standing intuition** — it can't glance at a kernel and *know* it's right | correctness is end-to-end, implicit, and silent when wrong | a runnable oracle per unit that returns `IDENTICAL`/`DIVERGED` | `harness.py`, every `bench_*.py` |
| **Being wrong is silent and cascades** | a subtly-wrong kernel yields wrong tokens, found far downstream | verify *before* trusting a speedup — identical-or-bust | the three bugs above |
| **It optimizes by search, not insight** — it needs a signal, not a hunch | profiling is a heavy separate ritual on a live cluster | the bottleneck names itself in one number | `profile.py` |
| **Feedback must be fast and local** — a slow loop serializes and stalls it | GPU cluster + 671B weights + multiprocess launch, minutes per try | seconds, one GPU, in-process, a real 4B model | all of it |

**The proof is the bugs, not the features.** Three times while building this, a
change *looked* correct and was silently wrong: CUDA capture recording without
executing (garbage token `0`), batch-size-dependent numerics, and `is_causal`'s
non-square mask attending the wrong keys. A human might catch these from a hunch
or a lucky glance at the output. **An agent cannot** — it has no standing model of
"what right looks like" for a kernel it just wrote. What caught every one was an
executable oracle returning `IDENTICAL` or `DIVERGED`. That is the single most
agent-native property here: **correctness is a value the agent can read, not a
judgment it has to make.**

So the question this repo started from — *why can't agents optimize SGLang, and
what would help?* — has a concrete answer. Agents stall on SGLang because
comprehension exceeds their context, correctness is unobservable without a
cluster, and the feedback loop is minutes-to-hours. Invert all three — legible
units, a per-unit oracle, second-scale local feedback — and an agent can do on a
real 4B model what it can't on the 590k-line original: optimize it, **and know it
is still correct.** Not because the agent got smarter, but because the engine was
built to be optimized by one.

## Proof: an agent actually did it

The claim above isn't hypothetical — we ran the experiment. A fresh **Claude Code
(Opus 4.8, 1M context)** instance, in bypass-permissions mode, was given *only*
this repo and one instruction: *find one performance optimization and prove it
with the harness.* No answer, no hints, no human in the loop. In **~11 minutes**
it completed the whole loop autonomously:

- **Comprehend** — read the README, `harness.py`, and `model.py`; ran the op
  harness on GPU (and skipped the slow CPU path after it timed out).
- **Find** — connected a harness result to the code: *"the win was sitting proven
  in `ops/` but unwired in the model — 5 GEMMs/layer × 36 layers where 2 would
  do."* It saw that `ops/mlp.py`'s `single_gemm` variant benchmarks faster, yet
  `model.py` still ran separate q/k/v and gate/up matmuls.
- **Change** — fused q/k/v → one QKV GEMM and gate/up → one gate_up GEMM,
  consistently across **all three** forward paths (`forward`, `forward_static`,
  `forward_static_batched`). One file, 180 → 72 projection GEMMs across 36 layers.
- **Verify** — `bench_graph` at 64 *and* 128 tokens: eager vs graph **IDENTICAL**;
  `run_qwen3` still answers "Paris" byte-for-byte; full `tour` green — *before*
  claiming any speedup.
- **Measure** — graph decode **21.25 → ~18 ms/tok (~1.19×)**, and it honestly
  flagged the eager-path number as Python-bound noise, not the real win.

The decisive moment: fusing the weights meant *popping* the separate q/k/v
tensors, which would break the CUDA-graph path with a `KeyError` if only
`forward()` were updated. **The agent caught this itself** and updated all three
paths so "eager and graph stay numerically identical." A human reviewer might
have shipped `forward()` and missed the static paths — the harness's
`IDENTICAL`/`DIVERGED` gate makes that class of mistake impossible to ship
silently.

That is the whole thesis, demonstrated rather than asserted: the agent didn't
need to be smarter — the engine gave it a unit it could hold in context, a
correctness oracle it could *read*, and second-scale feedback. The same task on
590k-line SGLang would have exceeded its context, hidden correctness behind a
cluster, and stretched the loop to hours. *(This fusion is now live in
`model.py`.)*

## Build log (how the substrate grew)

1. ✅ Op harness + `rmsnorm`, `attention`
2. ✅ More ops: `rope`, `mlp` (swiglu)
3. ✅ Real model: `model.py` + `kv_cache.py` + `loader.py` running **Qwen3-4B**
4. ✅ `profile.py` — finds the bottleneck (decode is launch-bound)
5. ✅ CUDA-graph decode: `forward_static` + `graph_decode.py`, **17x** faster,
   token-identical (`bench_graph.py`)
6. ✅ Batched decode: `forward_static_batched` + `BatchedGraphDecoder`,
   **54x** throughput at B=64 (`bench_batch.py`)
7. ✅ *Continuous* batching: `scheduler.py` admits/evicts sequences dynamically,
   serving N requests through B slots
8. ✅ Sampling: `ops/sampling.py` (temperature / top-k / top-p), property-tested,
   wired into `run_qwen3`
9. ✅ Prefix KV caching (`prefix_cache.py`) — RadixAttention-lite, exact,
   87% less prefill work on shared prefixes
10. ✅ Guided tour: `tour.py` runs the whole arc end-to-end in one command
11. ✅ Fused QKV + gate/up projections in `model.py` — **contributed autonomously
    by an AI agent** (see "Proof" above), ~1.19× decode, token-identical
12. ✅ Multi-target growth: task contracts, worker dispatch, and autonomous
    campaigns took the same loop to Llama, Qwen3.5, Pi05/WallOSS VLA, Jetson,
    and Apple silicon — see the [README](../README.md) for the current map
