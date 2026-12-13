# Port an optimization to another engine

Start with a request that is slow in the engine you use. Find the same
operation in EngineTailor, test one change in isolation, then measure that
change again in your engine. A faster kernel may barely change request time.

## Follow one token through Inkling-2-Mini

The [Mac Studio experiment](cases/INKLING2-M5ULTRA.md) generated text with
greedy decoding. During multi-token prediction (MTP), the model verified a
draft by picking the highest-scoring token at each position. It did not need
to return all 201,024 scores. Reading the BF16 output weights cost 926 MB per
verification call.

1. **Check the consumer.** Follow [the verification call](../enginetailor/models/inkling2/vendor/model_impl.py#L2695)
   to [the screening kernel](../enginetailor/models/inkling2/vendor/kernels.py#L4812).
   A Q8 estimate and its error bound eliminate rows that cannot beat the
   best lower bound. The original computation decides between the survivors.
   If the bound cannot establish a safe shortlist, the full calculation runs.
2. **Try to break the shortcut.** Test nearly tied scores, the original tie
   order and fallback. The [recipe](../recipes/certified-quantized-screen-for-exact-argmax.md)
   reports the same selected token on 45,290 real and 3,418 near-tie rows.
   A Q4 screen left too many candidates. Do not substitute an argmax-only
   path for an API that returns log probabilities or needs a distribution.
3. **Check the complete request.** The output stage fell from 1,092.5 to
   510.5 µs per call. Across six requests, trials 59 and 61 took 320.42 and
   318.12 s. The short-input time to first token (TTFT) increased by 2.27%,
   over the 2% limit. The change was held until the preregistered same-host
   comparison against trial 62 passed. The final 2.31× result includes other
   optimizations and uses a different baseline.

## Inspect the handoff without running a model

Run from the repository root. The script reads the recipe catalog and writes
Markdown to standard output. Use `--out` and `--json` to save the review.

```bash
python3 scripts/audit_cross_engine_transfer.py --engine apxinf \
  --recipe certified-quantized-screen-for-exact-argmax
```

Choose another ID from the [recipe index](../recipes/INDEX.md). The verdict
belongs to the original workload. `CONDITIONAL` means you must check the
preconditions; `ANTI` records a negative result. Omit `--recipe` to review
the whole catalog. Pass `--engine-root` the root of a local Git checkout to
look for matching filenames without searching ignored experiments. A name
match does not show that a request
executes that code. No match does not rule out a port in another language.

## Check the destination

| Engine | What exists here | What to verify in the destination |
|---|---|---|
| ApxInf | [Porting workflow](../skills/enginetailor2apxinf/SKILL.md) and [Inkling implementation under review](https://github.com/infinigence/ApxInf/pull/284) | Trace the Rust model into the Metal kernel. Compare tokens, fallback counts, memory and latency with the shortcut enabled and disabled. |
| SGLang | [Server lifecycle and correctness checks](SGLANG-E2E-OPTIMIZATION.md) | Confirm the server imported your build. Check whether the sampler needs all logits, then replay the same requests with a negative control and paired measurements. |
| vLLM | [Decode and TTFT measurement script](../scripts/measure_vllm.py) | Identify the active runner and sampling path. Check output parity separately before comparing latency at the same concurrency. |

The [ApxInf weight setup](https://github.com/qhy991/apxinf-metal/blob/52e34044737bd223814e5bd9a30a813b8bc93280/crates/apxinf-model/src/metal_inkling2/weights.rs#L795-L809)
uses a Q6 screen with an L2 error bound by default and retains Q8 as an
option. The PR reports matching output hashes on four serving prompts. That
checks the port as a whole; it does not isolate the speedup from switching
the screen. Neither SGLang nor vLLM has a measured port of this change here.

## Decide whether to keep the change

Pin the engine revision, model weights, hardware, precision, prompts, output
lengths and concurrency. Record the target's baseline before editing it.
Then switch only the proposed change on and off in alternating order. Check
that the optimized code actually ran. Compare full outputs and report TTFT,
decode time per token, throughput and peak memory separately.

Repeat with a cached prefix and a mixed-length batch if the service supports
them. A per-request cache or scheduler bug may appear only when requests
share a worker. If a required check fails, keep the original path and record
the failing input. See [serving checks](../skills/enginetailor-e2e-pipeline/references/post-migration-serving-stage.md)
for the specific state and batching tests.
