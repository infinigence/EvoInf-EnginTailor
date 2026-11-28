---
id:          hybrid-prefill-attention-trtllm-sm100
op:          attention.prefill
technique:   kernel-substitution
bottleneck:  compute-bound
hardware:    2x SM100 sm_100 TP2
regime:      Qwen3.5 hybrid attention, B=1 long-context prefill
verdict:     CONDITIONAL
effect:      versus Triton, 1K -44.11% (reject), 8K +19.40%, 32K +95.07%; within the isolated TRT-LLM service, chunk 32768 adds a bracketed +1.43%; default Triton chunk 32768 adds +12.98% at 32K, and sparse graph buckets halve its capture time
evidence:    exact frozen B1 outputs at 1K, 8K, and 32K; seven-round chunk controls; exact seven-cell Triton matrices; same pinned source, checkpoint, and mapped runtime artifacts across each A/B
source:      campaign/qwen35-tp2-evidence-integration-20260810
date:        2026-08-10
preconditions: SGLang source 2a51dee179cb3ebde8cf54185017eba65217203a, FlashInfer 0.6.14, Qwen3.5-122B-A10B-FP8 a099dee7, TP2 SM100
failure-modes: 1K prefill regresses 44.11%; TRT-LLM chunk 32768 is flat at 8K and only qualified at B1 32K; using the global attention selector also changes decode; independent TRT-LLM process starts changed frozen B108 output and produced more than one wrong hash; request-time backend dispatch changed B108 for both page-size 16 and 32; prefill-only FlashInfer changed B108 and FA4 rejects SM100 head_dim=256 with seqused_q/seqused_k; a dense default-Triton 32K graph ladder adds 54 seconds and 4.43 GiB versus 16K; shared JIT caches can silently change binary identity
---

## Mechanism

Qwen3.5 mixes full-attention layers with linear-attention/GDN layers. On the
two-SM100 TP2 service path, the default MHA prefill backend was the limiting
part of long prefill. Selecting TRT-LLM MHA for prefill only nearly doubled
32K input throughput while leaving the GDN dispatch and decode backend on
their existing Triton paths. The same selector lost badly at 1K, so this is a
length-bucketed choice rather than a universal backend replacement.

Use the phase-specific SGLang launch option:

```text
--prefill-attention-backend trtllm_mha
```

Do not use the global `--attention-backend trtllm_mha` when the intended
change is prefill-only. The phase-specific option produced the same frozen
output hash as the baseline at every tested length, and the server
reported `decode_backend=triton, prefill_backend=trtllm_mha`.

## Qualification pattern

1. Seal the source commit, checkpoint manifest, canonical runtime-artifact
   paths, sizes, and SHA-256 values before starting either arm.
2. Run uncached exact-output requests at every intended prompt-length bucket.
3. Compare input-token throughput in the same environment. At 1K the median
   fell from `20228.30` to `11306.41` input tok/s, so retain Triton. At 8K it
   rose from `46928.78` to `56032.98`; at 32K it rose from `28990.10` to
   `56549.82` input tok/s.
4. Route only qualified long-prefill buckets to the option. A long-prefill win
   is not authority to change decode, short prefill, or the global default.

## Dynamic-dispatch closure

Do not implement this recipe by monkeypatching a live hybrid-attention backend
on each batch. A threshold-8192 dispatcher with page size 32 preserved the
frozen outputs and kept decode B1/B8/B32 within `+0.32/-0.26/-0.08%` while
improving 8K and 32K prefill by `18.61%` and `90.93%`. It nevertheless changed
the frozen B108 output on round 2. Repeating the B108 guard with page size 16
failed at the same point, while an unchanged Triton control passed all three
rounds at `2696.70 tok/s` median.

The safe deployment boundary is therefore process-level opt-in before server
launch, with request classes routed to separate long-prefill and decode
instances. Page size is a tuning lever, not a correctness repair, and passing
low decode batches is not sufficient authority for B108.

## Alternative-backend closure

A later phase-specific screen left decode on Triton while testing other
prefill backends. FlashInfer changed the frozen B108 output during warmup, and
FA4 could not start because its SM100 implementation does not support
`head_dim=256` with `seqused_q/seqused_k`. These are not slower substitutes;
they are currently unqualified. The TRT-LLM MHA process opt-in above remains
the only exact explicit full-attention prefill selector for this provider.

## Chunk sizing inside the isolated service

For B1 32K only, extending both the chunk and max-prefill limit to 32768 avoids
the default 16K split and produced a small repeatable gain:

```text
--chunked-prefill-size 32768 --max-prefill-tokens 32768
```

The initial exact screen measured `56190.421 -> 57038.873 input tok/s`
(`+1.51%`). A seven-round process-restart bracket measured the 32K candidate
at `57073.580` versus control-before `55925.980`, control-after `56453.850`,
and pooled controls `56267.842`: `+2.05%`, `+1.10%`, and `+1.43%`.

Do not apply this at 8K (`-0.16%`) or use the larger chunk as a reason to widen
the service. A Triton process remained exact at B108, while three independent
TRT-LLM starts all changed B108 and emitted two different wrong hashes. The
qualified unit remains a separate process receiving only B1 32K prefill.

## Default-Triton 32K-heavy service class

Chunk size is provider-specific. On the default Triton prefill backend, setting
both chunk and max-prefill to 32768 avoided the two-part 32K request and gave a
much larger repeatable gain than it did inside TRT-LLM. A seven-round bracket
measured `32777.680` input tok/s versus controls `29014.200` and `28995.094`,
or `+12.98%` against pooled controls. A fresh seven-cell matrix remained exact;
decode B1/B8 and prefill 8K stayed within one percent, while 32K repeated at
`+12.99%`.

This is not a faster replacement for the isolated TRT-LLM route, which remains
near 57K input tok/s. It is the exact option for a Triton service class that
must include B1 32K or mixed traffic without switching the attention provider.
The dense automatically generated graph ladder has a real deployment cost:
prefill capture rose from about 49 to 103 seconds and graph memory from 5.44 to
9.87 GiB, although usable KV capacity and maximum running requests stayed flat.

## Sparse graph composition

When the Triton 32K chunk is selected, keep all normal graph buckets through
16384 and add only 32768. This removed 31 unused intermediate buckets, reduced
capture from `102.83` to `49.15` seconds, and reduced graph memory from `9.87`
to `8.72 GiB`. The complete seven-cell matrix remained exact, and every median
was within one percent of the dense-32K launch, including 32K at `-0.09%`.

Do not delete arbitrary graph buckets by analogy. The sparse ladder is safe
because it preserves every registered workload bucket and was re-qualified as
a full process; graph shape remains part of the numerical service contract.
