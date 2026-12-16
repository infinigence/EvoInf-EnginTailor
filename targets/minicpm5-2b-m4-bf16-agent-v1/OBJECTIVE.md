# MiniCPM5-2B agent workload on Apple M4

Measure the synchronous end-to-end latency of the BF16 candidate against
the public baseline on the same Apple M4 with 16 GiB of unified memory.
Use the [launch preset](experiment.json) and [16 bilingual requests](agent-suite.json).
Start each request with fresh state, batch one, greedy non-thinking generation,
a 4,096-token context and at most 256 generated tokens. Stop at checkpoint EOS.
Preserve tool declarations, role order and multi-turn history.

Use the pinned environment and local snapshot. Run the registered stability
gate and its negative control, then review complete original and candidate
answers under the registered semantic protocol. Neither numerical agreement
nor a timing improvement alone establishes acceptance. Keep the reference
suite, generation settings and oracle fixed.

Measure five repeats per request with the same device lock. Compare the
equal-category geometric mean of the per-case median latencies. Report TTFT,
decode cost and peak memory alongside the per-case results. Retain the public
implementation for rollback.

## Reproduction scope

The preset uses an existing model checkout once the family is integrated on
`main`. The minimal Llama base omits MiniCPM. Before dispatch, verify that the
semantic collector in the checkout accepts `minicpm-mlx`. The public collector
currently lacks that runtime, so full campaign acceptance remains pending.
For a separate DSpark delivery, follow the [DSpark guide](DSPARK-USAGE.md).
