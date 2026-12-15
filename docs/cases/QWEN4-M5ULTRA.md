# Qwen4-35B-A3B-FP8 on Mac Studio

Fusing two parts of sparse attention reduced decode time in all five paired
runs. The difference depended on context length: 0.56% at 1,024 input tokens
and about 4.8% at the two longer lengths.

The native FP8 engine took **8.460 ms/token**, compared with **13.543 ms/token**
for the frozen oMLX 0.8.2 baseline.
That is **1.60×** the decode speed across the three input lengths.

The paired experiment
below isolates just the sparse attention change. Its baseline is the same
native engine with fusion off (8.773 ms/token), so the **3.56%** reduction
is already included in the comparison with oMLX. The engine and benchmark
are historical and are not included in the public release.

## What changed

The baseline selected attention blocks in several steps. The optimized
indexer combined query normalization, rotary position encoding, block scoring
and selection. It read BF16 keys directly and accumulated scores in FP32.
The attention kernel also applied the output gate before writing the result,
avoiding a separate pass over the output.

## Measurements

The Mac Studio had an M5 Ultra with 80 GPU cores and 96 GB of unified memory.
Both settings used MLX 0.32.4, resident weights, batch size one, greedy
decoding and a fresh KV cache for each request. Each request generated 128
tokens. Time per output token excludes the first token. Each run averaged
the three input lengths with equal weight.

| Input tokens | Baseline (ms/token) | Fused (ms/token) | Reduction |
|---:|---:|---:|---:|
| 1,024 | 8.272 | 8.226 | 0.56% |
| 4,096 | 8.929 | 8.492 | 4.89% |
| 16,384 | 9.093 | 8.661 | 4.75% |

The runs alternated which setting went first. The medians were **8.773**
and **8.460 ms/token**. The **3.56%** reduction is the median of the five
within-pair percentages, not the ratio of the two medians.

| Pair | First run | Baseline (ms/token) | Fused (ms/token) |
|---:|---|---:|---:|
| 1 | Baseline | 8.7835 | 8.4871 |
| 2 | Fused | 8.7908 | 8.4603 |
| 3 | Baseline | 8.7622 | 8.4507 |
| 4 | Fused | 8.7652 | 8.4653 |
| 5 | Baseline | 8.7728 | 8.4514 |

## Correctness and scope

The fused path matched the reference top-1 token at all 384 tested positions.
Five free-running comparisons also produced identical output bytes: three
greedy continuations, a long-context retrieval prompt and a control without
the requested information. Peak memory was 64.36 GB for both settings.

The campaign accepted the change as `ENABLE`. It did not clear the higher
`WIN` threshold. These measurements do not establish a gain in time to first
token, concurrent serving throughput or a separate runtime port.

The native experiment used the Qwen4 compatibility code from
[oMLX 0.8.2](https://github.com/jundot/omlx/tree/v0.8.2) and
[MLX](https://github.com/ml-explore/mlx/tree/v0.32.4).

The original workload and per-run evidence are archived privately.
