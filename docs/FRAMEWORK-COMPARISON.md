# Framework performance comparisons

[简体中文](FRAMEWORK-COMPARISON.zh-CN.md)

This page collects traceable measurements, including cases where another framework is faster. Each table specifies its model, hardware, precision and timing boundary. There is no aggregate ranking across models or devices. Last audited: 2026-10-07.

| Model | Hardware | Comparators | Evidence status |
|---|---|---|---|
| MiniCPM5-2B | Apple M4, 16 GiB | MLX, SGLang, llama.cpp; supported quantization and DSpark configurations | October 5 historical anchors; October 6 EngineTailor refresh; October 7 DSpark public-entry measurements |
| Qwen3-0.6B | Apple M4, 16 GiB | MLX, SGLang, llama.cpp | New same-host measurements in this update |
| Qwen3-4B | NVIDIA SM100 | SGLang; additional historical vLLM records | Historical research source, not current-main qualification |
| Llama-3.1-8B-Instruct | NVIDIA SM100 | SGLang | Historical single-request and concurrent serving results |
| Qwen3.5-2B | RTX 5070 Laptop, 8 GiB | SGLang, Ollama | Historical results; mixed precision and prefill gaps remain explicit |
| GLM-5.2-FP8 | 8 × NVIDIA SM103 | SGLang | Separate research branch; speculative and non-speculative configurations differ |

## MiniCPM5-2B: natural answers, client timing

Sixteen real bilingual questions, greedy non-thinking generation, batch/concurrency 1, context 4096, at most 256 output tokens, fresh KV per request. Take each question's median over five rounds, then the geometric mean within each of four equally weighted categories and across categories. TTFT and completion are milliseconds; TPOT is milliseconds per token. Lower is better.

| Framework / mode | Precision | Date | TTFT | TPOT | Completion | Cases without new semantic regression |
|---|---|---|---:|---:|---:|---:|
| EngineTailor, `df295dd7` | BF16 | 10-06 | 291.91 | 54.30 | 1569.00 | 16/16 |
| EngineTailor, `1603e11f` | BF16 | 10-05 | 321.64 | 54.69 | 1630.90 | 16/16 |
| MLX | BF16 | 10-05 | 384.14 | 49.12 | 1555.62 | 16/16 |
| SGLang, official MLX path | BF16 | 10-05 | 324.46 | 53.36 | 1585.58 | 15/16 |
| llama.cpp | F16 converted from BF16 | 10-05 | 275.67 | 48.56 | 1436.74 | 15/16 |
| llama.cpp + DSpark | F16 converted from BF16 | 10-05 | 292.49 | 39.33 | 1167.90 | 15/16 |
| MLX | Affine Q4, group size 64 | 10-05 | 314.04 | 14.64 | 719.88 | 11/16 |
| SGLang, official MLX path | Affine Q4, group size 64 | 10-05 | 322.62 | 15.17 | 738.47 | 11/16 |
| llama.cpp | Q4_K_M | 10-05 | 307.60 | 17.77 | 773.77 | 13/16 |
| llama.cpp + DSpark | Q4_K_M | 10-05 | 300.05 | 47.09 | 1353.49 | 13/16 |

“Without new regression” compares full answers with the frozen originals; it is not factual accuracy. One natural Q4 answer has a single visible token: its TPOT is undefined, so that column includes 15 questions without substituting zero. Faster but shortened or incorrect answers are not equivalent-quality wins. Quantized rows describe deployment tradeoffs.

Historical peers were not rerun. Dates, dependencies and BF16/F16 differ, so table deltas cannot be attributed to one source change. Exact versions, fixed-64 diagnostics and per-case evidence are in the [October 6 report](../reports/minicpm-df295dd7-refresh/REPORT.md) and [original reviewed comparison](../campaigns/minicpm5-m4-agent-18h/continuation-24h/comparison-evidence/REVIEWED-REPORT.md).

### Latest DSpark delivery: internal engine timing

Exact delivery `df20140e26ea1ef0951747fa192a3891afa24845`, BF16, official five-layer drafter, seven proposals. These public-entry timings **exclude the HTTP client path above and must not be ranked directly against it**. Completion uses the category-weighted aggregate; TTFT/TPOT use medians of timed requests, another aggregation difference.

| Protocol | DSpark | TTFT ms | TPOT ms/token | Completion ms |
|---|---|---:|---:|---:|
| Natural EOS | OFF, default | 210.52 | 54.22 | 1569.50 |
| Natural EOS | ON | 223.04 | 34.12 | 1146.27 |
| Fixed 64-token diagnostic | OFF | 245.61 | 56.46 | 4048.21 |
| Fixed 64-token diagnostic | ON | 257.09 | 45.56 | 3585.02 |

ON reduces aggregate natural completion latency by 26.97% in this study, but increases TTFT and slows two Chinese retrieval cases; OFF remains default. The independently verified 67.85% source improvement compares two EngineTailor DSpark-ON implementations, **not SGLang or llama.cpp**. See the [complete case and evidence](experiments/MINICPM5-M4-DSPARK.md). The historically pinned SGLang version rejects DSpark on M4; unsupported combinations have no fabricated timing rows.

## Qwen3-0.6B: new measurements

Completed October 7 on the same M4: fixed qualified delivery `6d60bf84c949`, official BF16 weights `c1899de`; existing sixteen questions and frozen originals, natural EOS, at most 160 outputs, context 2048, one request, fresh caches, five rounds with a full-suite warmup per round. There are 320 measured and 320 warmup requests. All frameworks receive identical input token IDs with the same client timing and four-category aggregate. No samples were discarded.

| Framework | Precision | TTFT ms | TPOT ms/token | Completion ms | Confirmed without new regression / uncertain |
|---|---|---:|---:|---:|---|
| EngineTailor, qualified standalone engine | BF16 | 49.33 | 15.91 | 220.41 | 16/16, all identical / 0 |
| MLX | BF16 | 50.72 | 14.35 | 221.23 | 15/16 / 1 |
| SGLang, official MLX path | BF16 | 45.85 | 15.29 | 208.40 | 14/16 / 2 |
| llama.cpp, no draft | F16 converted from the same BF16 | 31.29 | 14.53 | 187.06 | 15/16 / 1 |

EngineTailor does not lead every metric: MLX has faster subsequent decoding; SGLang and llama.cpp have lower completion latency on these short answers. Output lengths differ slightly, so these descriptive gaps are not accepted source-level gains.

The original small model makes material factual errors. EngineTailor preserves all original answers. Peers add a destination claim on the Chinese station question; SGLang also omits the platform component on its English counterpart. These changes are marked uncertain rather than forced into equivalence. **16/16 is not factual accuracy.**

EngineTailor/MLX use MLX 0.31.2 and MLX-LM 0.31.3; SGLang source `734cf3cf` uses MLX 0.32.3 and MLX-LM 0.32.0; llama.cpp is b11400 / `0bb496d`. The first three backends rotate order; llama.cpp completes five subsequent rounds, not a four-backend interleaved pairing. Cold start, concurrent load and tail latency were not measured; five repetitions do not establish serving p99.

[Full report and reproduction](../reports/qwen3-m4-framework-20261007/REPORT.md), [aggregates and per-case variation](../reports/qwen3-m4-framework-20261007/summary.json), [full output pairs](../reports/qwen3-m4-framework-20261007/pairs.md).

## Qwen3-4B: historical SM100 research

The implementation was called `omoe`, EngineTailor's research predecessor. These July 2026 measurements use SGLang 0.5.15 and Torch 2.11. They do not qualify today's renamed or migrated source. PP is prefill; TG is decode; batch is 1. PP milliseconds are not serving TTFT.

| Precision / metric | Historical implementation | SGLang | Unit |
|---|---:|---:|---|
| BF16, TG, 4k context | 2.671 | 3.364 | ms/token |
| BF16, TG, 8k context | 2.805 | 3.800 | ms/token |
| BF16, PP, 4k input | 27.5 | 29.3 | ms |
| BF16, PP, 8k input | 62.1 | 64.2 | ms |
| FP8 configuration, PP, 4k input | 23.67 | 24.71 | ms |
| FP8 configuration, PP, 8k input | 52.95 | 54.92 | ms |

BF16 decode anchors are from July 20; later BF16 prefill source retained older comparator anchors. FP8 uses selected operators, not identical quantization implementations across frameworks. The original gate recorded 126/128; it does not supply every part of today's complete real-question protocol. [Original table and row provenance](../reports/framework-history-20261007/qwen3-sm100.txt). The [full historical board](../reports/framework-history-20261007/progress.txt) also preserves vLLM shape matrices; failed and missing entries are not valid rankings.

## Llama-3.1-8B-Instruct: historical SM100 research

| Historical workload / metric | Historical implementation | SGLang 0.5.15 | Unit |
|---|---:|---:|---|
| BF16, batch 1, PP 4k | 43.97 | 45.25 | ms |
| BF16, batch 1, PP 8k | 94.47 | 100.85 | ms |
| BF16, batch 1, TG 4k, historical same-day confirmation | 4.401755 | 4.385269 | ms/token |
| BF16, batch 1, TG 8k, historical same-day confirmation | 4.506246 | 4.489926 | ms/token |
| Concurrency 16, output throughput | 3464.8072 | 4171.2003 | tokens/s, higher is better |
| Concurrency 16, TTFT p50 | 70.4499 | 40.9917 | ms |
| Concurrency 16, TPOT p50 | 3.9790 | 3.4906 | ms/token |
| Concurrency 16, completion p99 | 646.4507 | 501.1119 | ms |

Serving rows are the valid July 28 LS19 board at source `e7a8ca34`: 20 seconds per round, at most 128 output tokens, five rounds. The research engine uses BF16 weights with selected FP8 decode projections; SGLang uses BF16. This is not a pure BF16 structural comparison. Weights came from the NousResearch mirror; shard-hash equivalence to the official checkpoint was not independently established. A later historical single-request check regressed to 4.910837/5.067751 ms/token; earlier near-parity does not describe that later source. Concurrent throughput and latency remain behind SGLang. [Full historical evidence and regression](../reports/framework-history-20261007/llama31-sm100.txt).

## Qwen3.5-2B: historical RTX 5070 Laptop research

| Configuration / metric | Historical implementation | SGLang | Unit |
|---|---:|---:|---|
| 4k decode, BF16 body + FP8 head versus FP8 peer | 91.4 warm / 89.2 cold | 88.73 | tokens/s |
| 4k prefill, BF16 on both sides | 8131 | 7864 | tokens/s |
| 4k prefill, expanded selective FP8 versus FP8 peer | 11025 | 16134 | tokens/s |

Decode is July 26 source `4c652e8`; BF16 prefill is July 25. Expanded selective FP8 is a separate opt-in configuration. Torch differs: 2.13 in the research engine and 2.11 in the peer. This does not establish full-stack FP8 equivalence; prefill still has a material gap. The unstable August 2 BF16 peer refresh was withdrawn and is excluded. Historical Ollama F16 observations of about 67–69 tokens/s versus a research ladder around 74–84 remain in the [original report](../reports/framework-history-20261007/qwen35-rtx5070.txt), with their original version boundaries.

## GLM-5.2-FP8: historical eight-SM103 research branch

September 17, 2026, same machine/container, full 78 layers, tensor parallelism 8, batch 1, CUDA graphs enabled, 1024 input and 1024 output tokens. SGLang 0.5.16, Torch 2.11, FlashInfer 0.6.15.post1.

| Configuration | TTFT ms | TPOT ms/token |
|---|---:|---:|
| SGLang, no speculation | 217.3 | 22.406 |
| Separate research implementation, MTP length 3 | 117.4 | 2.457 |
| Separate research implementation, MTP length 5 | 115.9 | 1.913 |
| Separate research implementation, MTP length 7 | 126.1 | 1.565 |

Algorithms differ, so the full gap is not a kernel-only improvement. The source reports teacher-forced 1024/1024 agreement, row-count-dependent free-running numerical divergence, and unresolved determinism at 10k context. Three real prompts have an additional old/new implementation comparison without a matching SGLang row. This branch is not a qualified current EngineTailor delivery. [Original report](../reports/framework-history-20261007/glm52-sm103-tp8.txt), [migration status](../migrations/research-branches-20261004/INDEX.md).

## Supplementary testing and missing coverage

- This update measures Qwen3-0.6B EngineTailor, MLX, SGLang and llama.cpp using existing weights/environments plus an F16 conversion, without runtime or acceptance-gate changes.
- MiniCPM5 peers reuse completed historical measurements. The latest DSpark API returns a complete result without native token streaming; internal timestamps cannot stand in for client arrival times. Its internal measurements remain separate.
- Refreshing SM100, SM103 and RTX 5070 results requires their hardware, weights, dependencies and exclusive resources. An M4 run cannot refresh those rows.
- No qualified comparable peer table was established here for Qwen3.5-122B, other GLM branches or incomplete model paths; see the [migration inventory](../migrations/research-branches-20261004/INDEX.md). Pi05, WallOSS, Oasis, FLUX VAE and OMDepth use action/image/other workloads, not language-generation TTFT/TPOT. Kimi currently has an operator gate, not a full-model throughput qualification.

Historical texts retain their exact original bytes as `.txt`; their internal relative references belong to the old archive. The [hash manifest](../reports/framework-history-20261007/manifest.json) and [archive policy](ARCHIVE.md) preserve provenance. These historical numbers are source-reported observations, not fresh independent hardware verification.
