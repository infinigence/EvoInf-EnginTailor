# Benchmark Methodology — enginetailor vs production engines

> Status note, 2026-07-14: the active substrate package is `enginetailor`. Older rows in
> this document were measured under the retired `mini_engine` name on SM103 and
> remain historical evidence only. Current shape-sensitive claims should be
> recorded through `scripts/bench_progress.sh --matrix`, which writes explicit
> `batch/input_len/output_len` metadata to `docs/progress.jsonl`.

**Purpose.** Define a defensible, reproducible comparison of `enginetailor` against
production inference engines (vLLM, SGLang, Mini-SGLang) on one `(model, hardware)`
target, with the environment baselines, exact measurement commands, current
results, and — critically — an honest audit of what the suite does and does **not**
yet cover.

**Target.** Qwen3-4B (bf16) · NVIDIA SM103 SXM6 AC (sm_103) · single node, single GPU.

All numbers here are **measured** on 2026-07-13 on an idle GPU. No estimates.
Where a number is historical/stale it is marked as such.

---

## 1. Hardware baseline (shared by all engines)

| item | value |
|---|---|
| GPU | NVIDIA SM103 SXM6 AC (sm_103) |
| GPU memory | 268 GiB (275040 MiB) |
| driver | 610.43.02 |
| CUDA toolkit (nvcc) | 13.2 (V13.2.78) |
| CUDA (torch build) | 13.0 (cu130) |

## 2. Software environment baselines (per engine)

Each engine runs in its own conda env; they are **not** on a common software stack
(see §3 caveat).

| | **enginetailor** | **vLLM · SGLang** | **Mini-SGLang** |
|---|---|---|---|
| conda env | `enginetailor` | `enginetailor-anchors` | *(none — not installed)* |
| python | 3.12.13 | 3.12.13 | 3.12.13 ¹ |
| **torch** | **2.13.0+cu130** | **2.11.0+cu130** | **2.9.0+cu130** ¹ |
| triton | 3.7.1 | 3.6.0 | unknown |
| flashinfer | 0.6.14 | 0.6.12 | unknown |
| engine version | `main` @ `6a4839a` | vLLM 0.25.0 · SGLang 0.5.15 | minisgl 0.1.0 ¹ |
| transformers | none (no HF runtime dep) | 5.12.1 | unknown |
| **status** | ✅ tested 2026-07-13 | ✅ tested 2026-07-13 | ❌ **not installed** |

¹ Historical values from a prior `docs/progress.jsonl` row; the env that produced
them no longer exists and the numbers are **not reproducible** as of 2026-07-13.

## 3. Caveats — state these in any external comparison

1. **The environments are not controlled.** Three different torch versions across
   the comparison (2.13 / 2.11 / 2.9), with different flashinfer/triton. Same GPU,
   driver, and CUDA toolkit, so the comparison is fair on **hardware** but is not a
   clean-room A/B on the **software stack**. A torch/flashinfer delta can move
   latency by a few percent — i.e. within the current enginetailor-vs-anchor gap.
2. **Mini-SGLang is not currently benchmarkable.** It is not installed in any env
   and needs its own (torch-2.9) environment to reinstall. Any Mini-SGLang number
   in older docs is stale.
3. **No cross-engine correctness control yet** (see §7). enginetailor has a
   teacher-forced top-1 gate; the anchors are trusted to be correct but are not
   verified to emit valid/matching output in this harness.

## 4. Workload / shapes

| parameter | value(s) tested | note |
|---|---|---|
| model | Qwen/Qwen3-4B | bf16 weights, local HF cache |
| precision | bf16 | weights + activations + KV |
| input length | **64** (only) | ⚠ single shape — see §8 |
| output length | **256** (only) | ⚠ single shape — see §8 |
| batch size | **1** and **64** (anchors); 1/4/16/64 (historical enginetailor/mini_engine rows) | ⚠ sparse curve — see §8 |
| sampling | greedy (temperature 0) | `ignore_eos=True` to force full output length |

## 5. Measurement methodology (exact, per engine)

**enginetailor** (`enginetailor` env, from repo root):
```bash
python -m enginetailor.models.qwen3.gate 128                # acceptance gate: top-1 + regressions + B=1 decode timing
python -m enginetailor.models.qwen3.bench_matrix --batch 1,16,64 --shape 64:256,2048:64 --prefill-len 64,128,256,2048
scripts/bench_progress.sh --matrix     # append multi-shape enginetailor + anchor rows to progress
```
Decode metric = CUDA-graph replay, median of 5. Correctness = teacher-forced
top-1 ≥98% vs the bf16 reference oracle (`gate`), re-verified independently.

**SGLang 0.5.15** (`enginetailor-anchors` env; requires `ninja` on `PATH` for flashinfer JIT):
```bash
export PATH=$HOME/miniconda3/envs/enginetailor-anchors/bin:$PATH
python scripts/measure_sglang.py --model <Qwen3-4B> --batch {1,64} --input-len 64 --output-len 256
```
Reports "Prefill latency" and "Decode median latency" (its own one-batch harness).

**vLLM 0.25.0** (`enginetailor-anchors` env; `scripts/measure_vllm.py`):
```bash
python scripts/measure_vllm.py --model <Qwen3-4B> --batch {1,64} --input-len 64 --output-len 256
```
`enforce_eager=False` (CUDA graphs on), `gpu_memory_utilization=0.5`. Requires a
one-symbol shim: vLLM 0.25 imports `NamespaceTool` (removed in openai 2.6); the
script stubs it — non-invasive, no installed package modified. `ms/step = wall /
256`; at batch=1 prefill is <0.5% of that, so it ≈ pure decode.

**Mini-SGLang:** ❌ not runnable (not installed).

## 6. Results (measured 2026-07-13, idle GPU)

| scenario | metric | vLLM | SGLang | **enginetailor / historical mini_engine** | Mini-SGLang |
|---|---|--:|--:|--:|--:|
| batch=1 decode | ms/tok | **2.41** | 2.51 | 2.58 | — (stale 2.58) |
| batch=1 decode | tok/s | 415 | 398 | 387 | — |
| batch=64 decode | ms/step | **2.99** | 3.25 | 3.74 | — |
| batch=64 decode | agg tok/s | **21,379** | 19,716 | 17,114 | — |
| prefill (in=64) | ms | — ² | **4.10** | 6.6 | — |

Historical batched throughput curve: B=1 → 363, B=4 → 1,261, B=16 → 4,944,
B=64 → 17,114 tok/s.

² vLLM isolated prefill not separately extracted by `scripts/measure_vllm.py` (it times
end-to-end decode).

**Read:** near-parity on batch=1 decode (historical row −3% vs SGLang, −7% vs vLLM);
the gap widens under batching (−13% vs SGLang at B=64) and on prefill (−60% vs
SGLang). The historical row leads on none.

## 7. Correctness / accuracy

- **enginetailor:** teacher-forced top-1 agreement ≥98% vs its own bf16 reference
  oracle, every measured config (`gate` = GATE PASS), plus a "Paris" probe,
  batched-rows-identical, and prefix-cache-identical regressions, and a negative
  control that must convict a broken kernel.
- **vLLM / SGLang:** assumed correct (production releases); **not** independently
  verified in this harness.
- **Gap:** no cross-engine token-level agreement check. A minimal control (same
  greedy prompt → compare first N tokens across engines) is recommended.

## 8. Coverage audit — what this suite does NOT yet cover

| dimension | status |
|---|---|
| batch=1 decode latency | ✅ (mini-SGLang missing) |
| high-batch throughput (B=64) | ✅ (mini-SGLang missing) |
| prefill / TTFT | ⚠ partial (vLLM missing) |
| **latency–throughput curve** (B∈{1,4,16,32,64,128,256}) | ❌ anchors only at 1 & 64 |
| **long context** (in∈{1k,2k,4k}, decode w/ long KV) | ⚠ partial: `python -m enginetailor.models.qwen3.bench_pp_tg` covers PP + TG@depth at **3k/5k/8k** for enginetailor (+ optional SGLang); >8k not in default task |
| output-length variation | ❌ (only 256) |
| **cross-engine correctness** | ❌ |
| real serving (variable concurrency, TTFT+ITL @ latency SLA) | ⚠ partial: single-stream real prompt via `python -m enginetailor.models.qwen3.bench_serving_metrics` (War and Peace → 1000-word article); no concurrency SLA yet |
| Mini-SGLang (any scenario) | ❌ not installed |

**Assessment:** the suite covers **2 of ~6 primary evaluation dimensions** well
(single-stream latency, one high-batch throughput point). It is **not yet
sufficient** for a rigorous external claim.

### Recommended additions (minimum, for a credible suite)
1. Reinstall Mini-SGLang (own torch-2.9 env) **or** formally drop it as a baseline.
2. **Batch sweep** {1,4,16,32,64,128} for all engines → the latency-throughput
   curve (the single most important serving chart). ~30 min.
3. One **long-context** point (in=2048, out=256) for all engines.
4. A **cross-engine correctness** sanity check (greedy, compare first N tokens).
5. Align environments (ideally a common torch) or state the mismatch explicitly.

## 9. Reproduce

```bash
# enginetailor (enginetailor)
conda activate enginetailor
python -m enginetailor.models.qwen3.gate 128
python -m enginetailor.models.qwen3.bench_matrix --batch 1,16,64 --shape 64:256,2048:64 --prefill-len 64,128,256,2048
scripts/bench_progress.sh --matrix

# anchors (enginetailor-anchors) — ninja must be on PATH
export PATH=$HOME/miniconda3/envs/enginetailor-anchors/bin:$PATH
python -m sglang.benchmark.one_batch --model-path <Qwen3-4B> --batch-size 1 \
  --input-len 64 --output-len 256 --dtype bfloat16 --mem-fraction-static 0.5
python scripts/measure_sglang.py --model <Qwen3-4B> --batch 1 --input-len 64 --output-len 256
python scripts/measure_vllm.py --model <Qwen3-4B> --batch 1 --input-len 64 --output-len 256
```
Ledger: `docs/PROGRESS.md` / `docs/progress.jsonl`. Prior calibration:
`docs/CALIBRATION.md`. Leadership summary: `docs/LEADERSHIP-BRIEF.md`.

### Seal externally stored evidence

Large experiment outputs stay outside Git, but the repository must contain a
schema-v1 manifest with canonical absolute paths, byte sizes, and SHA-256
digests. Build it on the machine that owns the external artifact root:

```bash
python -m orchestrate.external_evidence build \
  /absolute/path/to/experiment \
  runs/<slug>/evidence/EXTERNAL-ARTIFACTS.json
```

CI can validate the manifest without mounting the external filesystem:

```bash
python -m orchestrate.external_evidence verify \
  runs/<slug>/evidence/EXTERNAL-ARTIFACTS.json
```

Before archiving or publishing a result, the source machine must also verify
the actual bytes:

```bash
python -m orchestrate.external_evidence verify \
  runs/<slug>/evidence/EXTERNAL-ARTIFACTS.json --verify-files
```

The byte check rejects missing files, symbolic links, size drift, digest drift,
duplicate paths, and paths outside the declared artifact root.

## 10. Analytical MFU / Effective BW (estimated)

The progress WebUI and new ledger rows attach a `perf_estimate` block so enginetailor /
SGLang / vLLM can be compared on **utilization**, not only latency. These are
**analytical estimates** (`enginetailor/perf_metrics.py`, `version=v1-estimated`):

| field | definition |
|---|---|
| `model_flops` | Qwen3-4B GEMM + attention FLOPs for the timed unit |
| `estimated_bytes` | bf16 weight footprint (8.823 GB) + KV / attn activation lower bound |
| `mfu` | `model_flops / elapsed_s / measured_bf16_peak_FLOP/s` |
| `effective_bw_gbs` | `estimated_bytes / elapsed_s / 1e9` |
| `bw_utilization` | `effective_bw / measured_HBM_BW` |

Peaks come from `runs/calibrate/{sm100,sm103}.json` (measured STREAM / large GEMM),
not datasheet nominals. Decode uses mean context `input_len + (output_len−1)/2`.

**Not** Nsight / CUPTI DRAM counters. Prefill and large-batch Effective BW are
lower-bound proxies (activation reuse / cache effects are ignored). Values above
100% BW util are left uncapped — they signal the estimate under-counts traffic or
the timer includes non-HBM work, not hardware oversubscription.

_Last updated 2026-07-16 · PP/TG@depth ≤8k via `bench_pp_tg` · real-prompt TTFT/TPOT/TPS · MFU/BW estimates · prior SM103 methodology numbers unchanged._
