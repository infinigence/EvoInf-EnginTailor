---
name: enginetailor-attainable-roofline
description: >-
  Calibrate an honest, shape-aware and dispatch-aware attainable hardware
  roofline (CUDA and Apple Silicon MLX/MPS) and build a conserved 4-bucket
  headroom_ledger.json consumable by `campaign advise --headroom`. Replaces
  naive datasheet or single-anchor byte rooflines, catches GPU-busy 99% false
  saturation, and separates execution-efficiency headroom from algorithmic work
  reduction / constraint tax. Use whenever asking how close a model is to
  hardware limits, whether further optimization is worth it, or before claiming
  saturation. Chinese asks: "硬件压榨到极限了吗", "可达 roofline", "还有多少
  优化空间", "GPU-busy 99% 是不是见顶了", "headroom 账本".
---

# Attainable Roofline & Hardware Saturation Accounting

Never judge hardware saturation from a vendor datasheet ("8 TB/s") or a single
naive `bytes / peak_bw` calculation. Real campaigns (Inkling-2 Stage 4,
MiniMax-H3, Qwen3-4B) repeatedly proved that naive byte rooflines mislead
agents in both directions:
- **False headroom**: sparse routed MoE experts and skinny GEMVs are
  parallelism- or dispatch-limited and cannot reach streaming bandwidth by
  construction.
- **False saturation**: `GPU-busy ≈ 99%` on a timeline only says *a kernel is
  occupying the queue*, not that it uses bandwidth or tensor cores efficiently;
  and a high roofline % on BF16/bit-exact hides massive **algorithmic work
  reduction** (MTP, sparse attention, quantization, adaptive caching).

Use this 5-step protocol to produce an honest, conserved `headroom_ledger.json`
that directly drives `python -m enginetailor campaign advise`.

---

## 1. Measure Dual Bandwidth Anchors + Matmul + Dispatch Floor ($t_0$)

Always measure peaks **on this exact machine** in the same capture/session:

```bash
# Auto-selects CUDA -> MLX -> MPS; writes dual RO/RW anchors + matmul + dispatch t0
python -m enginetailor.roofline calibrate --backend auto --out runs/calibrate
```

Why dual bandwidth anchors matter (lesson from Inkling-2 M5 Ultra):
- **Read-only reduction (`sum` / `rowsum`)** measures weight-streaming peak
  (e.g. 1094 GB/s on M5 Ultra) — the right anchor for weight-bound decode GEMVs.
- **Read+write streaming (`copy` / `triad` / `copy_neg`)** is often 10–20%
  lower (e.g. 937 GB/s on M5 Ultra) — the right anchor for elementwise, norm,
  KV-copy, and residual glue.
- **Dispatch overhead (`t0` in µs)**: tiny-op latency bounds short kernel
  chains (`t_floor = dispatches * t0 + bytes / BW`).

On Apple Silicon MLX, you can also capture `enginetailor.headroom.driver.achievable_rates()`
inside your trace driver (see `skills/metal-profile-report/references/headroom-report.md`).

---

## 2. Price Every Op Class at Its *Attainable* Floor (Not Naive Byte Floor)

For each major operator class (summing cleanly to GPU-busy, **never adding
overlapping parallel streams**):

1. Pick the right bandwidth anchor (`bw_anchor: "read_only"` vs `"read_write"`).
2. Pass exact `dispatches` count so fixed launch overhead `dispatches * t0` is
   included.
3. If an op class is **parallelism-limited** (e.g. small-batch routed MoE
   experts, small-head attention, fixed per-call ANE floor), measure a minimal
   synthetic microbenchmark of that exact shape on this box and supply
   `parallelism_floor_ms` explicitly.
   - *Inkling-2 concrete precedent*: routed MoE experts accounted for 41.5% of
     the naive byte floor, yet micro-measurement proved `w13 ≈ 26.1 µs + 1.87 µs
     × distinct_experts`, making their attainable floor much higher than
     `bytes / 1094 GB/s`. Pricing them against naive bytes hallucinated huge
     fake kernel headroom.

Use `enginetailor.roofline.classify_attainable(...)` or build a spec JSON and
run:

```bash
python -m enginetailor.roofline ledger \
  --spec runs/<slug>/headroom_spec.json \
  --peaks runs/calibrate/<device>.json \
  --out campaigns/<name>/evidence/headroom_ledger.json
```

Minimal `headroom_spec.json` shape:

```json
{
  "unit": "cycle",
  "reference_ms": 15.78,
  "gpu_busy_ms": 14.80,
  "idle_overhead_ms": 0.98,
  "constraint_tax_pct": 0.0,
  "constraint_note": "Token-identical greedy MTP-on; further cuts need precision/algorithm relaxation",
  "ops": [
    {"name": "routed_experts", "bytes": 3.852e9, "flops": 1.835e10, "measured_ms": 6.40,
     "dispatches": 120, "bw_anchor": "read_only", "parallelism_floor_ms": 6.20},
    {"name": "dense_gemv", "bytes": 2.988e9, "flops": 7.854e9, "measured_ms": 4.20,
     "dispatches": 96, "bw_anchor": "read_only"},
    {"name": "attention_and_glue", "bytes": 0.85e9, "flops": 2.1e9, "measured_ms": 4.20,
     "dispatches": 180, "bw_anchor": "read_write"}
  ]
}
```

On Metal MLX lanes that already use `enginetailor headroom`, you can feed the
exported report directly without converting:

```bash
python -m enginetailor headroom report ... --json campaigns/<name>/evidence/headroom_report.json
python -m enginetailor campaign advise --name <campaign> --headroom campaigns/<name>/evidence/headroom_report.json
```

---

## 3. Enforce Conservation: The 4-Bucket Headroom Ledger

Every ledger must satisfy exact conservation against the **untraced** reference
step/cycle:

```text
physical_floor_ms + kernel_excess_ms + idle_overhead_ms + unattributed_ms == reference_ms
```

| Bucket | Meaning | What lever attacks it |
|---|---|---|
| `physical_floor_ms` | Sum of attainable op floors under current algorithm & precision | **Cannot be beaten by kernel tuning alone** — only **Work Reduction** (quantization, MTP, sparse attention, adaptive cache, offline prep) lowers this |
| `kernel_excess_ms` | `gpu_busy_ms - physical_floor_ms` | Kernel optimization, tiling, fusion, memory coalescing, NAX/Tensor-Core utilization |
| `idle_overhead_ms` | Host late, submit→start drain, launch gaps, sync barriers | CUDA Graph / `mx.compile` scope, lookahead, command-buffer batching, async overlap |
| `unattributed_ms` | Residual mismatch between sum of buckets and untraced reference | **Diagnostic warning**: if `|unattributed| > 25%` (or `> 10%` near saturation), stop tuning and fix profiling first |

---

## 4. Check for "GPU-Busy 99% False Saturation"

High GPU occupancy/busy on `nsys` or `xctrace` **never proves hardware
saturation**:

- **CUDA**: Run `ncu` (`ncu-report-skill`) on the top 3 kernels. Check DRAM
  throughput %, SM tensor-pipe active %, warp stall reasons (long scoreboard /
  barrier / register spill). If GPU-busy = 99% but DRAM BW = 32% on a
  memory-bound kernel, you have massive `kernel_excess_ms`!
- **Metal (Apple Silicon)**: Because CLI `xctrace` counter profiles on macOS
  often omit bandwidth/limiter counters, validate efficiency by comparing
  in-process class ablations (or shader-timeline scaled by reconcile factor)
  against your measured `achievable_rates` + microbenchmarked attainable floor.
- **L2/SLC cache caveat**: If an op reports `> 100%` of HBM/unified-memory
  bandwidth, do **not** cap it or claim hardware oversubscription — it signals
  L2/SLC reuse or under-counted traffic; annotate it explicitly.

---

## 5. Quantify Constraint Tax (Work-Reduction Headroom)

Whenever `attainable_pct >= 80%`, always compute and record **`constraint_tax_pct`**
in the ledger — the estimated end-to-end speedup locked away by current
contract rules:

- **Precision lock** (strict BF16/FP32 vs FP8/INT8 weights or attention):
  estimate floor shift from halving weight bytes or doubling matrix TOPS.
- **Determinism lock** (Layer-E bit-exact vs perceptual/numeric gate): note
  which fused/approximate kernels are legally excluded.
- **Algorithm lock** (dense full steps vs MTP / TeaCache / 3D block-sparse):
  estimate step/token reduction factor.

When `attainable_pct` is high **and** `constraint_tax_pct >= 20%`, the honest
diagnosis is **Constraint-Bound (`PIVOT`)**, not "keep tweaking kernels".

---

## Never

- Never claim saturation using datasheet peaks or unmeasured `nominal` fallback.
- Never sum concurrent/overlapping kernel durations as additive headroom.
- Never compare a traced cycle directly against an untraced baseline without
  subtracting measured observer overhead (`traced - untraced`).
- Never report `attainable_pct` without checking whether the floor omitted a
  dominant work-reduction lever (`constraint_tax_pct`).
