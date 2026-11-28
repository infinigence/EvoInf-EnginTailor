---
name: nsys-enginetailor
description: >-
  Capture and interpret Nsight Systems (nsys) traces for enginetailor on NVIDIA SM100.
  Use for timeline classification — GPU busy vs idle, streams, memcpy, CUDA
  graph opacity, NCCL — before kernel-level ncu. Triggers: nsys, Nsight Systems,
  "有没有 overlap", "是不是 launch-bound", "timeline".
---

# nsys-enginetailor

**Altitude:** system timeline. Use **after** `enginetailor.models.qwen3.profile` / `enginetailor.models.qwen3.profile_ops`
when you need streams, memcpy, idle gaps, or graph-vs-eager shape — **before** ncu.

Sister skill: [`enginetailor-profiling`](../enginetailor-profiling/SKILL.md) (which tool first).
Kernel-local metrics: `ncu-report-skill`.

## When nsys is right

- Prefill/decode: is GPU busy ≥99% or are there host/launch gaps?
- One stream vs multi-stream / overlap claims
- Memcpy / D2D KV traffic class
- CUDA graph: outside-graph tails vs opaque `cudaGraphLaunch` body

## When nsys is wrong

- Inside one GEMM/attn kernel (occupancy, warp stall) → **ncu**
- Pure Python op ranking on eager path → `enginetailor.models.qwen3.profile_ops` first

## Capture recipe (enginetailor tip)

Take `ENGINETAILOR_MODEL_DIR`, the conda env, and `TMPDIR` from the **task contract**
(`.task-contract.json` / `TASK.md`), then `targets/<target>.env`, then the
campaign's `.manager-directive.txt` — not from this file. This skill is rsynced
into every worker worktree, and live campaigns span several boxes and
accelerators, so any env pinned here is wrong for most readers. See
[`enginetailor-profiling`](../enginetailor-profiling/SKILL.md) §3.

```bash
# environment already exported per the task contract / targets/<target>.env

OUT=runs/nsys/<slug>
mkdir -p "$OUT"

# Prefer short, steady-state windows. Warm graphs before capture when possible.
# Example: wrap a focused bench entrypoint (adjust to the TASK metric).
nsys profile \
  -o "$OUT/rep" \
  --force-overwrite true \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --duration 15 \
  python -m enginetailor.models.qwen3.bench_pp_tg --help
# Replace the python line with the actual one-shot bench the TASK defines
# (PP@4k/8k, B16×512, decode N tokens, etc.). Keep capture short.
```

Notes:

- First-run JIT / graph capture pollutes timelines — warm then profile, or use
  `--delay` if available on your nsys version.
- Under graph replay, many kernels collapse into `cudaGraphLaunch`; use
  **node/export stats** or sister reports under `runs/explore-8/nsys-*` as
  templates rather than inventing a new analysis stack every time.

## Prior art in this repo

Read before reinventing parsers:

- `runs/explore-8/nsys-fp8-prefill/` — B=1 FP8 prefill busy/idle/stream
- `runs/explore-8/nsys-decode/` — decode GEMM vs launch
- `runs/explore-8/SYNTHESIS.md` — how nsys fed STOP/PARK decisions

## RESULT evidence checklist

- [ ] busy% / idle ms (or “opaque graph body”)
- [ ] #streams; memcpy class if claiming KV/fuse wins
- [ ] Link to `.nsys-rep` or exported json under `runs/nsys/<slug>/`
- [ ] Explicit: escalate to ncu **only** if timeline says kernel-bound

## Golden rules

1. Classify with nsys; do not ncu-spray the whole model.
2. Steady state only.
3. Same shape as the SLA cell you claim (B, T, dtype, graph).
