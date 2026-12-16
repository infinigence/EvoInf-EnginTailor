---
name: enginetailor-profiling
description: >-
  Choose and run enginetailor/EngineTailor profiling tools for inference bottlenecks on the tip
  path. Use before coding a speedup, when citing headroom, when deciding between
  wall gap, op-role, timeline (nsys), and kernel (ncu) evidence, or when starting
  a fresh campaign from `base` where the Qwen3-lane tools do not exist yet —
  including Chinese asks like "先 profile", "瓶颈在哪", "该用 nsys 还是 ncu".
  Also covers per-operator wall-clock decomposition on a lazy or intentionally
  overlapped engine (GPU+ANE, multi-stream) where a timeline profiler cannot see
  the split — the four-mode P/W/A/S method.
---

# enginetailor-profiling

**Goal:** pick the right altitude, run a command that exists *in your worktree*,
and name the bottleneck in `RESULT.md` before changing kernels.

`orchestrate/spawn.sh` sends every worker here first. The **ladder** below is
universal. The **tools** are not — see §2 before typing a command.

## 1. Decision tree — the altitude ladder

```text
Is wall >> GPU-busy (host sync / launch / Python)?
  ├─ YES → wall-vs-GPU tool for your lane
  │         (close sync / CUDA-graph before chasing ops)
  └─ NO ─► Need which *op role* eats GPU-busy + roofline headroom?
             ├─ YES → op-role attribution + `python -m enginetailor.roofline`
             └─ NO ─► Need system timeline (streams, memcpy, graph, idle gaps)?
                        ├─ YES → skill nsys-enginetailor (Nsight Systems)
                        └─ Kernel-internal (occupancy / stalls / roofline)?
                             └─ YES → skill ncu-report-skill (Nsight Compute)
```

For a **lazy / deliberately overlapped** engine (two compute units, async eval),
the timeline tools cannot divide the wall clock. Go to **§4b** (four-mode
in-process decomposition) instead of forcing a per-op sync trace.

Never start with ncu on the full engine. Never claim a WIN without naming the
measured share you attacked.

## 2. Availability — `base` strips most of these

For operator/layer task preparation, follow `docs/OPERATOR-TASK-DESIGN.md`
from the repository root. On Metal, use a pinned available Metal collector/skill
through the existing trusted executor; the Nsight ladder below names CUDA tools.
Capture and replay share the measurement lease. Preserve lazy execution boundaries
and report tool startup, valid capture, parsed export and attribution separately.
An installed host skill or nonempty trace does not establish worker access or a
usable profile; missing service capabilities require preparation, not bypass.

The projection (`base-manifest.exclude`) strips family-bound tooling, because
those modules eager-import Qwen3 and would break `python -m enginetailor.smoke` on
base. This skill ships **in** base, so read this table before assuming a
command exists:

| tool | in `base` | notes |
|---|---|---|
| `python -m enginetailor.roofline` | **yes** | `calibrate` writes measured peaks to `runs/calibrate/`; falls back to NOMINAL (CALIBRATION §2) and always says which |
| `enginetailor.harness` (the `Op`) | **yes** | reference / variants / make_inputs / check / bench — op-level filter on any target |
| `python -m enginetailor.smoke` | **yes** | structural floor |
| `enginetailor.models.llama.bench`, `gate_llama`, `gate_llama_hf` | **yes** | the one reference family; copy its shape for a new target |
| `enginetailor.perf_metrics` | **yes** | analytical MFU / EffBW — **decode bytes assume the Qwen3-4B footprint**, re-derive for another model |
| `scripts/tip_board.sh` | **yes** | L1/L2/L3 ladder driver |
| `python -m enginetailor.models.qwen3.profile` | **no** | Qwen3-4B dense lane only (hard-imports `Qwen3`) |
| `python -m enginetailor.models.qwen3.profile_ops` | **no** | same lane |
| `enginetailor.models.qwen3.bench_pp_tg`, `bench_graph`, `tip_agree` | **no** | same lane |
| `scripts/use_anchors.sh` | **no** | RTX 5070 / WSL2 machine-local |

**On a fresh `base` campaign the ladder is unchanged; you build the rungs.**
Start at op-level with `Op` (reference + variants + bench, seconds on CPU) and
`enginetailor.roofline --calibrate` for this box's real peaks. Wall-vs-GPU and op-role
attribution for *your* family are things the campaign creates — model them on
the Qwen3 lane's `profile.py` / `profile_ops.py` on `main`, do not import them.

## 3. Environment — from the target, never from this file

Earlier revisions of this skill pinned one SM100 box. Live campaigns span at
least four path roots and several accelerators, and this file is rsynced into
every worker worktree — so a hardcoded env is wrong for most readers.

Take the environment from, in order:

1. the **task contract** (`.task-contract.json` / `TASK.md`) — `ENGINETAILOR_MODEL_DIR`,
   conda env, `TMPDIR` are dispatch-time facts;
2. the campaign's `.manager-directive.txt` when running under a manager;
3. on `main`, `targets/<target>.env` — `ENGINETAILOR_TARGET`, `ENGINETAILOR_SM`, `ENGINETAILOR_CUDA_TAG`
   and the box's static runtime facts (`targets/common.env` for shared
   defaults). **These are stripped from `base`** (`targets/*.env` is per-target
   state); a fresh campaign writes its own and records it in the contract —
   see `targets/README.md`, which does ship in base.

Verify before measuring, never assume:

```bash
python scripts/probe_vendor_env.py --require --out runs/<slug>/vendor-env.md
```

## 4. Tools — Qwen3 dense lane (`main` only)

| Tool | Command | Answers |
|---|---|---|
| Wall vs GPU | `python -m enginetailor.models.qwen3.profile [n_tokens]` | Host-sync / launch gap |
| Op roles + roofline | `python -m enginetailor.models.qwen3.profile_ops --regime both` | Which role; recoverable share |
| Calibrate peaks | `python -m enginetailor.models.qwen3.profile_ops --calibrate` | Box-specific HBM/TF peaks |
| Draft next TASK | `python -m enginetailor.models.qwen3.profile_ops --emit-task` | Writes task draft; does not spawn |
| Roofline helper | `python -m enginetailor.roofline` | Bound class math (**base-safe**) |
| Benches | `python -m enginetailor.models.qwen3.bench_pp_tg`, `bench_graph`, … | e2e numbers for RESULT |

Artifacts usually land under `runs/profile/<slug>/`. Prefer citing those paths.

Other cells own other authorities and other benches — `enginetailor.models.qwen35.gate`,
`gate_oasis`, `gate_pi05`, `gate_flux_vae`, `gate_omdepth`, … Read the cell's
registered gate in `orchestrate/gate_registry.py`; do not reach for the Qwen3
lane by habit.

## 4b. Per-operator decomposition on a lazy, overlapped engine

Full method lives in the Metal skill: **[`metal-profile-report`](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/skills/metal-profile-report/SKILL.md)**
(section "Decompose an overlapped MLX engine in-process"). Load that skill when the
engine deliberately overlaps two compute units (GPU + ANE, or two streams) and
evaluates lazily, so a timeline trace cannot divide the wall clock.

In short: run four modes in one process (**P** production / **W** hook control /
**A** only-accelerator / **S** serialized) in a symmetric order, price the hook
overhead, declare the disjoint top-level bucket set, keep the overlap as its own
row, and publish the unattributed remainder instead of normalizing it away.

## 5. What to write in RESULT (EVIDENCE)

1. Tool + command + shape (B, T, bf16/fp8, graph on/off).
2. Top 1–3 roles or kernels by **GPU-busy share** (or wall gap ms).
3. Recoverable headroom if from `profile_ops` / roofline — and whether the peak
   it divides by was **measured** on this box or NOMINAL.
4. Why this lever (not a different one).

## 6. From profile to a bench claim — the e2e ladder

Profiling names the bottleneck; it never accepts a win. Turn a headroom claim
into a latency number with the **metric ladder** (`docs/METRIC-CONTRACT.md`):

```bash
scripts/tip_board.sh --level L1 --cell 2 --dtype fp8       # primary only
scripts/tip_board.sh --level L2 --cell 3 --dtype fp8 --gate # + guardrails + gate
scripts/tip_board.sh --level L3 [--vs-sglang]              # full board (owner)
```

- Pick the **cell** from METRIC-CONTRACT §2 (1 decode / 2 prefill / 3 batched
  prefill / 4 batched decode); the runner drives the canonical benches and
  writes `runs/tip-board/<ts>/{results.json,table.md}`. Docs: `scripts/tip_board.md`.
- fp8 accuracy razor: also run `python -m enginetailor.models.qwen3.tip_agree --vs-tip` (candidate
  stage-1 ≥ tip's, still ≥98%). Neither replaces the cell's registered gate.

## Related skills / docs

- [`enginetailor-acceptance`](../enginetailor-acceptance/SKILL.md) — read the gate; margin
  before you build; broken candidate vs miscalibrated bar
- [`nsys-enginetailor`](../nsys-enginetailor/SKILL.md) — timeline capture for enginetailor
- `ncu-report-skill` — single-kernel NCU on SM100
- `docs/METRIC-CONTRACT.md` + `scripts/tip_board.sh` — L1/L2/L3 e2e ladder
- `docs/BENCHMARK-METHODOLOGY.md` — timing contract; median-of-N, idle GPU
- `docs/OPTIMIZATION-FLOOR-checklist.md` — when profiling sits in the campaign
- `recipes/INDEX.md` — do not re-fight ANTI without a precondition flip
- recipe `measure-component-ceiling-before-optimizing` — the back-out that §4b
  exists to check; use it to choose a direction, never to publish a share

## Non-negotiables

- Do not edit oracle / gate judges to make profiles look better.
- Op microbench green ≠ accept; the cell's **registered gate** is acceptance.
- Under CUDA graph: prefer GPU-time / nsys node stats over naive wall for
  launch-count stories (launch cuts are often sub-linear).
- A roofline share divided by a NOMINAL peak is a hypothesis, not headroom —
  say which you used.
- A component share you did not decompose is a hypothesis too: a back-out from a
  gain (`share ≈ gain ÷ lever maximum`) assumes the lever converts its full
  potential. Measured counterexample: 12% predicted vs 52.1% actual (4.3×).
