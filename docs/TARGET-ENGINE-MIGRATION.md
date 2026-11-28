# Target engine migration

The separate research-branch conversion (`../migrations/research-branches-20261004/README.md`, not distributed)
pins current research branches and archived targets, materializes renamed source
closures outside the public checkout, and records static checks and outstanding
hardware obligations. It does not change the qualification status below.

Status: **code organization complete for the agreed model and adapter scope; full-model/GPU
qualification not performed**. The owner explicitly scoped these deliveries to
refactoring and focused CPU checks, without model downloads or performance runs.

| Family | Current code boundary | Record |
|---|---|---|
| Llama | independent SM103 BF16 B=1 target and legacy candidate bridge | [Llama implementation](LLAMA-TARGET-IMPLEMENTATION.md) |
| Qwen3 | independent BF16 B=1 subset, with explicit legacy portfolios | [Dense/VAE batch](MODEL-RUNTIME-REFACTOR.md) |
| Qwen3.5 dense | cache, candidate prefill and static decode separated; construction still shared | [Dense/VAE batch](MODEL-RUNTIME-REFACTOR.md) |
| Pi05 | candidate stage orchestration separated; network/reference stages retained | [Action/rollout batch](ACTION-ROLLOUT-REFACTOR.md) |
| Oasis | independent candidate denoiser/capture; full rollout stays in reference module | [Action/rollout batch](ACTION-ROLLOUT-REFACTOR.md) |
| WallOSS | contracts, reversible swaps and flow execution separated from public dispatch | [Action/rollout batch](ACTION-ROLLOUT-REFACTOR.md) |
| MLX | snapshot, contracts, variant declarations and session state separated from installation/measurement entry | [Final batch](REFACTOR-COMPLETION.md) |
| Qwen3.5 MoE | weights/state separated; shared frozen model math retained | [Final batch](REFACTOR-COMPLETION.md) |
| External providers / operator adapters | explicit runtime ownership, pins, input/output and gate scope | [Final batch](REFACTOR-COMPLETION.md) |

MLX, Qwen3.5 MoE and external-provider organization is included in the
[final delivery](REFACTOR-COMPLETION.md). Native targets and external adapters
retain their different execution and dependency contracts.
Qualified runtime publication remains separate from code organization.

This plan applies to the EngineTailor open-source tree inspected at
`8f99aac5d7f886cda2a33b5f6b53190b6e054de2` (release preparation, including the
module-layout and export fixes). The reference design is ENGINETAILOR
[`glm52-min@fd2df81e1` (archived)](ARCHIVE.md).
No GPU correctness, determinism or speedup result was produced by this review.

[docs/ARCHITECTURE.md](ARCHITECTURE.md) owns the organization policy. This file
owns the migration sequence and outstanding obligations. The
[Llama pilot design (中文)](LLAMA-TARGET-DESIGN.md) specifies the first target's
interfaces, state invariants, compatibility bridge and timing semantics. The
[source map](../enginetailor/models/README.md) owns navigation to current code.

## Findings that determine the plan

| Observation in the inspected tree | Consequence |
|---|---|
| Qwen3 `model.py` is 2,663 lines, with oracle, constructor options, prefill, batched prefill, static decode and batched decode; `graph_decode.py` adds 1,356 lines and `plan.py` 965 | Family packaging alone does not give an agent a bounded target implementation. Select a concrete workload before extracting a path. |
| Llama imports `qwen3.loader` in its gates/bench and `qwen3.graph_decode` in its model | Those Modules have shared consumers despite their family-local location. Deleting Qwen's package from a Llama closure is unsafe. |
| `runtime/host.py` constructs `Engine` from `serve_openai.py`; that file also owns HTTP integration and continuous batching | The current Host still depends on the protocol-facing Module. A usable engine construction Interface must be separated before claiming protocol-independent serving. |
| `orchestrate/exporter/profiles.py` includes Qwen's loader/graph in `_COMMON`, and retains the harness because selected ops import it | Export follows actual dependencies. A short target directory is not yet a minimal deployable closure. |
| `base-manifest.exclude` names old flat model files, while `base-manifest.paths` includes the relocated model packages | The manifest lock is internally explicit but the stated minimal-base policy is stale. Update projection policy and lock together after dependency ownership is resolved. |
| MLX's `runner.py` mixes runner/session logic and candidate recipes; Oasis still declares a `compile` variant whose VERDICT is STOP | Audit live portfolios against evidence. Archive a reconstructable diff before removing a rejected variant; check benchmarks and rollback requirements first. |

These are structural observations, not claims that the measured kernels are
slow or incorrect. The GLM report attributes its speedups to particular
execution changes; shortening Python source alone does not establish a gain.

## Decisions

1. **Keep one source tree.** Retain `enginetailor/models/<family>/`; add a target
   subpackage only for a materially different execution path. Do not introduce
   an `engines/` mirror or rename `enginetailor` during this migration.
2. **Keep the trusted oracle in place.** Extract candidate execution through
   the existing guarded Seam. Moving the reference is a separate infrastructure
   task, never a prerequisite for making the candidate readable.
3. **Keep the target forward explicit.** Factor weight preparation, cache
   ownership, capture and generation by responsibility. Avoid a new chain of
   per-operator wrappers or a universal model superclass.
4. **Share verification and proven implementation semantics.** A native dense
   LLM and an action/diffusion model can share evidence tooling without sharing
   generation state or numerical bars. Existing serving state stays in the
   shared executor/storage Modules behind the Host lifecycle Interface when
   that workload needs it.
5. **Use existing target/plan/export contracts.** Target README files link to
   authoritative contracts and receipts. A new target index is documentation,
   not a second runtime registry or configuration schema.

## Delivery order and acceptance

Each source-changing step is a separate bounded task, with a fixed dispatch
base and acceptance contract. Target execution changes enter through the
campaign/task lifecycle. Shared infrastructure work has its own review and
cross-consumer checks; it does not authorize editing a model on `main`.

| Stage | Concrete delivery | Evidence required before advancing |
|---|---|---|
| 0 — orientation | Concise README, existing detailed guide, actual source map, canonical target organization and this plan | Live links/modules resolve; no oracle, runtime, export schema or numerical claims changed; new documentation paths explicitly classified for base projection |
| 1 — standalone dependency ownership | Decide ownership of the checkpoint reader and shared B=1 capture/replay mechanism currently under Qwen; document retained dependencies. HTTP Engine extraction is not a prerequisite. | Existing Qwen/Llama consumers and callers work; graph/state and binding checks pass; exporter closures remain complete; no numerical semantics change |
| 2 — one complete Llama target | Pin Llama-3.1-8B/SM103 single-request precision and workload from an existing task; extract only its accepted candidate path, cache, graph and run entry | Independent guard → smoke → exact target gate; HF cross-check where required by the task; paired before/after timing under a declared noise/regression rule; clean-environment closure check |
| 3 — Qwen target paths | Apply the same organization to Qwen3-4B/SM100; isolate the single-request path and the serving workload where their state/schedule differs | Existing teacher-forced and batched/prefix regressions; serving admission/cancellation and workload tests where applicable; paired E2E measurements per target; no claim inherited from Llama |
| 4 — remaining workload types | Migrate each native hybrid, action, image or external-adapter target using the table below | Its own quality contract, independent reference and E2E benchmark; preserve existing upstream/environment provenance |
| 5 — projection and publication, per migrated target | Update guard/module registrations, tests, exporter inventories, base exclusions/lock and qualified target publication together | Projection inventory exact; projected tree loads; runtime package loads with unrelated families absent; task archive and final qualification bind the exact published source |

Stage 5 is checked for each completed target, not postponed until every model
has migrated. Tightening the global base first requires the stage-1 dependency
audit. Keep current published refs and artifacts reproducible while that work
is pending; do not regenerate them during a documentation review. Separate
engine construction from HTTP in the later serving migration, not as a
prerequisite for standalone Llama, whose gate/bench already bypass HTTP.

The Llama pilot is chosen for its smaller native model path and existing HF
cross-check. It is **not** an assumption that it is currently standalone.
Stage 1 explicitly resolves its Qwen dependencies before extraction. The
[pilot design](LLAMA-TARGET-DESIGN.md) bounds the shared graph extraction to
capture/replay; Qwen prefill and batched graphs remain with their consumers.

## Per-lane destination and verification

Names below describe responsibilities, not newly implemented modules or
registered target IDs. Reuse the stable target identity from each contract;
do not infer acceptance from this table.

| Current lane | Scope of its target implementation | Preserve / verify |
|---|---|---|
| Qwen3 | Separate concrete B=1 inference and multi-request serving schedules when state differs; share only proven primitives | Trusted `forward`, plan binding, teacher forcing, batched/prefix behavior, actual TTFT/TPOT or throughput contract |
| Llama | Small explicit prefill/decode path; jointly owned checkpoint/graph behavior after stage 1 | Registered oracle functions, HF agreement, output and metric definitions; serving support independently |
| Qwen3.5 dense | Language-only 2B path with both recurrent DeltaNet state and attention KV | Recurrent state reset, context behavior, selected BF16/FP8 path and RTX-specific dependencies |
| Qwen3.5 MoE | Separate native MoE target from the external SGLang TP2 provider | Expert/layout semantics and TP topology; native and external receipts must not be interchanged |
| Pi05 | Vision/prefix/action stages and the flow loop, with target graph preparation | Fixed noise/input protocol, action output quality, camera layout, flow steps, Orin-specific runtime |
| WallOSS | Explicit adapter to the pinned upstream model, preparation, graph execution and output conversion | Reversible substitutions, accepted executor identity, action quality, SM100 versus Thor qualification |
| Oasis | Target denoiser within the frozen rollout, including graph/constant lifetime | Noise sequence, temporal window, DDIM math, complete rollout quality; remove STOP compile from live portfolio only after archival audit |
| MLX | Exact model/revision/quantization and selected MLX execution path | Keep independent PyTorch oracle; separate benchmark fixtures and historical candidate staging from runtime; explicit lazy-evaluation timing |
| GLM-5.2 | External reference for this design; possible later separate integration | Not included in this release. Porting it needs its own target intake, dependencies, oracle and qualification. |

## First runtime task, made concrete

Before writing a candidate, choose the existing Llama task/evidence that fixes
revision, SM103 identity, precision, context lengths and metric. Pin a paired
regression criterion and budget in its compiled contract. This document does
not invent those numerical values from the family name.

The implementation change should:

- leave the trusted model functions, gate tolerances and measured interval
  unchanged;
- bind the currently accepted operations explicitly in the candidate forward;
- expose actual cache/graph lifetime and input/output behavior at the target
  entry while preserving each existing timed interval. The current Llama TG
  benchmark includes lazy capture on a fresh cache; warmed replay is a separate
  metric, not a replacement column;
- retain the old accepted implementation for the paired comparison and
  required rollback, then remove redundant runtime options only after the
  qualified replacement and archival record exist;
- update every machine consumer of changed paths: guard policy, gate registry,
  exporter profiles, module-layout checks, source inventories and live commands.

Use existing tests as contracts, not as a substitute for the real model:

- `tests/test_module_layout_is_consistent.py`: live entrypoints and source paths.
- `tests/test_execution_plan_runtime.py` and `test_backend_plan_binding.py`:
  immutable selection, legacy compatibility, graph and model construction.
- `tests/test_export_engine.py`, `test_export_v2_bundle.py`, and
  `test_exporter_import_isolation.py`: packaging and selected family closure.
- `tests/test_smoke.py`: missing optional dependencies versus broken imports.
- `orchestrate/guard.py`, the target's gate and exact benchmark: independent
  acceptance on its pinned hardware, using the shared GPU broker where managed.

## What these code deliveries do not certify

The table above distinguishes an independent runtime from a phase/state split.
For those runtime refactoring deliveries, no base or target publication ref
was regenerated, and no model was
requalified. The owner explicitly deferred full-model GPU/performance checks
for this code-refactoring delivery. Existing artifact readers and historical
reports retain their original meaning. The scientific qualification obligations
in this plan still apply before a new performance or deployment claim.

## Portable substrate delivery (2026-10-02)

The separate `minimal-substrate` infrastructure delivery narrows the generated
base to one existing complete Llama path plus its oracle, shared tools,
governance and reusable recipes. `docs/SUBSTRATE.md` describes the complete
synthetic BF16 CPU workload, exact inventory, immutable source receipt and
verification of the projected checkout. No main model implementation or
historical experiment is deleted. This delivery does not qualify a Mac target
or import GLM-5.2's SM103 kernels. Existing MLX reproduction seeds its fixed
existing-target source instead of putting that target back into generic base.
