# EngineTailor Agent Skills

Project skill library for **Claude Code** and **Codex** workers optimizing enginetailor.

## Layout

```text
skills/<name>/SKILL.md     # source of truth (this tree)
.claude/skills/<name>/     # Claude Code discovery (synced)
.agents/skills/<name>/     # Codex / Agents SDK discovery (synced)
```

**Recipes** (`recipes/`) = what worked / failed (judgment memory).  
**Skills** = how to run tools and which altitude of evidence to gather.

## Sync

```bash
scripts/sync-skills.sh           # write the projections
scripts/sync-skills.sh --check   # report drift, write nothing, exit 1 if any
```

Two sources, because the two kinds of skill arrive differently:

| kind | source of truth | projected to |
|---|---|---|
| **authored** | `skills/<name>/` | `.claude/skills/` and `.agents/skills/` |
| **vendored** (`cuda-ptx-sass-optimization`, `h800-cuda-operator-optimization`, `ncu-report-skill`) | `.agents/skills/<name>/` | `.claude/skills/` |

Both discovery trees stay committed: a worker worktree is a `git worktree add`
of a commit, not an rsync, so a tree that is not committed is a tree the worker
never sees — Claude Code reads `.claude/skills`, Codex reads `.agents/skills`.
The duplication is therefore structural. What it must not become is *sourceless*:
the vendored three were once hand-copied into both trees with no canonical side,
so an edit could land in one and silently not the other. `--check` now fails on
that, and on a skill that exists only under `.claude/skills`.

Edit the source, then run the sync — never edit a projection directly.

## Index

| Skill | Use when |
|---|---|
| [`enginetailor-engine-design`](enginetailor-engine-design/SKILL.md) | Comparing complete execution paths, state ownership and production protocols |
| [`enginetailor-new-model-bringup`](enginetailor-new-model-bringup/SKILL.md) | Zero-base new-model onboarding: Stage-0 scoping, frozen golden capture, minimal oracle/gate bring-up, 4-check acceptance calibration, owner sign-off |
| [`enginetailor-attainable-roofline`](enginetailor-attainable-roofline/SKILL.md) | Dual-anchor CUDA/Metal attainable roofline calibration, parallelism/dispatch-aware floors, conserved 4-bucket `headroom_ledger.json`, GPU-busy 99% check, constraint tax |
| [`enginetailor-campaign-advisory`](enginetailor-campaign-advisory/SKILL.md) | Stopping criteria (`advise` CONTINUE/PIVOT/DIAGNOSE/STOP), `stop-early` vs `close-frontier`, Constraint Pivot (opt-in human review / MTP / quant), owner decision briefs |
| [`enginetailor2apxinf`](enginetailor2apxinf/SKILL.md) | Porting pinned EngineTailor models or optimizations into APXinf, auditing production serving-reality gaps, and handing off post-migration headroom; backend-neutral workflow with Metal notes |
| [`enginetailor-e2e-pipeline`](enginetailor-e2e-pipeline/SKILL.md) | Manager playbook for whole-model e2e campaigns: discover → share-based block selection → task build → block/layer/route → integrate → paired A/B acceptance → post-migration serving-engine optimization |
| [`enginetailor-hillclimb`](enginetailor-hillclimb/SKILL.md) | Choosing bounded experiments, recording forecasts and learning from attributed outcomes |
| [`enginetailor-profiling`](enginetailor-profiling/SKILL.md) | Choosing profile → profile_ops → nsys → ncu for an enginetailor tip path |
| [`nsys-enginetailor`](nsys-enginetailor/SKILL.md) | Capturing / reading Nsight Systems on B=1 or batched enginetailor |
| [`metal-profile-report`](metal-profile-report/SKILL.md) | Bounded Metal trace collection, explicit-schema report parsing and evidence-backed MSL bottleneck diagnosis |
| [`enginetailor-acceptance`](enginetailor-acceptance/SKILL.md) | Reading the gate: margin before building, change class, and whether a FAIL means a broken candidate or a miscalibrated bar |
| [`enginetailor-launch-graph`](enginetailor-launch-graph/SKILL.md) | Launch-bound / host-sync / CUDA-graph capture: coverage over kernels, legal capture, the gap between replays, reachability before fusing |
| `ncu-report-skill` *(vendored)* | Nsight Compute on B200 / sm_100: collection, metric names, diagnosis playbook |
| `cuda-ptx-sass-optimization` *(vendored)* | PTX/SASS audit, register pressure, instruction mix, variant portfolios |
| `h800-cuda-operator-optimization` *(vendored)* | sm_90 Hopper: WGMMA/TMA, compute-bound playbook, operator recipes |
| `apple-ane` *(vendored from qhy991/graft)* | Running and measuring GEMMs on the Apple Neural Engine through Core ML, GPU+ANE splits, and the accumulated ANE lessons ledger |

Add new skills under `skills/`, run sync, keep SKILL.md frontmatter `name` + `description`.

`enginetailor2apxinf` is a downstream integration skill. It follows the target
APXinf checkout's porting rules and stays on `main`, outside the minimal
optimization `base`. Add backend experience under its `references/` directory
without duplicating the shared workflow.
