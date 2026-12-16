# Target campaign and branch lifecycle

This is the canonical source-control lifecycle for building one specialized
engine without turning the repository into a cross-product of models,
accelerators, workloads, and abandoned experiments.

After an explicit owner reopening of an unchanged qualified tip, source
finalization retains the earlier closeout and writes a timestamped receipt.
It checks the earlier receipt against committed unchanged main bytes and binds
its hash in the new receipt. The same clock, qualification, archive and
quiescence checks apply; this creates no extra research epoch or source admission.

## Branch roles

```text
main (canonical integration + knowledge)
  |
  | one-way projection: scripts/make_base.sh
  v
base or base-metal (generated from reviewed main)
  |
  | campaign init pins one exact commit
  v
campaign/<name> (one model + hardware + workload integration lane)
  |
  +--> task/<experiment> --> verify --> squash winner back to campaign lane
  |                                      |
  |                                      `--> archive every outcome locally
  |
  `--> final read-only qualification --> promote qualified target delta to main
                                           |
                                           +--> refresh base
                                           `--> publish target/<target-id>
                                                (strict orphan source projection)
```

The names describe different objects:

| Ref | Durable purpose | May contain |
|---|---|---|
| `main` | Canonical source, trusted infrastructure, run provenance, and curated reusable knowledge | General infrastructure and the final qualified implementation of each target |
| `base-metal` | Apple silicon starting point | Generic base plus the reviewed `base-manifest.metal` files |
| `base` | Generated minimal starting substrate | Exactly the reviewed `base-manifest.paths` inventory after applying `base-manifest.exclude` |
| `campaign/<name>` | Mutable integration lane for one fixed target tuple | Candidate source accepted by independent verification during that campaign |
| `task/<slug>` | Disposable branch for one bounded experiment | That experiment's source and runtime handoff artifacts |
| `target/<target-id>` | Deployable-source projection for one target | Manifest-bound runtime closure and target overlays; no global experiment history |

`target/<target-id>` is an orphan-root publication branch, not an experiment
branch and not the base of future tasks. Reuse one stable target id for later
campaigns that improve the same `(model, hardware, workload)` tuple.

## Why this stays bounded

Search completion and version delivery have separate acceptance conditions.
A terminal budget-stopped `stopped_incomplete` campaign can promote its exact
independently verified, archived final qualification. It keeps its search
status and unresolved directions; promotion never changes it to scientifically
complete. Active or fault-escalated campaigns remain ineligible, and every
existing source, archive, guard and exact-tip requirement still applies.

- A campaign binds its first task's exact model, hardware, and workload. Later
  task drift is rejected before dispatch.
- The pinned substrate must carry `.base-source.json`, binding the exact source
  commit/tree, exclusion policy, and reviewed path inventory. A hand-edited or
  stale anonymous `base` cannot start a target campaign.
- `base-manifest.exclude` classifies known non-substrate paths, while
  `base-manifest.paths` locks the complete projected inventory. A newly added
  file therefore stops projection until its owner explicitly keeps or excludes
  it; it cannot silently expand the substrate.
- Every worker starts from an immutable campaign commit. A moving symbolic ref
  is recorded only as provenance.
- For a registry-owned trusted gate entry, task compilation resolves declared
  recipe files and their index from the controller checkout, alongside that
  trusted gate. An immutable runtime seed may predate reviewed knowledge.
  TASK bytes, compiled executable fields and the worker's pinned intake still
  receive their original checks; no recipe or judge is copied into the seed.
  Missing controller recipes/index entries fail closed, and worker replacements
  cannot supply them. Other gates retain their worker-local recipe authority.
- WIN/ENABLE source accumulates only on the campaign lane during exploration.
  STOP/FAIL source is not merged; its measurements and lesson are still
  archived locally.
- `main` receives one final, qualified target delta rather than every
  intermediate implementation. This keeps unsuccessful code from becoming
  permanent global maintenance surface.
- `base` is regenerated from `main` in one direction. It is never merged back,
  because doing so would replay projection deletions.
- Strict target branches contain an explicit file closure and no parent
  history. Adding a target does not make unrelated target history reachable.
- Archived task worktrees and local task refs are deleted only after an exact
  archive/candidate/ref check. Unknown residue blocks cleanup.

The implementation result of a successful target is therefore durable twice:
its qualified source lands on `main`, while its minimal deployment closure is
published on the stable target branch. Failed hypotheses survive as evidence
and transferable recipes, not as live global branches or dead source paths.

### Public branch retention

Keep `main` and the generated bases public. Publish a stable `target/<target-id>`
when a deployment needs a separate release. `model/*` is retired: a model family without a qualified hardware
and workload contract is not a deployment branch. Keep `task/*`, `campaign/*`,
`candidate/*` and `archive/*` private. An authorized public review starts
from a clean public base and contains only the reviewed delta. Follow
[the release checklist](../CONTRIBUTING.md#before-pushing). Generating
a target locally is not permission to push it.

After an infrastructure PR is merged, verify its exact head matches the remote
branch before deleting that branch; squash merges need the PR's recorded head,
not an ancestry-only test. Preserve open PRs and post-merge commits. Before
retiring historical branches, create and verify an external Git bundle with
their exact ref inventory and restoration instructions. Use expected-tip
leases for remote deletion so concurrent work is never removed.

Task cleanup still uses the archive/candidate checks above. Campaign cleanup
requires terminal state, no live worker, archived state/events, and preservation
of its integration tip and qualification receipts. Preserve uncommitted and
ignored evidence separately before removing a worktree. Do not replace retired
branches with another public `archive/*` branch namespace.

## Metal

`main` owns reviewed implementations. `base-metal` adds the files listed in
`base-manifest.metal` to the generic inventory. It is not a second development
branch. Keep task and campaign branches local unless a review needs them.

Use only a generated Metal seed with a verified `.base-source.json` receipt.
Keep historical checkouts private. Review each model with its original benchmark,
reference, license and hardware gate before promoting it to `main`.

From a full checkout, preview a commit or export a source archive without
moving refs. Uncommitted changes are not included.

```bash
bash scripts/make_base.sh --profile metal --check --source-ref HEAD
bash scripts/make_base.sh --profile metal --archive dist/EngineTailor-metal.tar.gz --source-ref HEAD
```

### Check an operator from MetalInfer

The [CLEF frontiers](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/enginetailor/models/clef_flash/README.md), Qwen3's
`metal-qk-norm-rope` variant, MiniMax-H3 build and native Inkling-2 engine share the pinned
[MetalInfer](https://github.com/qhy991/metalinfer) sources. Install them with
`python -m pip install -r environments/requirements-metalinfer.txt`. This
source-only dependency does not install MLX. Keep each target's MLX version.

Build H3 with `python -m enginetailor.models.minimax_h3.build --out dist/h3`.
The builder expands four native shader bodies in the output tree and hashes
the expanded bytes. Do not compile the vendored template directly.

Inkling-2 reads shared shaders and headers from MetalInfer. EngineTailor
still selects kernels, binds arguments, manages caches and schedules MTP.
Install MetalInfer in the interpreter that runs the native engine. For a
bundled interpreter, use a separate `--target` directory on `PYTHONPATH`
instead of modifying the application bundle.

The optional command below compares EngineTailor's launch code with
MetalInfer's operator APIs. Both paths can use the same shader. To compare
shader revisions, run the same workload in separate checkouts using the
pre-migration engine and the new engine, not just this wrapper comparison.

```bash
python -m pip install -r environments/requirements-metalinfer.txt
python -m scripts.check_inkling2_metalinfer --operator all
```

Omit `--operator` for the original clip-only check. `all` compares seven
operators in eager and compiled mode before loading any weights:

| `--operator` | Comparison |
|---|---|
| `flash_banded_attention` | Grouped attention with relative bias, sinks and left padding |
| `wide_gemv` | Stacked BF16 projections in single-token reduction order |
| `route_topk` | Expert indices and normalized weights, including ties |
| `rms_norm_fused` | Weighted and unweighted normalization with mixed precision |
| `l2_clip_fused` | Strided clips with optional per-token scaling |
| `moe_swiglu_scaled` | Standalone and sorted prefill activations, not the fused decode projection |
| `attn_res` | Mixing two to five residual streams |

The checkpoint comparison switches Python operator APIs only in the candidate process.
It rejects missing calls. Use `--frozen` for full coverage; a short prompt may
skip the prefill kernel. A passing comparison is not a performance result.

The pinned MetalInfer version handles two to five residual streams. The
checker keeps Inkling-2's compiled single-token decode path. `operator_calls`
counts Python calls, including graph tracing, not GPU launches. A nonzero
`native_attn_res` count means some residual calls used the native kernel.
Check for an older MetalInfer checkout on `PYTHONPATH` before comparing runs.

With a pinned Inkling-2-Mini checkpoint and compatible `mlx_lm`, compare
greedy outputs in two fresh processes:

```bash
python -m scripts.check_inkling2_metalinfer --model-dir "$MODEL_DIR" \
  --prompt "Explain why two Python variables can refer to the same list."
```

Repeat `--prompt` for more cases. The original checkpoint uses exact MTP.
The oQ4e checkpoint has a quantized output head, so this check disables MTP
for both arms and rejects an explicit `--mtp` request. Use `--no-mtp` to
compare ordinary decoding on the original checkpoint.

The original qualification suite contains private research notes. The public
tree includes its digest, not the text. For offline qualification set
`PRIVATE_INPUTS` to a local directory containing `inkling2-prompts.json` and
`inkling2-reference.json`. Without those files use `--prompt` above for a
functional comparison, not a qualification result. No Git history is required.

```bash
python -m scripts.prepare_inkling2_replay --inputs "$PRIVATE_INPUTS" dist/inkling-replay
cd dist/inkling-replay
python -m scripts.check_inkling2_metalinfer --model-dir "$MODEL_DIR" --frozen --operator all
```

Use an absolute `MODEL_DIR` and a new output directory. The tool keeps the
current engine, checks the original prompt pin and reference manifest, and
validates the frozen oracle before publishing the local copy. Do not commit
the recovered data. The three inputs must tokenize to 1,024, 4,096 and 16,384
tokens. Each produces 128 tokens. The check rejects an unused candidate,
missing MTP cycles, or differences in prompt IDs, output tokens or text.
It does not measure speed or qualify a target. The earlier M5 Ultra result
compared operator APIs, not the shared-source migration.

Keep reusable shaders and their operator tests in MetalInfer. Record the
upstream revision, supported shapes, dtypes, layouts and parity results in
the task evidence. Promote a model call site only after the target judge
accepts it. Regenerate the Metal profile from reviewed `main`.

### Optional thin Metal archive

The default archive is self-contained. To omit mapped h3.c and oMLX source
files, supply two local Git repositories containing the [pinned upstream
commits](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/docs/METAL-HISTORY.md#upstream-versions). Both packing and restoration
work offline. The repositories may be bare. Use Python 3.12+ and Git.

```bash
bash scripts/make_base.sh --profile metal --source-ref HEAD \
  --thin ../h3.c ../omlx --archive dist/EngineTailor-metal-thin.tar.gz
tar -xzf dist/EngineTailor-metal-thin.tar.gz -C dist
python3 dist/EngineTailor-metal-thin/restore.py --h3 ../h3.c --omlx ../omlx dist/metal-restored
(cd dist/metal-restored && python3 -m enginetailor.models.minimax_h3.smoke)
```

Use the restored directory, not `files/`. The packer retains license notices,
generates the optimization patch and verifies a complete reconstruction before
publishing the archive. Restoration checks the file list, file contents and
executable bits. Choose a new output path for each operation. This format does
not change the Git source used by campaign verification.

### Refresh a Metal branch

Run `bash scripts/make_base.sh --profile metal` from reviewed `main`.
It refuses an unverified local or
origin-tracking branch. Use `--substrate-ref base-metal` instead of
`--substrate-ref base` in the initialization below. Only a Git checkout can
start a campaign; the archive is for inspection and CPU checks. Refresh the
Metal base from `main` after promoting a qualified change. A running campaign
keeps its pinned commit. Never merge a generated base back into `main`.

## Start a target campaign

An explicitly owner-authorized additional stage may use `campaign continue`
with a committed schema-1 continuation spec. This preserves the original state,
clock, counters, tasks and integration ref and appends an independently checked
epoch. Its `qualified_continuation` seed consists of reviewed main plus exact
inventoried runtime blobs from an independently green archived read-only tip
qualification. It is distinct from a main-qualified `existing_target` seed.
Old qualification cannot qualify the new commit; ordinary final qualification,
main-drift, protected/control-delta, promotion and delivery checks still apply.
See the reviewed initial recovery (`../campaigns/minicpm5-m4-agent-18h/continuation-24h/RECOVERY-REVIEW.md`, not distributed).

An existing-target campaign whose owner clock precedes initialization can bind
that earlier original window with `campaign bind-original-window --name <name>
--spec <committed-spec> --dry-run`, then repeat without `--dry-run`. The exact
schema-1 spec pins the campaign, initialization time, wall-hour limit, committed
objective path/hash, start, deadline and source-search cutoff. This operation
requires a live unpromoted campaign with every task terminal and archived. It
cannot extend the initialization-derived deadline or duration, start later,
reseed source, reset counters, or reopen a terminal campaign. It preserves the
exact pre-bind state bytes/hash and records the committed authority separately.
Candidate budgets end at the cutoff; measurement and delivery budgets end at
the hard deadline, with at least90minutes reserved. Reload a quiescent supervisor
after binding so subsequent dispatches use the committed clock.

First refresh and test the generated minimal substrate when `main` has changed:

```bash
bash scripts/make_base.sh
git worktree add --detach ../enginetailor-base-check base
(cd ../enginetailor-base-check && python -m enginetailor.smoke)
git worktree remove ../enginetailor-base-check
```

The projection retains the single Llama worked example and method tooling;
other target implementations remain on `main`. Generation now runs structural
smoke and `python -m enginetailor.substrate` in the actual projection before committing
`base`. Review committed infrastructure changes with
`bash scripts/make_base.sh --check --source-ref HEAD`, which never moves `base`.
`ENGINETAILOR_PYTHON` selects the prepared interpreter. The two receipt-bound presentation
copies are the substrate README and portable requirements; oracle, gates and
runtime bytes remain source-identical. See [SUBSTRATE.md](SUBSTRATE.md).

Then initialize the campaign. Target lifecycle policy and generic ecosystem
intake are the defaults:

```bash
python -m enginetailor campaign init \
  --name qwen3-sm100-pp8k \
  --target-id qwen3-4b-sm100-pp8k \
  --objective campaigns/templates/OBJECTIVE.example.md \
  --substrate-ref base
```

Initialization creates `campaign/<name>` at one immutable `base` commit and
reserves `target/<target-id>` as the publication identity. An existing
campaign branch is refused. `--resume-integration` is an explicit recovery
operation and is accepted only when the branch still descends from the pinned
substrate.

Before the first task, perform the runtime-neutral online ecosystem discovery
and register the reviewed intake described in
[ECOSYSTEM-INTAKE.md](ECOSYSTEM-INTAKE.md). This applies to native CUDA,
SGLang, MLX/Metal, and future adapters equally.

Every lifecycle-v1 task also declares:

```yaml
lifecycle_policy_version: 1
target_id: qwen3-4b-sm100-pp8k
accelerator_count: 1
```

`accelerator_count` is part of the compiled TASK target. For a registered
ecosystem-policy campaign it must exactly match the intake target. Counts above
one are one atomic worker lease, not several independent single-GPU tasks:
dispatch reserves and records the complete ordered physical set, the worker
sees that set through `CUDA_VISIBLE_DEVICES`, and independent verification must
reacquire every member before accepting evidence.

The compiled contract binds these fields under `lifecycle`; dispatch compares
them with campaign state before leasing hardware or creating a worktree.

## Integration, archive, and cleanup

Independent verification is unchanged. For a lifecycle-v1 campaign, an
eligible WIN/ENABLE is source-squashed into the clean persistent campaign
worktree, not into `main`. The exact destination commit is recorded. The supervisor saves each terminal outcome and its verification receipt
[locally](ARCHIVE.md), without staging or committing the archive.

A candidate whose nomination screen fails before source edits may hand off at
its exact dispatch base. Its final report must explicitly declare `STOP`,
`gate: FAIL`, and `default_on`, `win_bar_met`, and `strategic_merge` all false,
with matching task identity. Do not manufacture a no-op commit. Dispatch
binding, source cleanliness, independent verification and archive checks still
run; this exception grants no gate PASS or source admission. Other candidate
handoffs still require a commit after their dispatch base.

Cleanup is normally attempted automatically after archive/integration. It can
be retried explicitly:

```bash
python -m enginetailor campaign cleanup-task \
  --name qwen3-sm100-pp8k --slug <task-slug>
```

The command refuses deletion unless `runs/<slug>/META.md` exists, the worktree
and `task/<slug>` ref still equal the pinned candidate commit, and all residue
is either a known handoff artifact or a discardable cache.

### Retained raw diagnostics and independent verification recovery

The compact Git archive keeps its existing per-file and aggregate limits.
A controller may commit a retention spec at
`campaigns/<name>/archive-retention/<slug>.json`, then pass its absolute path
as `ENGINETAILOR_ARCHIVE_RETENTION_SPEC` to the supported campaign `merge` command.
The spec pins the worktree, dispatch base, candidate commit, TASK/contract hashes,
compact metadata hashes and each raw artifact's exact relative source path,
external root/path, byte size, SHA-256, producer, reproduction and reason.
Schema1 remains restricted to diagnostic NPZ tensors. Schema2 requires a `kind`
for every artifact: `diagnostic_npz` or `metal_capture_blob`. The latter requires
a direct16-uppercase-hex filename inside an explicitly bound diagnostic
`*.gputrace` bundle under this task's evidence subtree. Capture sidecars, buffers,
inputs, producer scripts, full output reviews and reproduction metadata remain
in the bounded compact archive. An opaque native capture is retained evidence;
it does not establish decoded production shader time or traffic.
Schema3 adds the explicit `metal_capture_buffer` kind for a direct
`MTLBuffer-<decimal>-<decimal>` resource-snapshot member of a `*.gputrace` bundle.
This is a separate opt-in authority for large live-resource snapshots; schema2
does not acquire buffer support. Each snapshot still needs its own exact
source/external path, size, digest, producer and reproduction binding. Capture
sidecars, input arrays, source scripts, gates, timings and answer reviews remain
selected under the unchanged compact per-file and aggregate limits. Raw buffers
and library blobs remain locally and externally, with the original bundle paths
recorded for reconstruction. Their presence proves retention, not successful
capture or production lowering, and a failed diagnostic remains labelled failed.
Schema4 adds `metal_dispatch_observer_library` for a direct diagnostic
`*_observer.dylib` under the exact evidence subtree. It also requires explicit
`source_code_path`/`source_code_sha256` for retained same-stem Objective-C `.m`
metadata, alongside build/reproduction provenance. This only retains an exact
external binary copy; it does not add a library to Git, execute it, admit it as a
runtime dependency or relax any gate. Older schemas do not gain this support.
Schema5 adds three narrow kinds directly under `runs/<slug>/`:
`diagnostic_arm_json` for `arm-NN.json` (exactly two digits),
`diagnostic_capture_json` for `capture.json` or `capture-partial.json`, and
`metal_dispatch_stream` for an observer-enabled arm's same-stem `arm-NN.log`.
Each requires `source_code_path`/`source_code_sha256` for the retained Python
producer and `summary_path`/`summary_sha256` for a retained
`<original-filename>.summary.json` in the same directory. Both must also appear
in `metadata_files`. Raw JSON must bind the exact candidate commit and producer
hash, and arm identity must match its filename. The summary has exactly
`schema_version: 1`, `source_path`, `source_sha256`, and `payload`: the raw JSON
with only tensor array-descriptor maps removed from arm `warmup`/`samples` rows
or capture `records[].input`/`output`. Projection recomputes and compares this
payload, preserving every timing, answer, result and provenance field.
Dispatch streams additionally require `arm_json_path`/`arm_json_sha256` for the
same-stem raw arm and `observer_source_path`/`observer_source_sha256` for retained
native `.m` producer metadata matching that arm's observer binding. Their summary
payload contains those arm path/hash fields, exact `record_counts` by native
`OBS_BYTES`/`OBS_GROUPS`/`OBS_THREADS` category, and all install/phase/call `markers`
in order. Any unrecognized log line fails closed. Only an observer-enabled arm
with native records qualifies; small observer-off marker logs remain in Git.
The producer and summary hashes are checked again after copying. Gates, answer
reviews, compact summaries and producer source remain subject to unchanged
limits. Schemas1–4 do not gain diagnostic JSON or text-stream support.
Both copies must be regular files with canonical paths; external bytes must
remain outside every Git worktree. Only those explicit typed raw bindings are
omitted from the Git copy. Other gates, reviews, timings and metadata retain
normal intake and limits. Missing, changed, duplicate, escaping or symlinked
bindings fail before projection. `EXTERNAL-RETENTION.json` records the verified
selection; cleanup remains blocked and local originals, task ref and worktree
remain intact. Compact archival never authorizes their removal.

The supervisor now preserves complete independent stdout/stderr and before/after
source, registered-family judge/tool and frozen-input hashes in controller-owned
`campaigns/<name>/independent-verification/<slug>/` receipts, including refusals,
failures and deadline-terminated partial output. A read-only task derives its
model family from the registered gate. New receipts are rechecked at merge;
retention recovery requires a valid independent raw-output receipt.

If an escalated task's earlier verifier discarded its full output, retain the
old record and obtain a fresh bounded receipt through:

```bash
python -m enginetailor campaign reverify --name <name> --slug <slug> \
  --wall-minutes 30 --reason "recover independent raw gate/control evidence"
```

This command requires a running quiescent campaign and controller-confirmed
worker shutdown. It acquires a fresh lease and uses the same trusted invocation,
exact candidate and effective dispatch environment. Its deadline is bounded by
the campaign hard end and at most120minutes. It preserves the immutable dispatch,
worker budget, counters and earlier verification record; it neither respawns a
worker nor changes source. Commit the receipt and full logs as evidence before
retrying integration. Worker gate output cannot replace this receipt.

## Final qualification and promotion

An explicit owner reopening within the original window can retain an earlier
qualified delivery while trying new source. A later promotion still requires a
fresh, independently green archived read-only qualification of the new exact
tip. The ordinary main-overlap guard recognizes only this campaign's recorded
prior hardware-qualified promotion: its source trees/modes must still match
main, its immutable target ref and Git qualification note must match, and its
green public receipt plus every raw artifact must remain committed unchanged
and locally retained as regular files. Foreign source drift still refuses
promotion. The new delta starts at the prior qualified integration commit;
the original substrate, budgets and clocks remain pinned. Promotion retains the
previous qualified delivery record in `previous_promotions` and marks the new
publication pending until its own public hardware qualification succeeds.

An owner-authorized continuation or bound original existing-target window may
pin an earlier source-search cutoff and a separate hard deadline with
at least90minutes reserved for delivery. After that
committed cutoff, a fresh exact-tip read-only qualification is independently
green and archived, and every task is archived with no active worker, use:

```bash
python -m enginetailor campaign finalize-source-search \
  --name <campaign> --qualification-task <fresh-final-slug> \
  --evidence-path <committed-manager-closeout> --dry-run
```

Review the plan, then repeat without `--dry-run`. The command verifies the
original committed window authority, refuses before the source cutoff or
at/after the hard deadline, and requires committed unchanged tooling/evidence.
It records `stopped_incomplete` while preserving the source, clock, counters and
all search dispositions. It neither closes the scientific frontier nor qualifies
public delivery. Continue promotion, schema3 publication and exact public-entry
hardware qualification within the original hard deadline. A diagnostic STOP
cannot substitute for the explicit successful final source qualification.

A bound original existing-target window with explicit owner authority to reserve
**at least** the final two hours can use a separately reviewed committed
`--reserve-spec <path>` to exhaust its research allocation earlier. This optional
path preserves the original start, source cutoff and hard deadline. Without it,
the command still refuses before the owner cutoff. It requires the same fresh
exact-tip independently green archived final qualification, all tasks archived,
no active worker, and durable receipt plus both raw streams committed unchanged
on main. Retained source is rechecked in the clean exact integration worktree so
safe cleanup of the measurement worker cannot erase this verification boundary.

The strict schema1 spec has purpose `final_delivery_reserve`, campaign/target,
named reviewer, exact integration commit and qualification task,
`window_authority` containing the original spec path/hash/review commit, the
literal normalized minimum-reserve authorization excerpt,
`earliest_finalize_utc`, `remaining_operations_minutes`, and
`scheduling_evidence` path/hash. Every input is a canonical regular file committed
unchanged on main. Required positive finite allocation keys are
`promotion_projection`, `public_inference_semantic_review`,
`public_mode_checks_gate_control`, `joint_public_benchmark`,
`benchmark_review_receipt`, and `recovery`. Their sum must exceed the original
cutoff-to-end minimum and fit before the unchanged hard end when invoked.
The scheduling JSON pins `runtime_commit`, `runtime_sha256` matching every
verified source binding, positive recorded request/preparation minutes covered
by the benchmark allocation, and a nonempty `artifact_sha256` map of retained
committed cost evidence. These reviewed numbers remain estimates for scheduling,
not future elapsed guarantees or quality/performance acceptance authority.

The reserve receipt/event distinguishes its trigger from reaching the original
owner cutoff, changes only campaign status to `stopped_incomplete`, and retains
counters, tasks, source and all unresolved search dispositions. It cannot declare
saturation, change worker budgets or waive any required public output/review.
Use dry-run first, review exact bindings, then repeat without dry-run once the
reviewed earliest time and remaining budget fit. This is not a live clock update
or an immediate stop request.

End the campaign with a read-only task built from the current campaign tip:

```yaml
change_class: measurement
source_change_paths: none
integration_policy: archive_only
```

It makes no source commit: its candidate remains the immutable campaign tip.
It must pass independent verification and be durably archived. After the
campaign reaches `complete` or `complete_with_skips`, preview and then promote
it:

```bash
python -m enginetailor campaign promote-target \
  --name qwen3-sm100-pp8k \
  --qualification-task <final-measurement-slug> \
  --dry-run

python -m enginetailor campaign promote-target \
  --name qwen3-sm100-pp8k \
  --qualification-task <final-measurement-slug>
```

If the qualified source was committed but the ordinary `base` refresh fails,
promotion records `promoted_base_refresh_failed`. Preserve the failure and
inspect the actual promoted paths. Classify target/evidence exclusions or review
the generic substrate inventory on `main`, commit that review, and run
`bash scripts/make_base.sh --check`. Then preview and finish the supported recovery:

```bash
python -m enginetailor campaign recover-promotion-base \
  --name qwen3-sm100-pp8k --evidence-path <committed-inventory-review> --dry-run
python -m enginetailor campaign recover-promotion-base \
  --name qwen3-sm100-pp8k --evidence-path <committed-inventory-review>
```

Recovery requires the exact independently green archived qualification, a
terminal quiescent campaign, every task archived, the original single-commit
promotion still reachable on `main`, and unchanged qualified source (including
adjacent target helpers). Committed review/tool bytes and a clean index are
required. It runs the normal projection builder and checks the resulting
receipt against the reviewed current `main`; it preserves the failed promotion
in a new receipt and updates only base/publication readiness. It never reapplies
source, rebinds the campaign seed, changes its clock/search outcome, or grants
public hardware qualification. Publication and actual public qualification
remain mandatory. `--no-refresh-base` is an owner recovery option, not a routine
way to bypass an unreviewed inventory failure.

Promotion checks that the qualification task started at the exact current
integration tip. Qualified path authority comes only from
`substrate_commit..integration_commit`; patch contents for those exact paths
come from the substrate receipt's bound
`substrate_source_commit..integration_commit` range so target files excluded
from the minimal substrate are modified, rather than re-added, on `main`.
Promotion rejects control/evidence paths and refuses if committed `main`
changes since substrate creation overlap any qualified target path. It runs
smoke on the resulting `main` commit, reverts that exact commit on failure, and
refreshes `base` on success.

## Publish the strict target branch

Publication requires a schema-v3 delivery spec following
[TARGET-DELIVERY.md](TARGET-DELIVERY.md). Every listed runtime path
is a repository-relative regular file; directories and inferred dependency
walks are deliberately not accepted.

```json
{
  "schema_version": 3,
  "branch": "target/qwen3-4b-sm100-pp8k",
  "family": "qwen3",
  "common_runtime_files": [
    "pyproject.toml",
    "enginetailor/__init__.py",
    "enginetailor/smoke.py"
  ],
  "overlay_files": [
    "targets/qwen3-4b-sm100-pp8k.env"
  ],
  "generated_source_overrides": []
}
```

This fragment illustrates only the source inventory, not a complete publishable
spec. Add the selected implementation, gate/control/benchmark commands and the
mandatory delivery contract from TARGET-DELIVERY.md. The concrete complete
example on main is `targets/qwen3-06b-m4-bf16/target-spec.p512-o128.json`.

Preview and publish:

```bash
python -m enginetailor campaign publish-target \
  --name qwen3-sm100-pp8k --spec targets/qwen3-4b-sm100-pp8k/target-spec.json \
  --dry-run

python -m enginetailor campaign publish-target \
  --name qwen3-sm100-pp8k --spec targets/qwen3-4b-sm100-pp8k/target-spec.json
```

The publisher builds a parentless Git tree through a temporary index, emits a
blob-bound manifest, runs `compileall` and available smoke checks in a detached
worktree, then conditionally updates the target ref. A later publication may
reuse the previous schema-3 spec. Runtime source overrides from older targets
are forbidden; only standard delivery files are generated.

Structural validation is not a substitute for hardware qualification. A new
publication is explicitly recorded as
`published_pending_hardware_requalification`. Run `qualify-target --name <name>
--snapshot <weights>` to execute the public entry on the exact hardware, compare
real answers, preserve evidence and register `hardware_qualified` plus its
exact-commit qualification note before deployment.

## Compatibility

Historical campaign state remains lifecycle version 0 and retains its
main-based behavior. It is readable but is not silently migrated. New
campaigns use target lifecycle v1 by default; `--lifecycle-policy legacy-main`
is compatibility-only and should not be used for new optimization work.
## Target delivery interface

New target publications follow [TARGET-DELIVERY.md](TARGET-DELIVERY.md):
schema-3 source and delivery contracts, a generated default-selected `run.py`,
and `qualify-target` to exercise the exact exported commit on hardware and
register its hash-bound receipt/qualification note. Source inventory fragments
above describe the source lifecycle; a structural PASS alone is not
completed user delivery. Existing schema-2 projections must be republished and
requalified before claiming the new delivery contract.
