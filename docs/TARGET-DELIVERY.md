# Agent contract for target delivery

An agent prepares a target specification and invokes deterministic publication
and qualification tools. It does not hand-assemble a target branch or declare
its own unchecked output deployable. This contract applies after the existing
campaign lifecycle has independently qualified and promoted the final engine.

## Required outcome

Each target is an orphan Git root for one fixed model revision, hardware,
precision and workload. It contains the exact runtime closure, retained license
and notices, dependency lock, meaningful example input, trusted tests and a
usable entry point. It excludes campaign orchestration, trial history, failed
candidate implementations, original-answer corpora and model weights. A small
control-plane helper needed for inference or resource admission may be included
explicitly; including a helper does not make the whole campaign tree necessary.

Users must be able to prepare an environment, supply their local weights and
run the default qualified implementation without knowing an internal variant
name. `python run.py --help` and the generated README describe the supported
interface. In delivery-contract v1, the interface is text inference with a
prompt or real-question suite; other modalities need a reviewed interface and
adapter extension, not fabricated text prompts.

## Agent procedure

1. Read AGENTS.md, PHILOSOPHY, ARCHITECTURE and TARGET-LIFECYCLE. Verify the
   campaign is terminal, exact-tip qualification is independently
   green and archived, and source promotion is recorded. Never use an intermediate
   worker claim as the deployment source.
   A budget-stopped `stopped_incomplete` campaign can deliver this qualified
   version while its scientific search remains incomplete. Preserve that status
   and unresolved directions; delivery does not certify saturation.
2. Prepare a **schema-3** target spec on main. Pin the accepted implementation,
   reference comparison, weight revision/content identity, hardware, precision,
   workload, generation policy, Python version, package lock and success-record
   validators. The concrete example is
   `targets/qwen3-06b-m4-bf16/target-spec.p512-o128.json` on main.
3. Enumerate every runtime import, gate/benchmark dependency, fixture, resource
   helper and license in the closure. Inspect selected lazy imports as well as
   ordinary imports. Keep original answers in their experiment; the spec binds
   their exact receipt hash and repository-relative path. Do not rewrite any
   protected reference, gate, registry or source file during projection.
4. Add/reuse a delivery adapter under `orchestrate/`, with CPU structure tests
   and explicit unsupported-mode failures. Its `check` command verifies hardware,
   environment and checkpoint identity. Its inference command calls the selected
   qualified runtime and preserves the frozen chat template, precision, sampling,
   EOS and context policy. Resource acquisition uses a shared device lock or the
   existing GPU broker; no unmanaged GPU fallback is permitted.
5. Commit reviewed infrastructure and the specification to main. Run
   `publish-target --dry-run`, inspect the complete inventory and generated
   README, then invoke `publish-target`. Never edit `target/*` by hand. Runtime
   bytes come from the promoted source commit; delivery tools come from a
   separately recorded reviewed-main commit. Their file hashes are in the same
   manifest. Generation must not replace a runtime file with a delivery tool.
   A reviewed reference-helper extraction may use the strictly checked
   `reference_relocations` mechanism below to remove research-only dependencies.
6. Run `qualify-target` on the exact hardware. It materializes the precise
   published commit and uses **the public run.py interface** for source checks,
   environment checks, numerical gate, negative control, benchmark and all real
   questions. It preserves logs, outputs, hashes and a receipt on main. No test
   may silently import a model from the full main checkout.
   `--timeout` bounds each command. A fixed campaign window also supplies
   `--deadline <absolute timestamp with timezone>` to bound the complete
   qualification, including termination cleanup. It reserves15seconds before
   that deadline, refuses new commands in the reserve, retains failed receipts
   on timeout and cannot register an expired qualification.
   A resumed version2 qualification inherits the earlier of its staged receipt's
   deadline and the supplied deadline. Omitting the flag or supplying a later
   timestamp cannot extend the original window; a tighter bound is recorded in
   the resumed receipt and applied to every remaining command.
   Targets with native accelerators declare a CPU-only `prepare` command. Run
   the public `run.py prepare` before acquiring device leases; all required
   source-bound artifacts must be available before `check` or inference.
7. Compare complete answers against the original experiment corpus. Version1
   retains its historical automatic identical-record check. For changed wording, read every pair and
   supply `--semantic-review` with `pairs_sha256`, `reviewer`, and ordered
   `cases` containing `id`, `verdict` (`equivalent` or `unchanged`) and a concrete
   `reason`. Existing original factual errors are not engine regressions.
   Regression, uncertainty, missing cases or stale bindings block qualification.
   The tool reruns the interface and accepts the review only if the pair hash
   still matches. An unchanged source does not excuse an untested new launcher.
   Version2 requires a named recorded review of every complete answer, including
   identical answers, for every advertised mode. Follow the staged flow below;
   missing review never permits `hardware_qualified`.
8. Confirm campaign `publication_status=hardware_qualified`, exact-commit Git
   note and receipt agree. Commit the receipt and its raw evidence to main.
   Refresh base from reviewed main; it contains the method, never this target's
   original answers. If remote publication is authorized, publish main, base,
   the target ref and qualification notes, then verify remote ref identities.

```bash
python -m orchestrate.campaign.cli publish-target \
  --name <campaign> --spec targets/<target>/target-spec.json --dry-run
python -m orchestrate.campaign.cli publish-target \
  --name <campaign> --spec targets/<target>/target-spec.json
python -m orchestrate.campaign.cli qualify-target \
  --name <campaign> --snapshot /absolute/path/to/pinned/weights
```

The main checkout must contain reviewed committed tooling before publication.
Do not relabel an older schema's projection as a schema-3 qualified delivery;
republish and rerun the checks. For a text target on another accelerator,
reuse run.py and the qualification tool, supply its check/inference adapter and
resource closure, and validate on that hardware. No Metal or CUDA default is
chosen by the generic publisher.

## Version2 modes and staged reviews

The schema-3 spec can select delivery-contract version2 by adding `modes` and
`auxiliary_checkpoint` to the version1 delivery fields. `modes` declares the
default, ordered supported names and `benchmark_scope: joint`. The public entry
accepts only those names through `--mode`; ambient selectors cannot override
the default. `--auxiliary-snapshot` (alias `--draft-snapshot`) supplies the
auxiliary checkpoint explicitly. Its concrete adapter verifies the reviewed
identity and supported semantics before model execution. The generic publisher's
runtime source protections remain unchanged.

Qualification first collects every mode's full inference output, with distinct
source checks before and after collection. Without all mode reviews it seals a
`review_required` receipt and registers a hash-bound pending review in campaign
state. Each mode's semantic review supplies the pending `binding` fields
(`target_commit`, `mode`, `answers_sha256`, `reference_receipt_sha256`),
`pairs_sha256`, a named `reviewer`, and ordered decisions for every pair. Changed
answers also require literal `original_excerpt` and `candidate_excerpt` bound
to the complete raw answers. Pass this file as `--semantic-review`, with
`--resume-receipt <pending receipt>`, the same snapshots and the bounded deadline.
The qualifier reuses the exact sealed inference files, including their separately
archived timings, rather than executing inference again to attach a review.

After semantic review, every public mode executes check, numerical gate and
negative control. The default mode invokes one joint benchmark covering all
advertised modes and protocols. Concrete adapters retain every full warmup and
measured answer and provide a hash-bound `review-records.json` plus underlying
source artifacts. Post-benchmark source and branch checks finish before a
second pending receipt is sealed. Attach a full `--benchmark-review` through
`--resume-receipt`; this review-only resume reruns no model commands. Copy its
pending binding fields, `pairs_sha256`, named reviewer and all ordered output
decisions. `diagnostic` is permitted only for fixed64 outputs, with a concrete
reason and source-bound excerpts for changed outputs; normal EOS outputs must
be unchanged or semantically equivalent.

Both resumes validate the registered pending receipt digest, exact current
target commit, qualifier bytes, frozen reference, all archived artifact hashes
and completed command evidence. Original receipts stay immutable. Only complete
mode and benchmark reviews, green public commands and an unexpired inherited
deadline permit a new PASS receipt, exact-commit qualification note and
`hardware_qualified` state. CPU fixture success does not qualify any hardware.

## Opt-in single-mode public realQA review

A delivery-contract version1 spec can explicitly add `qualification_review`:

```json
{
  "schema": "enginetailor.public_realqa_review.v1",
  "selected_api": "Session.prefill_top1/decode_top1",
  "suite_sha256": "<SHA-256 of the frozen suite.json bytes>",
  "inputs_sha256": "<canonical SHA-256 of the frozen inputs object>",
  "protocol_sha256": "<canonical SHA-256 of the reviewed public benchmark protocol>"
}
```

Use the actual accepted source's selected API; a future stream selection requires
its own reviewed spec and qualification. All three hashes must be lowercase
64-character hex. Canonical object hashes use UTF-8 JSON with `ensure_ascii=False`,
sorted keys and separators `(',', ':')`; raw artifact hashes cover exact bytes.
This opt-in is only for one fixed implementation and the complete sixteen-case,
normal-EOS greedy output160/context2048 realQA workload. It does not declare
extra modes or an auxiliary checkpoint. Specs without this field retain their
historical qualification behavior.

The public benchmark writes outside the target under
`ENGINETAILOR_TARGET_EVIDENCE_DIR/public-realqa-bench`. Its single
`BENCHMARK_JSON` proof uses schema `enginetailor.public_realqa_benchmark.v1`,
`status: PASS`, `same_source: true`, `speed_admission: false`, relative
`evidence_directory: public-realqa-bench`, and a `receipt` descriptor containing
`path: public-realqa-bench/receipt.json` and its raw `sha256`. The completed
receipt hashes exactly `inputs.json`, `request.json`, `summary.json` and ordered
`arm00.json` through `arm39.json`. Request, arms, inference and proof bind the
actual manifest SHA, promoted `source_commit`, reviewed `delivery_source_commit`,
selected variant/API, snapshot, suite, canonical inputs/protocol and environment.
Request also retains the full inputs, protocol, generation, EOS and environment
objects. Each arm identifies integer arm/quartet/position and alternating
ABBA/BAAB role; it retains 32 ordered HTTP answers (sixteen warmup then sixteen
measured) and sixteen ordered `native_diagnostic` answers. Complete answer keys
are `id`, `prompt_token_ids`, `token_ids`, `text`, `raw_text`, `finish_reason`;
HTTP rows also retain `warmup` and `wire_finish_reason`. Case language/category
remain bound to the suite. EOS must terminate the token list; a length finish
requires the complete160-token budget.

Qualification runs the public checks, gate, corrupt control, benchmark and full
inference, verifies source before and after, and joins **all 1,920 benchmark
occurrences** exactly to the sixteen public inference answers. It then seals a
`review_required` receipt and a `public-realqa-review.json` containing complete
original/public pairs, occurrence bindings and a `review_template`. Even
identical answers require an identified review. Copy the template to a file
outside the sealed collection, fill `reviewer`, `reviewer_kind` (`agent` or
`human`), a concrete `method` of at least sixteen characters, and every ordered
case's explicit `unchanged`/`equivalent` verdict and reason. Changed original/public pairs require literal original and
candidate excerpts. These are identified, hash-bound records, not cryptographic
signatures. This is one combined inference/benchmark review; `--benchmark-review`
is rejected for this opt-in. Supply the completed file with `--semantic-review` and
`--resume-receipt` to the qualifier; it validates all sealed bytes and authority
without rerunning any model commands or replacing raw output. The original
deadline remains the upper bound, including when a later deadline is supplied.
Only the resulting green exact-commit receipt registers `hardware_qualified`.

A pending collection permits only review-only resume. Failed opt-in collection
receipts retain exact target/source/manifest/tool authority, raw artifacts and
failure context; fresh collection and resume both reject that exact failed
target. An identified, bound uncertain/regressed semantic verdict is retained
as a separate failed-review receipt and cannot be relabelled to admit it. Blank
or incomplete reviewer metadata remains pending and can be completed. This
version does not automatically classify or retry startup failures: even a
documented zero-observation infrastructure recovery requires a separately
identified, reviewed publication/qualification. Keep every prior failure and
write the evidence-backed replan; a resource, numerical, quality or semantic
failure is not a startup retry. Never clear receipts or reset the deadline to
obtain a favorable draw.

This schema reviews the sixteen unique public inference outputs and proves
that every benchmark occurrence is one of those exact outputs. It cannot attach
a separate semantic review to a different benchmark answer. Such an occurrence
is retained and blocks for missing bound review; token differences do not
establish a numerical or semantic regression. A separately reviewed schema
would be needed to support those additional outputs. Public same-source
measurements establish no source speedup; campaign performance admission and
the unchanged numerical oracle remain independent authorities.

## Specification and selection

`common_runtime_files` and `overlay_files` enumerate the promoted source.
`selected_variant` and `selection_argument` bind the single supported choice in
gate, control and benchmark commands. The generated entry exposes no override.
Unselected registry names may remain internally when preserving protected
reference bytes requires them; they must not be advertised or selected by the
public entry. Removing those internals is a separately reviewed and requalified
runtime change, not a text substitution by the exporter.

`delivery` pins Python, requirements, hardware, checkpoint, generation, example
prompt, semantic-reference path/hash, check/infer argv commands, validators,
resource policy and delivery-tool files. Commands are argv arrays without shell
evaluation. `delivery_source_commit` is filled by the publisher. No model-family
assumption belongs in the generic entry or publisher. Hardware/model constraints
belong in the adapter and must fail explicitly outside the declared scope.

## Qualification is attached to a commit

The publisher includes `CONTRIBUTING.md` from the reviewed delivery-tooling commit
and binds it in the target manifest as repository policy. It remains separate
from the selected runtime source. The contribution policy applies to target
branches too; a new target commit does not inherit an older commit's hardware
qualification note.

### Removing a reference helper's research dependencies

An already-promoted gate can still import a reference helper from an experiment
module. After a separately reviewed extraction on main, the spec may declare
`reference_relocations`: each entry has `from` (old module path), `to` (new module
path), `symbol` (one function), and `consumers` (gate module paths). The old module
must be absent from the delivery closure, and the destination and consumers
must be included. All involved paths must be protected reference infrastructure.

The publisher reads the original from the immutable promoted commit and the
extraction from its reviewed-main tooling pin. It requires the exact same
function AST, matching future imports, no decorators/defaults/annotations or
module-global dependencies, and no other executable statements in the new
module. Consumer ASTs must be identical after normalizing only that import's
module name. Any changed threshold, generation logic or candidate implementation
is rejected. It copies the complete reviewed blobs without rewriting code, and
marks their manifest role `relocated-reference`; all other runtime files retain
the original promoted source pin. The spec and both source commits preserve the
proof inputs. This is not an optimization or general source override.

Use this only for the exact promoted version to which the declaration applies.
After a future source promotion already contains the independent helper, remove
the obsolete relocation declaration. Every new target still needs the complete
public-interface hardware qualification and frozen-answer comparison before it
is distributed as deployable. Keep the last qualified remote commit until then.

### Immutable receipts

Tests cannot certify a commit and then edit that commit's README to say PASS:
that would create another untested commit. The source spec therefore points to
external qualification status. `qualify-target` writes a hash-bound evidence
receipt, attaches a note under `refs/notes/enginetailor-target-qualification`,
and updates campaign state through the existing locked state API. It never
hand-edits publication state or modifies the target source.

`python run.py status` displays the note for the current commit. A clone without
notes reports `unverified_here`; fetch the note ref explicitly. Notes record
which exact hardware/target passed; they do not establish support on a different
host. Failed tests leave evidence and do not advance qualification. Any new
publication resets status and must be requalified. Keep old receipts immutable.

## Definition of done

- Manifest matches the exact target source; no unexpected runtime file or
  source override; source and delivery provenance are recorded.
- Default inference answers real inputs through the accepted implementation.
- Numerical gate, negative control, workload benchmark and semantic review pass
  from the delivered tree, with dependencies and device admission enforced.
- README provides environment preparation, weight selection, inference,
  validation, benchmark, support limits, status lookup and provenance.
- License/notices are retained; no weights, secrets, user-specific absolute
  source paths or experiment archives are shipped in the target tree.
- Receipt, qualification note and campaign status bind the same exact commit;
  final report distinguishes local creation from remote publication.

Qualification records the exact target and source commits before starting its
commands, then durably records each observed PID and exit. Receipt replacement
is atomic; a cancelled or failed run retains its source-bound failure evidence
and cannot register a qualification note. Timeout, interrupt and termination
cleanup stop the active command's process group before its temporary checkout
is removed. Cancellation forcibly ends the group before reaping the observed
child; successful, already-reaped commands are never signalled. Repeated actions
remain in the chronological `command_attempts` record; `commands` retains the
latest observation for each action. These records do not replace the existing
gate, control, benchmark and real-output semantic review requirements.
