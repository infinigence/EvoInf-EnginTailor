# User stop supersedes all remaining optimization and delivery plans

The user explicitly stopped the campaign on 2026-10-10. No new candidate, model
request, final 542-case qualification, source promotion or target publication is
authorized. Only the zero-request STOP protocol/archive repair and shutdown remain.
Status is `stopped_incomplete` for `USER_REQUESTED_STOP`, not budget exhaustion
or scientific completion. See USER-STOP.json and STOP-REPORT.md.

# Latest user performance amendment: strictly >80%

[PERFORMANCE-SHARE-v3.md](amendments/PERFORMANCE-SHARE-v3.md) replaces the
prior all-positive/>85% rule. Keep six fixed timed cases; require
5 * improved_count > 4 * sample_count. All other quality, aggregate/noise,
per-case regression and total20request rules remain unchanged. The original 1GiB FAIL remains immutable. At the 2026-10-10T11:13Z checkpoint,
`clef-cache-1g-reassessment-v3` has passed its four independent remaining calls
and merged the exact screened source into the campaign at `860acb56`. Final
full-suite hardware qualification is still pending. See PLAN.md and the separate
reassessment archive for current eligibility and measurement limits.

# Effective user amendment: at most20 model requests per exploration round

The explicit user amendment in [amendments/REQUEST-CAP-v2.md](amendments/REQUEST-CAP-v2.md)
takes precedence over conflicting full-suite-per-task rules below. Exploration,
screening and intermediate verification share one20request TOTAL cap, including
warmups, repeats, baseline, correctness and supervisor calls. Do not split
batches to reset it. Reuse the frozen542original outputs. Only the final best
implementation’s independent delivery qualification may use the complete542case
suite. Correctness semantics remain unchanged. The current stock qualification
is interrupted by user protocol change and must not be fully rerun.

The original objective is preserved verbatim below and separately in the dated
amendment archive. New TASK contracts must bind request-cap protocolv2.

---

# Clef-Flash 9B4bit local support and performance —12h

Owner requests research into evaluation, a constructed test set, and a12-hour
local support/optimization experiment. Issue https://github.com/qhy991/EngineTailor/issues/25.
Manager and every worker/reviewer: gpt-6-astra xhigh. Same M1Pro16GiB, MLX and
measured MSL candidates, required owner metal-kernelwiki. No new remote GPU.

## Fixed target

Target ID clef-flash9b-4bit-m1pro-text-b1-4k; mlx-community/clef-flash-4bit revision
b5adbe2c3a95200d4bf04a0727c8ec457157d5e1. This is9B, NOT27B clef-4bit.
Original4bit affine/group64 backbone with the supplied unmodified BF16joint
schema head and vision tower. Scope TEXT ONLY, B1, serial local requests,
max_total_input4096 with truncate=False; prefer<=2048for primary requests.
No generation loop, no chat generate, no substitute Intern-Decision/TTS schema.

Model download has already started at
$ET_DATA_ROOT/models/clef-flash-4bit-b5adbe2.
Check /tmp/clef-launch/download.log and download-model.py / process before
resuming. Never start a duplicate downloader. Only required14 files, no bytecode.
Pin every consumed asset after download against SOURCES.json and actual content.
Disk free was about14GiB before6.2GB download; maintain >=4GiB free and bound raw
outputs. Use one weight copy; don't delete old experiments or user files. Avoid
BF16 weights/full-vocabulary dumps/duplicating env packages. Packages may be
installed only in this campaign's own isolated env, using existing uv cache.

## Prepared evaluation assets

Read targets/clef-flash9b-4bit-m1pro-text-b1-4k/RESEARCH.md, README.md, SOURCES.json and REVIEW.md first.
The evaluation directory has102 reviewed bilingual rule cases(64dev/38test),
16 analytic-distribution cases,8 meaningful length probes,16 order variants,
plus all400 publicTypedDecisions test cases. Total542requests/2386decisions.
Public teacher gold is not truth; authored fixtures are synthetic explicit-rule
cases, not production data. Translations/template families are correlated.
Only {id,record} requests enter inference. Gold/rationale/split metadata stay
outside the model. Local held-out and public test labels cannot select prompts,
temperatures or candidate formulas. Unknown/errors/overlimit retain coverage.

Run CPU check_suite first. Count actual total tokens with the pinned loader
including schema/options/template. Record per-case histograms and length probes;
no assumed1k/4k buckets from text character count. If any case exceeds4096, record
explicit refusal; don't silently trim/drop or edit frozen input bytes.
Before any source optimization, select a small fixed timing suite from in-range
local-dev+length-probe INPUTS using declared length/category strata, save IDs and
hashes. Primary equal-stratum geometric mean synchronized request latency; also
report median/p95, decisions/sec, peak active/cache and system pressure. P95 from
small samples is descriptive, not a confident tail SLA. No TTFT/decode-token
speed narrative for this single-forward model.

## First run and controlled bootstrap

Begin in this campaign worktree descended from generated base. Reuse unmodified
pinned clef_mlx.py, its tokenizer/template and actual joint head as stock4bit
reference. The model card tested mlx0.32.3, mlx-lm0.32.0, mlx-vlm0.7.4. Pin a
small separate env. Test one complete real request
early, validate raw predict distributions then systemone output. Keep the
upstream loader immutable and license/provenance; candidate is a separate path.
Inspect custom source before import. Do not disable the decision head or load
only the Qwen backbone. Compare exact selected callables and all weight keys.

This owner-authorized new-model support includes bounded protected bootstrap
work: new enginetailor/models/clef_flash entry, reference/gate/bench/loader and
minimal additive registry/adapter support. Compile owner-review scopes and use
independent review BEFORE ordinary candidate dispatch. Do not turn missing new
model registration into hours of idle planning or bypass guard protections.
No target source on main/base. Parent will stop editing once manager takes over.

Freeze complete upstream4bit raw probabilities/logits, input IDs, question/option
orders and source/checkpoint/env hashes ONCE for this campaign. Check repeated
fresh/suite/reverse requests. Use same-precision oracle; published BF16 parity
is external evidence, not a local claim. No requirement to fit an18GBBF16 oracle
on this16GB machine. Absolute task quality and quantization quality remain
separate from optimization implementation fidelity.

## Gates before candidate acceptance

1. Exact questions/options/shapes; all probabilities finite,in[0,1], sumwithin1e-5.
2. Against frozen STOCK4bit probabilities on identical input, maxabs<=1e-3,
   meanabs<=1e-4, overall top-label agreement>=99%; each language and type>=98%.
   For stock top-two margin>=0.01 require exact top-label. Candidate must not
   turn previously correct deterministic rule cases incorrect. Preserve ties
   using the reviewed local scorer's explicit policy; no omission of hard cases.
3. No category-level task-quality loss concealed by aggregate. Local test/public
   final outcomes are separately reported; no test-set temperature fitting.
4. Run actual corrupt-output controls (swapped probabilities, NaN/missing IDs)
   and demonstrate the gate rejects them. Compare full probability vectors,
   not just roundedHTTP answers or keyword outputs.
5. Verify candidate path actually executes, same weights/precision, and no
   hidden shorter context or changed question schema. Graph claims require
   actual evaluated GPU work. Check memory/request reset and repeated use.

These are prospective fidelity bars; do not relax after candidate failure.
If stock A/A itself violates them, stop acceptance and diagnose reproducibility;
record a new prospective protocol only before new candidate data, preserving
prior failures. Don't mistake a local scorer pass for registered bootstrap
qualification. Absolute task errors remain visible even if optimizer matches.

## Performance experiment policy

After stock baseline/profile, name recoverable headroom. Use measured full
request cold/warm separation, equal requests and output probabilities, and one
Metal lease. First inspect backbone prefill, hybrid attention/GDN, quantized
GEMM and joint-head routing/attention, host tokenization and synchronization.
Reuse fast MLX operations/compile before MSL. No TTS predictor or long-decode
cache assumption; state this model's actual dataflow.

Mandatory knowledge: $ET_DATA_ROOT/metal-kernelwiki
at8e3f14d. Read its skill/README/workflow, retrieve applicable pages, pin entryIDs
and M1Pro/MLX applicability. M4 microresults are hypotheses, not target gains.

One bounded A/A calibration precedes A/B. Start with5alternating paired full-
request blocks after a fixed warmup; retain all samples. Preregister noise and
case-regression limits before candidate timing. Default useful-gain anchor:
all5block aggregate gains positive, median gain larger than max absoluteA/A
block drift, no case median regression>3%, no unbounded memory growth. Confirm
once independently under the same fixed rule. Failed candidate is not redrawn.
Start with few clearly distinct high-headroom trials; avoid hundreds of scopes
and huge manifests. Small consumer tests filter mechanisms before full-suite
runs. Don't credit speed from skipped jointhead, silent truncation or laziness.
Pure local server is allowed on127.0.0.1 only; no public hosting required.

## Budget and liveness

12h total wall from campaign.created_utc including remaining download/env/setup,
reference and optimization. One active Metal job; max16 bounded scopes INCLUDING
bootstrap, not just ordinary-worker counter. Per-worker limit90min. Stop new
source search at10.5h and reserve90min for final independent checks and archive.
Do not reset deadline when changing stages. Archive failed and NOT_RUN attempts.

Use canonical loop/supervisor and trackedGoal, Astra xhigh throughout. All model
work uses /tmp/enginetailor-metal.lock via orchestrate.lock_run; no nested locks.
Every GPU/model subprocess needs external timeout after lock acquisition and
remaining-deadline bound. Don't overlap TTS or other jobs or kill unrelated work.
Avoid old helper agents. Handle returned reviews promptly; check real file/log/
process progress at least every10min. Waiting calls<=120s; take over a helper
that makes no progress. Capacity failure must be visible; bounded same-model
retry, no unapproved model substitution. A livingtmux or activeGoal alone is
not progress. Record concise decisions.tsv and progress notes every15min/result.

Final deliverable: usable local prediction and optionalloopbackAPI; frozen
model/test/prediction identities; honest task-quality and probability tables;
real complete-request latency/memory; accepted and rejected candidates; standalone
reproduction steps; final source/evidence archives. Remote runtime promotion or
qualified target only after actual qualification. No remote push requested for
this new campaign. At expiry report incomplete if necessary and finish archival
before supervision shuts down. Test set construction is completed by parent;
new GPU validation belongs to you, the sole manager/controller.
