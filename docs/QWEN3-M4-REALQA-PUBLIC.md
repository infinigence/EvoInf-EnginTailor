# Public Qwen3 M4 realQA adapter

`orchestrate.target_m4_realqa` is reviewed delivery tooling for the single-mode
Qwen3-0.6B / Apple M4 16GiB / BF16 real-question target. It provides public
`check`, `infer`, `gate`, `control` and `bench` actions through the generated
`run.py`. This infrastructure alone grants no source gain or hardware
qualification. Publish a new schema-3 target spec with delivery version1, then
qualify its exact immutable target commit through that public entry.

The adapter imports only standard-library controllers and the existing runtime,
snapshot, tokenizer and unchanged numerical oracle closure. Its tool is copied
from independently reviewed main through `delivery.tools`; it changes no promoted
runtime blobs. The sixteen runtime dependencies are the package initializers for
`enginetailor`, `enginetailor.models`, `enginetailor.models.mlx`,
`enginetailor.models.mlx.m4` and `orchestrate`, plus M4 `engine.py`, `kernels.py`,
`runtime.py`, `reference.py`, `support.py`, MLX `contracts.py`, `snapshot.py`,
`gate_m4.py`, top-level `checkpoint.py`, `kv_cache.py` and
`orchestrate/lock_run.py`. Include the fixed suite, dependency lock, licenses and
this one public tool in the schema-3 projection. No campaign, task, benchmark,
semantic collector or acceptance-runner module is needed in deployment.

Every command accepts and defaults to `--candidate-variant=fusion`; no other
selection is supported. The actual Metal device must be Apple M4 with
17,179,869,184 bytes unified memory. The adapter verifies Python and every
`environments/requirements-mac.lock` pin, including MLX0.31.2 and MLX-LM0.31.3.
Weights must already exist locally and match Qwen/Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca` and the delivery checkpoint manifest.
The public target manifest, its inventory and every Git-blob identity supply
source authority without invoking Git. The promoted `source_commit` and reviewed
`delivery_source_commit` are distinct from the orphan target commit, which the
trusted qualifier binds separately.

Pin these scope fields in the new spec:

```json
{
  "batch": 1, "concurrency": 1,
  "max_context": 2048, "max_new_tokens": 160,
  "suite_path": "targets/qwen3-06b-m4-bf16/optimization-qa.json",
  "suite_sha256": "502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a",
  "primary_metric": "equal_category_geomean_complete_answer_e2e_ms",
  "normal_eos": true, "greedy_nonthinking": true,
  "fresh_kv": true, "client_timing": true
}
```

The generation object is exactly `sampling=greedy`, `thinking=false`,
`max_new_tokens=160`, `max_context=2048`,
`stop="checkpoint EOS or token budget"`. Default qualification uses the complete
fixed sixteen cases, eight Chinese and eight English, with four equally weighted
categories. Case counts within the categories differ. `infer --questions` rejects
different fixture bytes; `infer --prompt` accepts one real prompt within the same
context and generation limits. These saved originals are behavioral regression
references, not factual answer gold.

Inference, HTTP timing, native diagnostics and supplemental numerical checks
select the same `MlxRunner.stream_tokens` when present, otherwise the existing
`Session.prefill_top1/decode_top1` schedule. A selected stream must be a closeable
iterator taking `prompt`, `max_new_tokens`, `eos_token_ids` and optional
`teacher_tokens`. Normal generation yields individual greedy raw IDs including
terminal EOS and emits at most160 IDs. Forced generation uses the preceding
reference ID, ignores predicted EOS, and produces exactly one prediction per
reference step. Independent source review must establish identical selected
forward, arithmetic, KV ownership and scheduling in both modes, no stored
answers, and `close()` draining every owned stream before state release. The
adapter additionally drains the default stream even when close raises.

The unchanged `gate_m4` PyTorch/MPS trajectories and Session scorer still require
>=98% overall and separately in each language. The actual selected stream is
scored against those same trajectories with those same thresholds. `control`
requires both scorers to convict trusted +1-mod-vocabulary corruption. Exactly
one aggregate `GATE PASS` or `CONTROL PASS` appears only after all applicable
checks succeed. The original synchronized P512/O128, two warmup/five samples,
remains a diagnostic in the numerical gate; it is never the realQA primary.

The public entry owns `~/.cache/enginetailor/metal-measure.lock`; the adapter does
not open another lease. A different ambient accelerator-lock override fails.
Invoke hardware actions only through public `run.py`, for example:

```bash
python run.py check --snapshot "$WEIGHTS"
python run.py infer --snapshot "$WEIGHTS" --questions targets/qwen3-06b-m4-bf16/optimization-qa.json --output "$OUT/answers.json"
python run.py gate --snapshot "$WEIGHTS"
python run.py control --snapshot "$WEIGHTS"
ENGINETAILOR_TARGET_EVIDENCE_DIR="$OUT/benchmark" python run.py bench --snapshot "$WEIGHTS"
```

`_arm` and `_server` are controller internals, not public commands. Owned arm and
server process groups are terminated, killed if necessary, and waited before the
outer lease can end. Repeated signals cannot interrupt cleanup. Survive-leader
descendants fail. The qualifier supplies
`ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC`; server and arm cleanup retain
0.5 and1.5 seconds respectively inside that absolute bound.
Already inherited lease descriptors remain inheritable through both nested
process groups. Even forced intermediate-parent death therefore cannot release
the common lock while a surviving descendant is live. An idle orphan server
polls the inherited absolute deadline and closes; standalone child jobs receive
a bounded1200-second deadline when no shorter outer deadline exists.

Public benchmarking performs all ten predeclared alternating ABBA/BAAB
same-source quartets: forty fresh child processes and model loads, each with
ordered16 HTTP warmup, ordered16 HTTP measured and ordered16 native answers.
Every request has fresh KV and normal checkpoint EOS or160 raw IDs. One raw ID is
flushed per SSE event. Client event arrival is timestamped before JSON parsing;
complete-answer latency includes request start, the terminal event, `[DONE]` and
response closure. Visible-token TTFT/TPOT exclude terminal EOS. One visible token
has no TPOT. Every arm retains preparation/lifetime allocator peaks <=16GiB and
unchanged system swap counters; allocator peaks do not represent whole-system
resident memory. No gain is claimed or required for this unchanged-source public
qualification.

Benchmark evidence is written exclusively below the absolute external
`ENGINETAILOR_TARGET_EVIDENCE_DIR`, never inside target source. The fixed
`public-realqa-bench` directory is created once. Failure preserves completed
arms, incremental partial observations and a failed request; it does not redraw.
Completed receipt artifacts are exactly43: `inputs.json`, `request.json`,
`summary.json`, and `arm00.json` through `arm39.json`. `receipt.json` hashes their
raw bytes. Bounded controller/server logs are retained separately under sibling
`public-realqa-logs` and sealed by the trusted qualification collection inventory.

`inputs.json` contains the exact generation object, checkpoint EOS IDs and
ordered `{id,prompt_token_ids}` cases. `request.json` embeds those inputs and the
literal protocol, generation/EOS, actual environment and all source, checkpoint,
suite and canonical hashes. Each arm repeats those bindings plus
`arm_index/quartet/position/role/selected_api`,32 ordered HTTP `rows` and16 ordered
`native_diagnostic` rows. Every occurrence preserves id, prompt IDs, category,
language, complete raw IDs, decoded/raw text and normalized `eos|length` finish.
HTTP rows additionally retain warmup status, complete raw arrival arrays, visible
IDs, wire finish, E2E/TTFT/TPOT, cold-cache and DONE proof.

Summary fields are `metric={name,direction,value_ms}`, `arm_scores_ms`,
`case_medians`, `category_scores_ms`, aggregate `ttft_ms/tpot_ms`,
`native_median_e2e_ms`, `peak_memory_bytes`, `output_occurrences=1920`,
`same_source=true`, `speed_admission=false` and `selected_api`. The primary is the
geometric mean of all40 arm scores; each arm averages logarithms within each
category and then equally across the four categories. Case statistics are
medians of all40 measured observations. TTFT/TPOT aggregate those case medians by
the same category weighting; undefined TPOT cases are skipped only when their
availability is unchanged across every arm. Native completion is a diagnostic
median of640 observations.

`BENCHMARK_JSON` emits schema `enginetailor.public_realqa_benchmark.v1`,
`status=PASS`, full source/environment bindings, summary,
`evidence_directory="public-realqa-bench"` and a receipt descriptor
`{path:"public-realqa-bench/receipt.json",sha256:...}`. `receipt_sha256` is an equal
alias. Canonical object hashes use UTF-8 compact JSON with sorted keys and
`ensure_ascii=false`; raw file hashes remain separate. The literal protocol's
canonical SHA256 is
`b5db030d184256a2b26481ca8af6a3800fe5acc37b816f0f22320107ee668b83`.

Numerical quality keeps stage observations before/after reference collection,
candidate load, Session and selected-stream predictions, the diagnostic and
candidate close. Scores, raw trajectories/predictions, allocator statistics,
system swap counters and current source identities are written before resource
guards can raise. The guard covers the entire original oracle/import/load/
generation/diagnostic/close lifetime; the phase observations never move its
boundary. With external evidence configured, durable per-invocation records live
under sibling `public-realqa-quality`; a failure preserves those records and
emits `QUALITY_FAILURE_JSON` without a green aggregate verdict.

The new version1 delivery must opt into the independently reviewed
`enginetailor.public_realqa_review.v1` qualification contract. The qualifier
opt-in has exactly `schema`, `selected_api`, `suite_sha256`, `inputs_sha256` and
`protocol_sha256`; the adapter rejects its absence or different pins. Its actual
tokenized fixed-suite inputs and instantiated generation API must match those
review declarations. The qualifier
recomputes this proof, exact43 receipt, all40 arms and all summaries; then joins
all1920 full output occurrences to the exact public infer16 payload. An identified
agent/human reviewer reads all complete original/infer pairs and records a reason
and verdict for every case, including identical answers. A mismatch is missing
bound review and blocks this fixed join; it is not a universal token-identity
definition of semantic correctness. Variable outputs need further complete
semantic review. The qualifier binds the exact orphan target commit, target
manifest, promoted/tool source commits, original reference receipt, infer answers
and benchmark evidence. Review-only resume reuses collected evidence without
rerunning models or extending the campaign deadline.

CPU verification uses `python -m pytest -q tests/test_target_m4_realqa.py`; it
includes the minimal projected import closure, real loopback SSE with a fake
CPU runner, forced trajectories/EOS and cleanup, numerical aggregate verdicts,
full receipt recomputation, raw failure retention and owned subprocess signals.
Only final exact-hardware public qualification can establish hardware delivery.
