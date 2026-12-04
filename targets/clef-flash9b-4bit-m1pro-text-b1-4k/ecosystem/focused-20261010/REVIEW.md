# Focused MLP/QMM discovery review

Reviewer: gpt-6-astra/xhigh, /root/ecosystem_review, 2026-10-10.
New evidence only. No model execution, candidate code, dispatch, intake
registration or change to an existing bound artifact.

[snapshot.json](snapshot.json) is the canonical focused snapshot.
[source-receipts.json](source-receipts.json) pins measured inputs, installed and
upstream source identities, recipe files, four owner-wiki pages and their 36
registered source records. [issue-4621.json](issue-4621.json) records the mutable
issue's retrieval metadata and body digest. The issue was open when retrieved.

## Evidence and changed trial order

The completed stock profile is bound at SHA256
`eeaddc9c5c18ffe1a7d30ac7e3be1c3887a4b63ebaf1af43141e1c62a12e099b`.
Its nine recorded bindings were rechecked.

Observed MLP inputs are BF16 [1,T,4096] for T=405,1873,3514.
Each request has 64 gate/up calls using packed [12288,512] weights and 32 down
calls using packed [4096,1536] weights. The complete 32-MLP diagnostic totals
are 2220.36, 9722.90 and 18506.99 ms respectively, larger than the other
synchronized component groups. These intervention times rank investigation
targets; they are not additive GPU times or recoverable shares.

Two existing admitted candidates receive focused review:

| Candidate | Evidence | Trial implication |
|---|---|---|
| mlx-core, MLX 0.32.3 at 64ea011cb65f14d9ce2737e60db9a4ae91ed7441 | QuantizedLinear consumes stored weights/scales/biases; pinned dispatch and compiler source are identified by Git blob hash. Issue 4621 examines the exact logical [12288,4096] Qwen3.5-9B projection and version on a different M2 Max. | First compare stock packed QMM with per-call dequantize plus dense matmul inside the complete MLP consumer, charging conversion and memory. Compare a separate local compilation boundary; do not assume GEMM fusion. |
| mlx-vlm, 0.7.4 at 00093678a1f6bd513212d94778ffc381d6d731bf | The MLP is down(compiled-swiglu(gate(x),up(x))). MLP swiglu and the GDN gated-norm helper are distinct observed entries. | Preserve the selected stock consumer, BF16 rounding and joint head. A wrapper around SwiGLU alone does not introduce an absent activation compilation. |

The source-based inference is that the pinned split-K rule returns ordinary
QMM for these large M/N shapes. No trace in this record identifies the loaded
GPU pipeline, and no target alternative was timed. The issue's performance
percentages, shape cutoff and memory claim are not transferred. Owner-wiki M4
primitive observations also remain external evidence.

The refined order is a bounded same-packed-weight complete-MLP execution screen,
then a separate local MLP or norm/MLP/residual compilation screen. Retain all
real-input output differences, memory costs and slow cases. A resident dense
diagnostic is a different memory contract; it cannot qualify a per-call route.
A surviving option still needs all eight timing strata and the complete fixed
quality and paired-stability gates. Full block and complete backbone-plus-head
forward compilation remain separately pending. Neither is closed by a local
result or the absence of CUDA.

Relevant recipe lessons are complete-consumer measurement and reachability,
projection fusion's layout/rounding risks, and separate compilation scopes.
Exact recipe hashes are in source-receipts.json. No historical WIN or M2/M4
number is a Clef/M1 Pro result.

## Prospective intake decision

No new candidate admission or target/precision change is proposed. Existing
mlx-core and mlx-vlm admission already covers these library APIs and bounded
reuse mechanisms; deferred mlx-lm loader/GDN substitution remains deferred.

A NEW prospective intake revision is needed if the next task is to bind this
focused snapshot as its canonical discovery evidence. After the active task's
independent terminal verification and while no task is active, prepare a new
intake file retaining the original broad snapshot and all eight candidate
decisions, append this snapshot with stage=focused, and attach this review and
its receipts to the relevant decisions. Review and register that new path/hash
with --replace; preserve the original intake.json unchanged. This is a future
manager action, not performed here.

The campaign materializer copies only directly pinned snapshot/decision
artifacts. Directly pin this review, source-receipts.json and issue-4621.json
in that future intake if workers need them. A prose link or a nested hash in a
receipt does not cause automatic materialization. The same immutable candidate
IDs/names/repositories/revisions/roles/licenses and exact discovery target were
preserved, so the broad and focused records can be combined without identity
conflicts.

The inherited target contains wording about the broad pass's CPU inspection and
pending environment receipts. It is preserved byte-for-byte for identity
compatibility; the later runtime device/profile facts live in this focused
evidence and do not retroactively edit the broad record.

Until replacement, the active task and supervisor keep their existing intake
hash. This focused review grants no execution before the baseline prerequisite
has verified, no runtime-source promotion and no coverage closure.

