# Clef ecosystem review

Reviewed 2026-10-10 by gpt-6-astra / xhigh, agent /root/ecosystem_review.
CPU and online source inspection only. No model execution, local latency,
memory result or runtime qualification is claimed.

## Fixed discovery target

The canonical target is in broad.json and intake.json. Machine precision is
mlx_affine_q4_g64. It means the existing affine 4-bit, group-64 backbone,
with the supplied unchanged BF16 joint head and vision tower. Text-only
execution does not authorize deleting or replacing those weights. The target
uses the pinned Clef model revision, MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM
0.7.4, Apple M1 Pro with 16 GiB unified memory, one accelerator, serial B1
requests, total input at most 4096 and truncate=False. The runtime versions
are the intended isolated environment, not a receipt that it executed.

## Source findings that affect the first trial

The [pinned Clef loader](https://huggingface.co/mlx-community/clef-flash-4bit/blob/b5adbe2c3a95200d4bf04a0727c8ec457157d5e1/clef_mlx.py)
runs a Qwen3.5 backbone followed by its joint schema head. It returns a
distribution over every supplied option. Its text path calls the text
model's hidden-state forward directly, then reads only needed lexical
embedding rows from the output matrix. A full vocabulary generation path
would change the work. The upstream card explicitly requires this loader
instead of the LM/VLM generation entry points.

Stock backend=auto tests for vision weights and chooses VLM for this
checkpoint. Preserve that callable selection in the reference. Config has
32 backbone layers, full attention every fourth layer, hidden width 4096,
16 attention heads, 4 KV heads and attention head width 256. GDN uses
16 key heads and 32 value heads, both width 128. The joint head has width
1024, 2 routing layers, 4 transformer layers, 16 heads and feedforward
width 4096. Those are source facts, not profile shares.

[MLX-VLM language.py](https://github.com/Blaizzy/mlx-vlm/blob/00093678a1f6bd513212d94778ffc381d6d731bf/mlx_vlm/models/qwen3_5/language.py)
imports its own gated_delta implementation. Its GDN q/k normalization
passes epsilon 1e-6 to fast.rms_norm. In contrast,
[MLX-LM normalize_qk](https://github.com/ml-explore/mlx-lm/blob/a9bd8af5c02118882af735cef60705d2efce9fd0/mlx_lm/models/gated_delta.py)
scales the L2-normalization epsilon by inverse head dimension before calling
RMSNorm. This is a concrete reason an LM-only loader switch needs new parity
evidence. It is not a diagnosis that either library is wrong.

[VLM gated_delta.py](https://github.com/Blaizzy/mlx-vlm/blob/00093678a1f6bd513212d94778ffc381d6d731bf/mlx_vlm/models/qwen3_5/gated_delta.py)
uses its Metal recurrent kernel when GPU execution and use_kernel permit.
The chunked scan is selected in the non-kernel fallback for multi-token
scalar gates. MLX-LM 0.32.0 instead has a packed Metal route with explicit
mask, Dk, Dv, gate-dtype and state-dtype conditions. Clef's dimensions fit
some conditions, but source fit does not prove which binary executes or
that a transplant preserves the complete decision distributions.

The head already calls fast.scaled_dot_product_attention. The selected
backbone uses fast normalization and existing compiled activation/gating
helpers. Measure the complete consumer before crediting any new fusion.
[MLX compilation](https://github.com/ml-explore/mlx/blob/64ea011cb65f14d9ce2737e60db9a4ae91ed7441/docs/src/usage/compile.rst)
requires care with state, changing shapes and captured constants.
[Custom Metal documentation](https://github.com/ml-explore/mlx/blob/64ea011cb65f14d9ce2737e60db9a4ae91ed7441/docs/src/dev/custom_metal_kernels.rst)
documents generated signatures, default contiguous-input copies and safe
math. These conditions must be checked against the installed binary.

## Candidate dispositions

Each row has exactly one corresponding intake decision. Admission permits a
bounded trial after the trusted bootstrap and stock profile. It does not
select a default or qualify an implementation.

| Candidate ID | Disposition | Reason and boundary |
|---|---|---|
| clef-mlx-stock | admitted_for_trial | Required immutable same-precision reference and reuse baseline. Preserve loader, template, lexical rows, BF16 head and raw probabilities; set max_length=4096 and truncate=False explicitly. |
| mlx-core | admitted_for_trial | Compiler, fast operations, packed QMM and custom Metal are plausible mechanisms on the target runtime. Trial only profiled complete consumers with fixed rounding, input and output work. |
| mlx-vlm | admitted_for_trial | Supplies the stock Qwen3.5 implementation selected by Clef auto. Preserve model/weight-key closure, joint head and fresh request state; no generic generate API. |
| mlx-lm | deferred | Distinct normalization and packed GDN route justify focused inspection after stock profiling. Do not swap the reference loader. A new bounded kernel-reuse task must pin complete state/output comparisons first. |
| clef-official | rejected | The full original BF16 PyTorch runtime is outside this fixed MLX 4-bit target and 16 GiB campaign budget. Keep its architecture and published evaluation as external evidence; do not download another weight copy. |
| metal-kernelwiki | deferred | Mandatory knowledge retrieval is complete below. Direct code import is deferred because this revision contains no repository LICENSE file and its local experiment records are external. Knowledge use does not assert target gains. |
| decision-index | deferred | Useful native evaluation definitions, with explicit edition 0.2.1 versus current 0.3 boundaries. Whole-suite reproduction and inaccessible private components are outside this bounded performance campaign. |
| typed-decisions | deferred | The pinned 400-request public test set already belongs to final quality reporting. Its synthetic teacher distributions cannot select prompts, temperatures or candidate formulas. No new dataset acquisition is needed. |

The broad snapshot uses coverage=partial. Required target sources are pinned,
but no stock profile or exhaustive alternative-runtime survey exists yet.
Search covered runtime/model conversion, compiler/graph, memory/scheduling,
kernel libraries/DSLs, quantization, communication and benchmarks. MLX/VLM
provide the relevant Apple path. Distributed communication has no work in a
one-accelerator serial request. Continuous batching, speculative generation,
decode KV quantization and cache reuse are outside this single-forward task.
This records workload inapplicability, not a claim that all backend floor
items have been measured or completed.

## Metal KernelWiki retrieval

Repository HEAD was clean and exactly
8e3f14dbc198a9379e55dee5a31938dde085101f. Read the required
skill/metal-kernelwiki/SKILL.md, README.md and
references/optimization-workflow.md before querying. Read the pages below
and the catalog's registered source metadata. source-receipts.json pins their
content hashes and source IDs.

| Page ID | M1 Pro / MLX applicability |
|---|---|
| measurement | Evaluate all requested probabilities, distinguish construction from completed GPU work, keep cold/steady timing separate, retain every paired sample. Apply to request latency, not decode tokens/s. |
| mlx-execution | Start with existing fast operations and pure compiled tensor boundaries. Shape-dependent Python branching and mutable captured state need explicit checks. |
| quantized-matmul-validation | Preserve packed weights/scales/biases. Separate quantization error from implementation error; compare full rows and actual layouts. M4/0.31.2 QVM failures and upstream 0.32.3 reports are diagnostic leads only. |
| mlx-residual-rms | Retain BF16 rounding and the real residual output contract. A single-output microbenchmark cannot qualify a dual-output consumer. M4 timings do not predict this model's gain. |
| metal-capabilities | Query device/SDK/pipeline support before MSL work. M5 Neural Accelerator results do not transfer to M1 Pro. No hardware family, occupancy or instruction claim comes from this CPU review. |
| msl-programming | Generated pointer address spaces, small inputs, offset/strides, complete collective participation and output tails are correctness obligations. |
| msl-optimization | Register lifetime, shared-memory staging, threadgroup size and specialization are measured tradeoffs. CUDA shared/register partitions are not portable M1 Pro settings. |

Relevant registered source IDs include mlx-compilation, mlx-custom-metal,
mlx-eval-api, mlx-synchronize-api, mlx-sdpa-api,
mlx-splitk-precision-4613, mlx-prefill-dequant-4621,
local-mlx-residual-rms-20261007, apple-capabilities,
apple-msl-spec-41 and local-msl-usage-20261007. Their exact catalog records
and every source associated with the selected pages are pinned in
source-receipts.json. Wiki experiment artifact_ref values refer to records
outside that repository; this review did not replay them.

## Repository recipes and concrete use

Read recipes/INDEX.md and these records. Their historical verdict labels
remain scoped to the original target.

| Recipe ID | Use for Clef |
|---|---|
| compile-fusion-of-parity-mandated-seams | Investigate local tensor fusion, complete backbone block and complete tensor forward separately. Preserve dtype/order and explicit state. Existing M1 Pro/M4 evidence makes this a reasonable method, but Clef has a single-forward decision head rather than a decode loop. No transferred percentage or old minimum effect-size bar applies. |
| projection-weight-fusion | Consider only after profiling sibling projection plus split/layout consumers. Large input-token row counts and strided normalization can erase a GEMM benefit. Prior M4 trials missed stability, so concatenation alone is not evidence. |
| hybrid-shared-register-state-residency | A GDN state-traffic hypothesis if stock profiling shows recoverable share. Its CUDA 92/36 partition, occupancy and latency numbers do not apply to Metal. Preserve the ordered recurrence and actual FP32 state. |
| mlx-foreign-provider-ordering-and-array-lifetime | Relevant only if a foreign Metal provider is proposed. The same M1 Pro/MLX version is useful evidence for ownership/order checks; its full-model trials failed. Prefer existing MLX operations first. |
| native-fragment-reachability-gates-fuse | Count/trace selected candidate execution on the full request, especially when VLM and LM expose similar names. Set flags and import success do not establish reachability. |
| single-launch-bytes-set-the-bandwidth-roofline | Use measured target-size traffic/completion baselines when estimating recoverable bandwidth share. A datasheet bandwidth ratio cannot justify a custom QMM trial. |

## First bounded actions

Freeze stock selected callables, all consumed assets and complete input IDs
before candidate code. Profile host encoding, backbone full attention/GDN and
QMM, lexical-row extraction, joint routing/attention and probability
materialization. Select timing inputs from the permitted dev/length inputs
before observing candidate results.

After A/A calibration, nominate few distinct mechanisms by recoverable
complete-request share. Compile scopes and MSL scopes are separate hypotheses.
Every candidate retains the objective's probability-vector, top-label,
high-margin, task-quality, corrupt-output and state-isolation gates plus the
prospectively fixed paired stability rule. No headroom numbers are available
from this review. The manager must obtain them before optimization dispatch.

