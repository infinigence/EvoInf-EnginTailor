# Focused GDN recurrence admission review

Reviewer: gpt-6-astra/xhigh, /root/ecosystem_review, 2026-10-10.
Prospective metadata only. No package change, MLX import, model request, source
edit, task edit, campaign-state mutation or registration.

## Narrow admission

Change the existing mlx-lm decision from deferred to admitted_for_trial ONLY for
the packed scalar-gate recurrent kernel in MLX-LM 0.32.0, immutable commit
a9bd8af5c02118882af735cef60705d2efce9fd0. All eight candidate identities remain
unchanged. The other seven dispositions/reasons and their evidence remain
unchanged. The prior mlx-lm deferral and its evidence remain directly pinned by
intake.focused.json and this revision's source receipts.

The permitted substitution is at the prepared Q/K/V/g/beta/FP32-state boundary.
Reuse the pinned packed branch of gated_delta_kernel, or its exact pinned
packed kernel object with a source-reviewed adapter. Resolve selection once
when constructing the target and prove that admitted shapes reach that packed
implementation. An ambient flag or an unobserved fallback is not route evidence.

Complete MLX-LM loader/model substitution, normalize_qk, compute_g,
compute_lower_bound_g and the complete gated_delta_update replacement remain
EXCLUDED. Chunked/ops/unpacked recurrences and changes to recurrence arithmetic
are not admitted by this decision. The explicit-tree helper may be used only as
a secondary diagnostic comparator; the actual VLM incumbent remains the
reference.

Preserve VLM's existing projections, convolution, _normalize_qk including its
epsilon/scales/casts, _compute_g_beta including beta's actual dtype, input/output
ordering, gated norm, output projection and unchanged joint head. Do not move
normalization inside the new kernel or replace VLM's positive-decay computation
with another library's gate convention.

## Exact contract and missing evidence

The source contract is text-only B1, no persistent cache, no mask, scalar g,
Hk=16, Hv=32, Dk=Dv=128. Prepared Q/K are [1,T,16,128], V/Y are [1,T,32,128],
g/beta are [1,T,32], and state is [1,32,128,128]. Check the actual tensors before
selection: BF16 Q/K/V/Y, FP32 g and recurrent state, no mask, three-dimensional
scalar g, Dk=128 and Dv divisible by eight. Preserve supplied initial state and
returned FP32 final state. No token padding or skipped rows are justified here.

Before the same fixed 20-request full-model gate, compare every Y element AND
every FP32 final-state element against the original VLM recurrence on identical
prepared inputs/state. Include the real target length regimes and different
values at the same shape, finite/shape/dtype checks and sensitive reduction/
cancellation cases. Pin prepared input hashes, both complete outputs/state
hashes, exact callable/source identities, comparison metrics and prospective
operator tolerances. Bitwise equality is useful diagnostic evidence, not an
invented replacement for the registered probability gate. Packed-versus-xtree
agreement alone cannot satisfy the VLM comparison.

Synthetic or already-saved prepared tensors can support this operator screen.
A fresh complete-model capture consumes the same round allowance and cannot be
added outside the fixed 16-worker/4-verifier schedule. Attaching observation to
an authorized request must be explicit and cannot be labelled uninstrumented
timing. No full-stock recollection is permitted. The final selected best alone
retains full independent qualification.

The source review identifies a plausible reachable kernel, not measured
correctness or performance. The profile's 24 GDN calls cover the complete
projection/convolution/normalization/recurrence consumer; its times are not
recurrence-only time or recoverable share. More state per lane and fewer groups
can change resource pressure. This review claims no M1 Pro gain or spill cause.

## Provenance

[SOURCE-REVIEW.md](SOURCE-REVIEW.md) is a byte-identical frozen copy of the
independent GDN scheduling review. [source-receipts.json](source-receipts.json)
pins that source review, the previous intake and decision, existing immutable
remote receipts, installed source and wheel RECORD matches, MIT license,
stock profile and relevant recipe/wiki sources. The immutable source URLs and
candidate Git revision are also recorded in [snapshot.json](snapshot.json).

The installed LM GDN source SHA256 is
f69e837ea68641dbb06fdb5dcc024a9a7e1d9353f08ae58c05275253a0c39428;
its Git blob is 36391f09e472e1b03955cfacee4613aa81e05bea.
The installed MIT license matches Git blob
98ff47b9ef9d4ac9f1a4bde3db13dd27456c5ea1. The VLM GDN and language source files
also match their previously pinned Git blobs and wheel RECORD hashes.
No new package download or modification was needed.

The governing transferable recipe is gdn-prefill-flashinfer-conventions:
preserve normalization, gate representation, state dtype and layout across a
provider boundary. Its CUDA implementation/performance is not being reused.
The current VLM MSL already holds explicit state across T; this evidence does
not establish the repeated-state-traffic precondition of
hybrid-shared-register-state-residency. KernelWiki M4 examples are verification
guidance only.

## Registration boundary

intake.gdn.json is prospective. Another independent review must precede any
later register-intake --replace, after active task verification and with no task
active. The new TASK must bind its exact digest and name this narrow recurrence
scope. The active compile TASK and all historical intake bytes stay unchanged.

