# GDN scheduling source review

Prepared 2026-10-10 by gpt-6-astra/xhigh, `/root/gdn_source_review`. Source and existing evidence inspection only. No MLX import, model request, GPU operation, runtime edit, task edit, dispatch or campaign-state change occurred.

The first GDN candidate should reuse MLX-LM 0.32.0's packed recurrent Metal kernel at the existing VLM recurrence boundary. Keep VLM's Q/K normalization, gate computation, projections, convolution, output norm and output projection unchanged. This candidate needs a prospective focused-intake admission because `mlx-lm` remains deferred. The installed chunked path is reachable through an explicit kernel bypass, but its clipping and numerical schedule make it a less conservative first trial. No candidate in this report has measured performance or correctness on Clef.

## Fixed source and measured scope

The reviewed campaign checkout is `../enginetailor-campaign-clef-flash9b-m1pro-mlx-12h-20261010` at `a12463d0fb7a303a72cf5329095e8eab570a7488`. Its `enginetailor/models/clef_flash/engine.py` still delegates to `load_stock`. Installed packages are MLX 0.32.3, MLX-VLM 0.7.4 and MLX-LM 0.32.0. The target remains B1, one complete text forward, input length at most 4096, unchanged affine Q4/group64 weights, BF16 activations/head and FP32 recurrent state.

All installed paths below are relative to `$ET_DATA_ROOT/clef-flash-env/lib/python3.11/site-packages/`. CPU hash checks matched each source against its installed wheel RECORD. The GDN Git blobs also match the already archived [remote source receipts](../../../targets/clef-flash9b-4bit-m1pro-text-b1-4k/ecosystem/remote-source-receipts.json).

| Source | SHA256 | Existing immutable provenance |
|---|---|---|
| `mlx_vlm/models/qwen3_5/language.py` | `bdeb2cb3e01338b9cfdb2a5fac7f021265dda62d81d75b952136d38839d4b953` | MLX-VLM `00093678a1f6bd513212d94778ffc381d6d731bf` |
| `mlx_vlm/models/qwen3_5/gated_delta.py` | `c3eca0ae56026626a3302a08b8ce8a69f7fe7fdb08b41d94f27ad012d6c3270c` | Git blob `3c981d5585a37f7f2da37f8d869153b0c7dd20f3` at that VLM commit |
| `mlx_lm/models/gated_delta.py` | `f69e837ea68641dbb06fdb5dcc024a9a7e1d9353f08ae58c05275253a0c39428` | Git blob `36391f09e472e1b03955cfacee4613aa81e05bea`, MLX-LM `a9bd8af5c02118882af735cef60705d2efce9fd0` |
| `mlx_lm-0.32.0.dist-info/licenses/LICENSE` | `ccfab7ccb2ea306f71531c8ca77bb55507606cd90768b1e32b8b52ab5b48cf01` | MIT; Git blob `98ff47b9ef9d4ac9f1a4bde3db13dd27456c5ea1` matches the archived license receipt |

The [stock profile](stock-profile.json), SHA256 `eeaddc9c5c18ffe1a7d30ac7e3be1c3887a4b63ebaf1af43141e1c62a12e099b`, records 24 `gated_delta_kernel` calls per plain request and no chunked calls. Its 868.90554 / 3828.296456 / 7849.426123 ms values at T405 / T1873 / T3514 time the complete `Qwen3_5GatedDeltaNet` consumer. `profile-stock.py:149` wraps that class, not the recurrence kernel alone. They include projections, convolution, normalization and output projection. Synchronized interventions alter scheduling. They establish a consumer worth examining, but neither recurrence wall share nor a recoverable request-time ceiling.

## Actual current execution

1. `reference.py:459–483` obtains hidden states in one call to the VLM text model and evaluates the joint-head outputs. It passes no cache. There is no autoregressive generation loop or full vocabulary projection.
2. VLM `language.py:1194–1195` replaces absent cache with one `None` per layer. `_create_qwen3_5_ssm_mask:189–193` returns `None` for this path. The layer loop at `1322–1329` supplies that mask to the 24 linear-attention layers.
3. `Qwen3_5GatedDeltaNet.__call__:1053–1101` forms QKV, z, b and a for all T rows; prepends three zero convolution-history rows; runs the depthwise Conv1d and SiLU; splits Q/K/V; and normalizes Q/K. The token-independent projections already consume the full sequence.
4. Config fixes Hk=16, Hv=32 and Dk=Dv=128. Therefore normalized Q/K are `[1,T,16,128]`, V and Y are `[1,T,32,128]`, a/b are `[1,T,32]`, and state is `[1,32,128,128]`. VLM normalization passes epsilon `1e-6` directly to RMSNorm, scales Q by `1/128` and K by `1/sqrt(128)`, at `language.py:1038–1042`.
5. `language.py:1103–1113` calls its own package-local `gated_delta_update` with `use_kernel=not self.training`. The recorded recurrent calls confirm that inference used the kernel branch. VLM `gated_delta.py:435–449` computes positive decay g and sigmoid beta, allocates zero FP32 state, and selects recurrent Metal whenever kernel use, GPU and Metal are available. Scalar a and per-head A_log imply scalar g `[1,T,32]`; the float32 A_log conversion establishes FP32 decay computation. Actual gate/state dtype and no-mask assertions still belong in a candidate trial receipt.
6. VLM MSL `gated_delta.py:29–97` assigns one SIMD group to one value row. Each lane keeps four float state entries and loops over all T tokens. It performs two `simd_sum` reductions per row/token. Explicit state loads precede the token loop and stores follow it. The launch is `grid=(32,128,32)`, `threadgroup=(32,4,1)` at `206–207`. This is 1024 threadgroups by source geometry, not measured occupancy.
7. The consumer applies the existing gated norm and output projection at `language.py:1121–1122`. Its final recurrent state is returned then discarded because no cache is supplied. Full state comparison remains valuable for a replacement's boundary contract.

The source already avoids explicit per-token global state loads/stores. A proposed state-staging optimization must establish spill or another measured cost first. Source arrays alone do not prove register residency, but there is no source-level repeated-state-traffic mechanism matching the CUDA recipe.

## Available alternatives and their risks

| Alternative | Reachability and mechanism | Risk and current disposition |
|---|---|---|
| MLX-LM packed recurrent MSL | `mlx_lm/models/gated_delta.py:247–371,429–494`. Four lanes own one value row; eight rows share a SIMD group; each lane holds 32 FP32 state values. Launch becomes `(32,16,32)` with threadgroup `(32,2,1)`, or 256 groups. Preserves ordered token recurrence and output/state dtypes. | Recommended first reuse screen after intake admission. More per-lane state and fewer groups can alter occupancy/spilling. Explicit butterfly reduction requires direct comparison to VLM `simd_sum`; a source comment about bitwise equivalence is not M1 Pro evidence. |
| Existing VLM chunked scan, C=64 | `qwen3_5/gated_delta.py:288–379`. `use_kernel=False` reaches it for T>1 and scalar g. Parallel intra-chunk matmuls plus a 63-step triangular inverse and a T/64 state scan replace the recurrent Metal loop. | Later algorithmic candidate. It clips g to `[1e-6,1]`, uses log/cumsum/exp, repeats Q/K heads and converts Q/K/V to FP32. It changes reduction order and can change the recurrence when g is below the clip. Its quoted CUDA advantage compares against the ops loop, not the existing Metal kernel. |
| Same VLM MSL, different threadgroup | Reuse the exact scalar unmasked source and grid with `threadgroup=(32,2,1)` instead of `(32,4,1)`. Groups operate on independent rows and the source has no cross-SIMD scratch or barriers. | Smallest separate Metal scheduling trial already within the admitted MLX/VLM family. It doubles threadgroup count, preserves each SIMD's arithmetic, and may change scheduling/resource allocation. No speed evidence; do not combine it with packed reuse in the same first trial. |
| Sequential MLX ops | VLM `gated_delta_ops:213–258` loops in Python and calls a compiled single-step helper. | Debugging comparator for the recurrence, not a plausible first speed candidate against one existing recurrent Metal call. |

Packed eligibility at MLX-LM `449–456` requires no mask, scalar g, Dk=128, Dv divisible by 8, FP32 g and FP32 state. Clef's source path satisfies these conditions. Arbitrary T is supported, so 405/1873/3514 do not need padding. Source-level eligibility is distinct from observing the selected Metal pipeline. The current `MLX_GDN_PACKED` flag affects MLX-LM's module only; changing it cannot speed up the current VLM import path.

The packed implementation keeps each four-element sequential partial and replaces the final full-SIMD reduction with a local tree plus XOR1/XOR2 shuffles. MLX-LM also provides `gated_delta_kernel_xtree:497–529` as an explicit-tree comparator. Compare packed versus both that comparator and the actual VLM incumbent. Do not replace the incumbent reference with xtree to hide an observed VLM difference. Keep BF16 inputs/output, FP32 state, and every cast unchanged.

A complete LM loader swap is out of scope. MLX-LM's `normalize_qk:33–44` scales the normalization epsilon by `1/128`, unlike VLM. Reusing LM normalization or its model class introduces a separate numerical change. Reusing only its precomputed-g kernel avoids this mismatch. Similarly, preserve VLM's `_compute_g_beta` helper rather than replacing the whole update function.

Chunked tails add 43 / 47 / 6 neutral rows at the three observed lengths. The implementation uses q=k=v=0, g=1 and beta=0 for those rows and slices outputs back to T. Its general masked path preserves state using g=1/beta=0 but does not explicitly zero masked Y as the current Metal kernel does. This does not affect the current no-mask target, but prevents claiming general mask equivalence. The chunked implementation also issues `mx.async_eval(Y,S)` at its boundary, changing evaluation scheduling. At T3514 its three FP32 Q/K/V arrays after head repetition and padding alone represent 165 MiB; matrix workspaces add more. That is a shape-derived size, not a measured peak. C=64 is an upstream default, not a measured M1 Pro optimum.

## Smallest implementable candidate and falsifiers

Use a target-owned selected GDN forward for the 24 affected instances. Keep the original forward's operation order and objects; change only the call at the prepared Q/K/V/g/beta/state boundary to the pinned LM packed kernel. Resolve selection when constructing the engine and assert the exact supported no-cache/no-mask/dtype/shape contract. Preserve a stock fallback for shapes outside that contract. Do not modify installed packages or globally replace the VLM function used by the trusted reference.

The packed kernel is already implemented, so this trial needs no new MSL arithmetic. A target-local forward is necessary because the stock class offers no kernel-injection argument. Any imported private helper or copied licensed source must be recorded in the candidate's dependency/source closure. Keep the license notice with any substantial copied implementation. Avoid ambient environment flags selecting the candidate; the target's construction must make its selection explicit.

Falsifiers for the proposed trial:

- Prepared tensors violate packed eligibility, route counters still reach the unmodified recurrent implementation, or different same-shape inputs reuse stale data.
- Complete Y or FP32 final-state comparisons reveal unacceptable drift; the registered request probability/vector/top-label checks fail; or the corrupt-output control fails to detect corruption. Test exactness as a diagnostic without turning it into an unregistered acceptance rule.
- The packed core or enclosing complete GDN consumer is slower at representative real lengths, preparation/copies remove the saving, or complete requests fail the registered timing or memory rule.
- The source-level state packing causes increased resource pressure without useful completed-request benefit. Without compiler/profiler evidence, report that outcome without asserting spills as its cause.

For the launch-geometry alternative, the falsifier is unchanged/slower complete GDN and request time or any changed result. Do not claim that a legal smaller group must improve occupancy or performance.

## Prospective intake and request accounting

The registered [focused intake](../../../targets/clef-flash9b-4bit-m1pro-text-b1-4k/ecosystem/intake.focused.json) still defers `mlx-lm`. Existing admission of `mlx-core`/`mlx-vlm` does not admit this deferred external implementation. Prepare a new focused review and intake revision that narrowly changes `mlx-lm` to `admitted_for_trial` for the packed scalar-gate recurrence only. Bind this report, the installed source/RECORD comparison, existing immutable source/license receipts, exact eligibility and complete-state/output comparison protocol. Keep LM loader and normalization substitution deferred. Register the new intake digest before compiling and dispatching a new bounded task. Do not edit an active task contract or rewrite historical intake evidence. This report performs none of those mutations.

The request-cap baseline protocol (local record, not distributed) supersedes the old full-per-round plan in POST-PROFILE-OPTIONS. A future round gets 20 complete model requests total, including warmups, timing, correctness and supervisor verification. The current trusted schedule allocates 16 worker requests and 4 verifier requests: baseline warmup plus six timings, candidate warmup plus six timings and two additional correctness cases, then independently warmed candidate/baseline anchor timings. No extra capture run fits outside that schedule. If real tensor capture is needed, it must be attached to an already authorized request with an explicit timing boundary; it must not contaminate a measurement labelled uninstrumented or silently consume another request. Otherwise retain the source inference and use the unchanged trusted schedule directly.

Reuse the 542 frozen originals at their existing manifest. Full 542-case collection/review is reserved for the independently selected final best implementation. This report creates no new original answers and grants no acceptance, source promotion, scientific closure or delivery qualification.

## Reused lessons and evidence limits

- `gdn-prefill-flashinfer-conventions` is a WIN on its recorded RTX5070 regime and a failed transfer to SM100 service cases. Its relevant lesson is to preserve gate representation, normalization, state dtype and state layout. FlashInfer/CUDA code and its performance do not transfer to Metal.
- `hybrid-shared-register-state-residency` is a measured CUDA WIN, including a later paired-norm change. The current Metal kernel already holds its explicit state array across T and performs no per-token state-buffer accesses. The CUDA 92/36 split and performance numbers supply no candidate setting here. Investigate a new state-staging hypothesis only with Metal evidence for the missing precondition.
- `batch-token-independent-projections-around-causal-state` is a CUDA WIN. Clef already projects all T rows before its ordered recurrence, so there is no missing token-batching opportunity of that form in the selected source.
- `hoist-weight-preparation-across-causal-prefill-tiles` has CUDA WINs and a later stateful STOP. Clef's current source has one layer-major full-sequence call per layer. No repeated per-tile weight preparation was found in this GDN path, so that mechanism is not established here.

The owner KernelWiki checkout is exactly `8e3f14dbc198a9379e55dee5a31938dde085101f`. Read its skill, README and `references/optimization-workflow.md`, then retrieved `msl-optimization`, `msl-programming` and `measurement`; also consulted `msl-gemv`. A GDN keyword query supplied general pages, not a GDN-specific benchmark. The applicable guidance is to inspect actual strides/generated signatures, distinguish register arrays from proven residency, preserve collective participation and reduction semantics, and compare completed outputs and requests. Its M4/MLX0.31.2 examples are not M1 Pro/MLX0.32.3 results. Its subgroup GEMV failures support testing cancellation/reduction order; they do not show that this packed GDN kernel is wrong. No KernelWiki code was copied and no web retrieval was needed.

Missing evidence remains recurrence-only timing, actual pipeline/resource data, saved real Q/K/V/g/beta/state tensors, packed-versus-incumbent output/state parity, and complete candidate request results. The source review establishes a concrete reachable trial and rejects several unsupported transfer assumptions. It does not establish an optimization win.
