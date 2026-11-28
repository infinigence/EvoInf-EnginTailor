---
id:          hoist-weight-preparation-across-causal-prefill-tiles
op:          e2e.pipeline
technique:   scheduling
bottleneck:  repeated-layout-preparation
hardware:    sm_89 (RTX 4090)
regime:      prefill B=1, Qwen3.8-27B AWQ, 1064 prompt tokens; accepted path uses sixteen layer-major M64 tiles plus a five-M8 tail, and the enclosing padded-seventeenth-M64 composition has passed its stateful screen
verdict:     WIN
effect:      full-runtime TTFT 4.902976833->4.231712349 s (-13.69%), e2e -8.57%, TPOT +0.20%, exact 5/5; padded mixer-only tail independently passed 1.490209334->1.391733535 s (-6.61%) under semantic/provenance gate v1
evidence:    exact four-layer screen plus independent full-service gate; manifests runs/apxinf-qwen38-27b-rtx4090-layer-major-prefill1k/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-layer-major-prefill1k/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json; padded-tail and complete-stateful transfer screens at runs/apxinf-qwen38-27b-rtx4090-tail-padded-marlin-m64-screen/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-fullprompt-composition-screen/evidence/EXTERNAL-ARTIFACTS.json; rejected all-family runtime, role-selective discriminator, gate calibration, and final mixer WIN at runs/apxinf-qwen38-27b-rtx4090-fullprompt-padded-m64-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-role-selective-screen/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-semantic-provenance-gate/evidence/EXTERNAL-ARTIFACTS.json, and runs/apxinf-qwen38-27b-rtx4090-tail-mixer-only-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
source:      runs/apxinf-qwen38-27b-rtx4090-layer-major-prefill1k/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-padded-marlin-m64-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-fullprompt-composition-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-fullprompt-padded-m64-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-role-selective-screen/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-semantic-provenance-gate/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-mixer-only-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
date:        2026-08-22
model-scope: causal hybrid transformer with layer-local GDN/attention state
preconditions: weight preparation is token-tile invariant, every layer processes active rows in causal order, full prompt activations fit, one reusable transformed-layer workspace fits, padded rows never advance state, decode stays on the accepted path
failure-modes: retaining transformed weights for many layers exhausts memory; changing within-layer token order corrupts recurrent or KV state; applying the schedule to a non-tile-invariant preparation is wrong; timing a separate tail pass while excluding its repeated preparation invents a win; padded inactive rows must not update recurrent/KV state; a calibrated stateful screen can still miss a greedy-token flip when mixer and MLP changes compose; requiring execution provenance to equal the incumbent makes any route-changing optimization impossible and must be replaced only by a pre-registered semantic-exact plus candidate-specific provenance contract; a partial-layer ratio is not a model result
transfer: APXInf Qwen3.8-27B/RTX4090 post-shared-Q4 2026-08-24 STOP at repeated-block scope — the nonzero-offset 1,064-row candidate was stable and 2.2243x faster (374.258->168.295 ms, 9/9, 0.798% CV), but recovered only 205.963 ms versus the 260-ms floor and failed state plus residual/normalized/continuation gates; the original first-block and role-selective WINs remain unchanged
---

**Observed mechanism boundary.** A tile-major prefill executes all layers for
each causal M64 tile. When Marlin's transformed-weight preparation is scoped to
one call, that order repeats the same layer preparation once per tile. Reorder
the loops to layer-major and preserve increasing token order inside every
layer: each layer prepares once, consumes all sixteen tiles, and releases the
same single-layer workspace before the next layer. Dependencies remain intact
because layer `l+1` starts only after layer `l` has produced the full prompt,
while GDN recurrence and attention KV writes still advance causally.

On the canonical first four layers (GDN, GDN, GDN, attention), final residual
and normalized buffers were bit-identical across 5,242,880 BF16 values; an M1
continuation at cache position 1,024 was also bit-identical across 5,120 values.
The worker and independent verifier both cleared the registered relative bar,
at candidate/baseline median ratios 0.8841 and 0.8596 respectively, each with
5/5 paired wins and about 0.595% candidate CV.

The separately built full runtime promoted the screen to a WIN. For the frozen
1,064-prompt/128-completion service target, the first 1,024 rows used the
layer-major schedule and the final 40 rows kept the accepted M8 path. An
exclusive broker gate measured TTFT 4.902976833->4.231712349 s (-13.69%) and
end-to-end latency -8.57%; TPOT regressed only 0.20%. All five measured requests
reproduced the frozen 128-token trajectory and text exactly. Peak memory rose
20 MiB to 19,363 MiB, leaving 5,201 MiB free. The service then exited and the
broker released the GPU, so no idle model residency is part of the result.

The implementation-level reason is now observed end to end: loop interchange
reduces preparation from 1,024 layer/tile occurrences to 64 layer occurrences
without retaining transformed weights across layers. The four-layer ratios
remain proposal evidence; the full-service gate is the performance authority.

## Boundary-aligned tail reopening

The original runtime intentionally left 40 rows on five M8 tiles.  A later tip
profile attributed 0.269947563 s to those direct W4 calls.  A naive separate
Marlin tail is not a valid reuse: the implementation owns one prepared buffer
per role and overwrites it by layer, so a separate pass would repeat every
preparation.  The valid composition instead extends the same fixed 1,064-row
layer-major schedule.  Each layer still prepares once, executes its existing
sixteen first-1K M64 calls, then executes a seventeenth M64 call with 40 active
rows and 24 zero-padding rows; only the ordered causal core advances over 40.

The execution-only screen isolated exactly that marginal call across nine real
weighted roles.  All roles passed cosine >=0.999 and relative-L2 <=0.005; the
weighted five-M8 schedule fell from 273756.709 to 28690.715 us (9.541x, 9/9,
0.2449% CV), projecting 0.241656061 s recovery.

A complete 1,064-row composition then paid preparation once in both arms and
executed real GDN and attention state.  Minimum endpoint cosine was
0.9999969573, worst relative L2 was 0.0024669530, and producer-to-cache copies
were bitwise exact.  The frozen 48/16 weighted median fell from 1.292507 to
1.193706 s, recovering 0.098801 s with 9/9 wins and 0.3638% CV.  This closes the
state/cache composition precondition and admits a runtime gate; it remains a
screen until the exact-token service gate accepts the complete engine.

That runtime gate rejected the all-family extension.  It reduced TTFT from
1.486595 to 1.208229 s (-18.7251%) and left 3,879 MiB free, but the deterministic
trajectory first differed at token 11.  The calibrated stateful screen therefore
proved the scheduling boundary and numerical envelope, not greedy acceptance.
The role-selective discriminator found that MLP-only is the numerical offender:
it reached -12.6489% TTFT but again diverged at token 11. Mixer-only reached
-7.1999% TTFT and reproduced the accepted semantic trajectory byte-for-byte
across one warmup plus three measured requests. Its frozen full record differed
only because `apxinf.m8_tiles` describes top-level tiling and changed 5->0 when
the retained M8 MLP tail moved inside the layer-major graph. That task remains
STOP under its registered authority. Preserve the executable mixer variant and
re-qualify it only after an independently calibrated gate checks semantic bytes
and candidate-specific route provenance separately; never delete the field or
change the old verdict after observing the result.

The separately registered CPU calibration then passed two positives and four
negatives. It kept token/text/usage/validation/status bytes exact, validated
M64/M8/M1 counters and binary hashes against per-arm contracts, rejected both
archived token-divergent variants at index 11, and rejected synthetic token and
route controls. The old screen remains STOP; the exact executable mixer-only
variant is now eligible for one new five-repeat runtime gate.

The independent gate then promoted that variant: TTFT changed 1.490209334 to
1.391733535 s (-6.6082%), E2E improved 2.4489%, TPOT improved 0.1079%, and all
six semantic/provenance records passed. This closes the padded mixer tail as a
WIN while leaving MLP-only and all-family closed.

After that WIN moved the floor to 0.069586677 s, role evidence reopened only
MLP gate/up: its projected 0.108706005 s exceeded the floor, while down-only's
0.062739712 s did not. A source-frozen gate/up-only screen measured
1.383055106->1.270481430 s (-8.1395%) with semantic/provenance PASS; down stayed
on five exact M8 calls. It admits a five-repeat gate, not source promotion.

The final gate promoted it: 1.387108624->1.272697054 s (-8.2482%), E2E
-2.8540%, TPOT -0.1845%, semantic/provenance 6/6, and 3,875 MiB free.

## Long-context reopening after shared-Q4

The first layer-major WIN covered the initial 1,064-row block. Later prompt
rows still return to tile-major M64 execution, where each tile repeats Marlin
repack, transpose, scale, and zero-point preparation. After shared-Q4 moved the
32K tip to 155.948763 seconds, a fresh late-prefill trace measured 9.714/10.0
seconds GPU busy. Direct W4A16 M8 kernels were 42.60%, shared-Q4 attention was
19.82%, and repeated Marlin preparation alone was 13.43%.

GDN launch counts identify 30.104 M64 tiles in the capture. The four preparation
families consumed 1.304622 seconds, or 43.337 ms per M64 tile. Mapping that
share to the complete request gives 20.944 seconds; replacing roughly seventeen
per-tile preparations with one per-layer preparation inside an existing
1,064-row workspace projects 19.712 seconds recovery, 2.53x the new 7.797-second
floor.

This reopens the mechanism at a new boundary, not by keeping transformed weights
for all layers. One screen must parameterize the accepted layer-major block by
a nonzero cache/position offset and compare it against sixteen M64 calls plus
the exact 40-row tail. Complete residuals, normalized output, recurrent state,
E4M3 payload/scales, Q4 partial order, and a continuation step must remain
exact. Until that screen passes, the original first-block WIN remains unchanged
and no long-context speedup is claimed.

The registered nonzero-offset screen closed this reopening as a standalone
STOP. The candidate reduced the four-layer 1,064-row block from 374.258178 to
168.295174 ms (2.2243x), won all nine pairs, and held 0.7978% CV. Its
205.963004-ms recovery reached only 79.2% of the 260-ms floor. Correctness also
failed: residual, normalized, and one M1 continuation had relative-L2
0.005349/0.009763/0.025868, and aggregate recurrent/KV snapshots differed by
about 6.99 million bytes both before and after timing. The known non-bitwise
padded gate/up tail is upstream of later stateful updates, so those differences
can propagate even when padded rows themselves do not advance state.

An exact 1,024-row layer-major prefix followed by the accepted M8 tail could
remove that numerical mechanism, but it necessarily adds work to a candidate
already below the frozen floor. Do not respawn it as a standalone direction.
Preserve the executable diff for a future composition only when another
independently measured mechanism supplies enough additional headroom. Evidence:
`runs/apxinf-qwen38-27b-rtx4090-offset-layer-major-block-stop/evidence/EXTERNAL-ARTIFACTS.json`.

## Procedure

1. Prove the preparation result is invariant across token tiles for one layer.
2. Allocate full-prompt residual and normalized buffers, but only one reusable
   transformed-layer workspace; never cache transformed weights per layer.
3. Change only loop order: layers outside, causal token tiles inside. Keep
   arithmetic, kernels, model artifacts, and decode unchanged. Leave a ragged
   tail on the accepted path unless a separate marginal screen proves padding
   while preparation remains shared by the enclosing layer schedule.
4. Compare final full-prompt tensors and one post-prefill decode step bitwise.
5. Use paired relative timing only as a screen. Rebuild the complete runtime
   and run its frozen end-to-end gate before claiming model-level speedup.
6. Attribute preparation at the enclosing composition boundary: excluding it
   is legal only when both arms prepare once per layer; a separately scheduled
   tail must include preparation and is a different candidate.
7. Keep correctness fields byte-exact, but validate route counters against the
   pre-registered candidate path rather than demanding they equal the incumbent;
   calibrate this split with positive and negative controls before requalification.
8. For repeated long-context blocks, separate workspace row indices from global
   cache/RoPE positions. Reusing the first-block schedule with implicit zero
   offsets corrupts state even when every leaf kernel is individually correct.
