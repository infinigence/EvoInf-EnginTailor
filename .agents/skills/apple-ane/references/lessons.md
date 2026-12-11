# ANE lessons ledger

One entry per finding, newest last. Status: `measured` (a receipt exists), `inferred` (derived from
measurements), `unverified` (external or reasoned, not reproduced here). Correct an entry by adding a
dated note under it; do not delete it.

Shapes below are transformer MLP GEMMs with hidden 4096 and MLP 12288 (Clef Flash9B and Qwen-Image
2.1 share them): gate/up [T,4096]x[4096,12288], down [T,12288]x[12288,4096]. "GPU arm" = MLX 0.32.3
per-call dequantize of the affine Q4/group-64 weights + BF16 matmul, same inputs, same process.

## 2026-10-16, M1 Pro (16-core ANE, 14-core GPU), macOS 27.0.1, coremltools 9.0, 67 W adapter

Source: owner baseline `Agent4Kernel/ane-explore-20261016` (PLAN.md written before data, RESULT.md),
Clef layer-0 MLP weights, Gaussian inputs, 5 warmups and 30 timed calls.

**L1 - FP16 conv runs the MLP GEMMs on the ANE faster than the GPU arm.** `measured`
Gate, FP16 weights, conv layout [1,C,1,T]: 4.74 / 4.05 / 5.03 TF/s Core ML time at T = 128 / 256 /
512 (Python wall 3.58 / 3.27 / 3.97); GPU arm 2.22 / 2.59 / 2.94. Every compute op on the ANE.
Overturned by: a different OS/coremltools placing the conv elsewhere, or a faster GPU kernel.

**L2 - Long K hurts: split down's K = 12288 into 4096-wide convs.** `measured`
One conv over K = 12288: 1.49 TF/s at T = 256, 1.54 at 512. Three 4096-wide convs summed: 4.00 and
4.72 TF/s, same accuracy. Likely an on-chip buffer limit (inferred, not proven).

**L3 - ANE FP16 products underflow at small input scale; prescale by a power of two.** `measured`
Down, FP16, K-split, T = 256: relative RMSE 9.3e-3 at input RMS 0.05, 1.7e-3 at 0.25, 5.4e-4 at
1.0 (GPU-derived budget 2.5e-3). Multiply the input by 2^s and the output by 2^-s (exact in FP16)
so products stay normal; measure real activation scales per layer first.
Confirmed with `ane_probe.py --prescale 16` at input RMS 0.05: relative RMSE 6.2e-4 (was 9.3e-3),
3.82 TF/s, still all on the ANE.

**L4 - Only FP16 weights met the accuracy budget, so ANE weights cost 4x Q4 memory.** `measured`
Gate T = 512 relative RMSE: FP16 4.3e-4; int8 per-channel 8.7e-3; LUT6 per-grouped-channel(16)
2.3e-2; LUT4 9.0e-2; int8 per-block 64/32 1.06e-2 / 1.03e-2; uint4 per-block 32 6.0e-2 (budget
2.5e-3). Compressed formats are faster (int8 per-channel 8.11, LUT6 8.58, LUT4 8.99 TF/s) because they
re-quantize the Q4 weights into a different model. No 4-bit Core ML format reproduces affine
Q4/group-64 (ANEMLL reports the same limitation).

**L5 - Per-block int8/int4 fall off the ANE.** `measured`
`constexpr_blockwise_shift_scale` with per-block int8 or uint4: the conv is not placed on the ANE,
and down at T = 512 drops to 0.7 TF/s. Per-channel int8 and LUT stay on the ANE.

**L6 - GPU and ANE overlap almost perfectly.** `measured`
Gate shape, two processes started together, 12 s each: combined 5.35 TF/s at T = 256 (2.10x GPU
alone) and 6.32 at T = 512 (2.27x); the GPU keeps 99-100% of its alone rate, the ANE 88-93%.
Down shape (K-split, prescaled, T = 256): combined 5.16 TF/s, 2.20x GPU alone; GPU keeps 99.9%,
ANE 87.5%. Not yet measured: overlap against the faster production GPU kernels, and with per-layer
handoffs.

**L7 - Conv layout beats plain matmul.** `measured`
Gate T = 256 FP16: conv 4.05, matmul 3.75 TF/s; down: conv 1.49, matmul 1.41. Matmul programs also
compiled 8x slower (15.7 s vs 1.8 s).

**L8 - Python call overhead is ~20%.** `measured`
Core ML internal time vs Python wall at T = 512 gate: 5.03 vs 3.97 TF/s (numpy <-> MLMultiArray
conversion and call). An IOSurface-backed path or a native helper is the candidate fix (unverified).

**L9 - The private in-memory API does not compile on macOS 27.0.1.** `measured`
maderix/ANE `inmem_peak.m` (`_ANEInMemoryModel compileWithQoS`) builds but every compile returns -3.

**L10 - Environment: plain pip fails, uv works; a local `concurrent.py` breaks coremltools.** `measured`
On this laptop `pip install coremltools` failed with an SSL EOF while curl and uv succeeded. A script
named `concurrent.py` in the working directory shadows the standard library and makes `import
coremltools` fail.

## 2026-10-16 (evening), M1 Pro, same stack: one real Clef MLP layer split GPU/ANE

Source: `Agent4Kernel/ane-explore-20261016/mlp_split_proto.py`, `paired_split.py`; real q3 request
(878 tokens), layer-0 MLP input captured through the harness stack; GPU share = C14's own MLP kernels
on the first c intermediate columns, ANE share = one Core ML program for the remaining columns
(gate conv, up conv, SiLU, multiply, down convs), sum on the GPU.

**L11 - SiLU / sigmoid fused after an ANE conv loses ~7.5%; the tanh form does not.** `measured`
silu(conv(x)) and conv(x)*sigmoid(conv(x)) in one program: relative RMSE 7.55e-2 against float64.
The same SiLU on an exact input: 4.4e-4; conv alone: 2.2e-3. 0.5*v*(1 + tanh(v/2)), which is exactly
SiLU: 2.4e-3. Use the tanh form after a conv; check any other fused activation the same way.

**L12 - Real MLP activations are tiny (RMS 0.013), so down underflows unless scaled.** `measured`
Down on the exact activation: 4.7e-2 at scale 1, 5.6e-4 at x64, 3.5e-4 at x256 (fed scaled input).
Inside the fused program: multiply the activation by 2^8 before K-split down convs (each <= 4096
wide; use `split_sizes` when K is not a multiple of 4096) and by 2^-8 after. Whole ANE share then
3.2e-3 combined with the GPU share (C14 alone 2.58e-3): close to, and not yet within, a 1.05x
budget. A scale chosen from per-layer statistics, or fewer columns on the ANE, may close the gap.

**L13 - One layer split near 50/50 is ~1.8-1.9x C14's MLP (paired).** `measured`
ABBA blocks, 20 per fraction: ANE fraction 0.50 -> 1.76x median (1.59-1.98), 0.54 -> 1.93x (1.62-2.12).
Single-shot shares at 0.54: GPU 47.9 ms, ANE 32.3 ms, handoff in 4.0 ms; split 52.6 ms. The GPU share
is still the longer one: the balance point is above 0.55. C14's MLP alone in this isolated setting
ran 78-106 ms between runs (unpaired timing is not usable). FP16 weights for a 0.55 share: 166 MB per
layer, 5.3 GB for 32 layers. Compile 2.4-7 s per program.

**L14 - The ANE keeps only ~2.4 GB of program weights resident; past that every switch reloads.** `measured`
M1 Pro, macOS 27.0.1, 22:40 (laptop under memory pressure: 7 GB swap). Cycling predict over K loaded
programs at T = 512 (`ane-explore-20261016/program_switch*.py`): 151 MB FP16 weights each -> K <= 16
(2.4 GB) 16.5-16.7 ms per call, K = 20 (3.0 GB) 48.5 ms, K = 24-32 50-56 ms. 32 programs of 8 MB or
32 MB: no change (3.3 / 5.7 ms). So the limit is on total weights, not program count.
Consequence: a one-layer or four-layer test cannot show it. A 0.5 MLP split (151 MB per layer) was
1.22x faster than C14 on layers 0-3 but 17% slower on all 32 layers (4355 vs 3719 ms weighted, CV up
to 25%). Budget ANE weights for the whole model (here ~70 MB per layer for 32 layers), count every
distinct program (each tile shape holds its own weight copy), and time the complete model.
Overturned by: the same test on a quiet machine giving a different threshold (re-measure after reboot).

## 2026-10-16 (night), after reboots: Clef 32-layer gate (M1 Pro) and Qwen-Image Phase 0 (M4 mini)

Sources: `clef-stack-ane-20261016/verify/evidence/gate/` (laptop, 65 W adapter, rebooted);
`ane-explore-m4-20261016/results/` on the mini (Mac16,10, 16 GB, macOS 27.0.1, rebooted, alone).

**L15 - A 0.23 MLP split with a CPU-side handoff lost 37% on all 32 Clef layers.** `measured`
Owner smoke split (70 MB FP16 per layer, 512-token tiles, NumPy transpose in/out): weighted complete
request 4945 ms vs C14 3609 ms in the same session (q1 CV 14%). The 4-layer unit's process RSS grew
1.18 GB (277 MB of compiled ANE weights); 32 layers peaked at 3.93 GB RSS vs C14's 1.05 GB, i.e.
~60 MB per layer plus ~0.9 GB fixed. Being under the resident limit is not enough: per-layer fixed
costs (handoff, Python calls, synchronization) times 32 decide.

**L16 - The handoff transpose belongs on the GPU.** `measured` (M4)
MLX BF16 [1,T,4096] -> FP16 [1,4096,1,T]: NumPy on the CPU 4.96 ms (T 1024) / 16.99 ms (T 2304);
`mx.contiguous(mx.transpose(x[0]).astype(mx.float16))` + eval + NumPy view 0.78 / 1.60 ms. Back
(ANE output -> MLX BF16 via a GPU transpose) 0.59 / 1.05 ms. A trivial predict costs 0.034 ms.

**L17 - M4 ANE: ~2x the GPU on Qwen-Image GEMMs, no resident limit up to 4 GB.** `measured` (M4)
FP16 conv on real captured inputs (Core ML time / wall): 4096->12288 6.6/5.1 TF/s (T 1024),
7.8/5.7 (T 2304); 4096->4096 6.1-7.2/4.7-5.5; 12288->4096 (K split 4096) 5.9-7.2/5.4-6.4. MLX GPU on
the same shapes 3.4-3.65 TF/s. Cycling 1..40 distinct 100.7 MB programs at T 1024: 20.9 ms per call
throughout (21.8 ms at 4.0 GB). The M1 Pro's ~2.4 GB limit (L14) is not an M4 property up to 4 GB.
GPU+ANE at once (gate shape, T 2304): 2.28x the GPU alone; the GPU kept 98.5%, the ANE 87%.

**L18 - Qwen-Image's MLP input is tiny (RMS 0.029): scale the input too.** `measured` (M4)
gate_layer on the raw input: 1.91e-3 vs the GPU's 1.75e-3 budget (over). Input x 2^8 before the
gate/proj convs and / 2^8 after, plus the L12 activation x 2^8 before out: whole ANE share at 2.3-2.4e-3
(the GPU MLP 1.76e-3). out alone at x256: 3.5e-4 (GPU 1.7e-3). Choose each scale as the largest
power of two <= 2^8 that keeps every FP16 value <= 16384 on the case's own maxima; inputs at 4x the
real scale (robustness cases) need the same headroom.

**L19 - One real Qwen-Image block0 MLP split: up to 2.9x the GPU MLP (paired).** `measured` (M4)
GPU = native MLX qmm on Q4 slices, ANE = one fused program, GPU-side handoff. Paired speedup at ANE
fraction 0.125/0.25/0.375/0.5/0.625/0.75: T 1024 1.12/1.30/1.55/1.92/2.50/2.52; T 2304
1.13/1.31/1.56/1.93/2.55/2.86 (223 -> 78 ms). Balance point ~0.7 at T 2304. FP16 weights: 37.7 MB per
0.125. Build 0.5-3.7 s per program. Error flat at 2.3-2.4e-3 across fractions.

## 2026-10-17 (early morning): both GPU+ANE campaigns, first complete-model results

Sources: `clef-stack-ane-20261016/evidence/transfers/` (laptop); mini judge
`qwen-image21-q4-ane-m4-judge-20261017/transfers/` and `ane-explore-m4-20261016/results/program-switch-64x50MB*.json`.

**L20 - A static activation scale that is safe on the unit's layers can overflow FP16 in deep layers.** `measured`
Clef stk001/stk002 (x256 before down, chosen on layers 0-3): layer-31 MLP error 60-84x the engine module on every
request, new confident flip; the 4-layer unit passed. Bound the scale per layer (or per call from max|x|) and
check every layer, not the unit.

**L21 - Unit gains of a few percent do not predict the complete model; check all layers.** `measured`
Clef: stk004 (int8 columns, +20% unit) 2629 ms on 32 layers vs C14 3286 (1.25x); stk005/stk006 (+0.6/+0.8% unit
each) 2789/2800 ms. Qwen-Image M4: A001 1.21x C011 on the block -> complete image 153.3 vs 184.0 s (1.20x, holds);
A003 +12.8% on the block -> 151.9 s (-0.9%), with 0.68 GB swap growth that A001 did not have.

**L22 - M4: FP16 programs cycle free up to 64 x 50 MB; int8 programs pay ~9% at 64.** `measured` (M4)
4096->6144 FP16 at T 1152: 11.9 ms per call for 1 program, 11.8 ms cycling 64 distinct (3.2 GB). 4096->12288 int8
per-channel at T 1152: 15.5 ms for 1, 15.3 at 32, 16.9 at 64 (3.2 GB of int8).

**L23 - ANE error moves near-threshold decisions; flips follow the arithmetic.** `measured` (Clef)
FP16/int8 ANE MLP shares moved borderline teacher probabilities by 1.0-2.2% where C14 moved them 0.2-0.6%; which
decision flips (needs_review, urgency) changed with each int8 variant, not with scheduling changes. Check the
decision watch on the complete model for every frontier.

**L24 - Owner tooling: hold model objects weakly when patching a pipeline that frees them.** `measured` (M4)
Patching mflux's step functions while keeping `tr = model.transformer` in a frame stopped --low-ram from freeing
the transformer before VAE decode: 11.68 GB MLX peak and 4.1 GB swap, wrongly blamed on the frontier.

**L25 - An int8 ANE MLP share qualified on text holds on image tokens; the vision tower then dominates.** `measured`
M1 Pro, 2026-10-17 (`clef-image-test-20261017/RESULT.md`). Clef A04 (5632 of 12288 MLP columns per layer as
per-channel int8 on the ANE) on 16 image requests (72-1072 image tokens, mRoPE position ids (3,1,T)): 0 flips,
max probability drift 0.84% (C14, all GPU: 1.65%), 31/31 image-dependent answers equal to stock. The language model
kept ~2x over stock; the unoptimized BF16 vision tower (27 layers, ~1.6-2 s per 1024x768 image) grew from 17% to 30%
of the request. Put the vision encoder in the ANE/GPU budget too: on the M1 Pro it competes with the MLP share for
the ~2.4 GB resident limit (L14).

## 2026-10-17 (afternoon): d3-lite all-ANE Phase 0 (M1 Pro, Qwen3.5-0.8B backbone with Gated DeltaNet)

Sources: `d3-lite-ane-20261017/RESULT.md` and `results/` (laptop).

**L26 - A rejected ANE compile is silent; it can look like a numerics fix.** `measured`
When the ANE compiler rejects a program, Core ML runs the whole program on the CPU at CPU-FP16 accuracy.
- d3-lite GDN layer, T 337: all 736 ops on the CPU, 35.9 ms against 10.9 ms for the earlier ANE-placed
  version; 1.05% error.
- Only the log says so: aned/ANECompilerService "Validation failure ... Failed to add an input-ready layer",
  "BuildLayerGraph() failed".
- MLComputePlan reported every op on the CPU for the full layer, but labelled two truncated programs ANE although
  their compiles had logged the failure.
For every accuracy claim, check
`log show --predicate 'process == "ANECompilerService" AND eventMessage CONTAINS "Validation failure"'` over the
build window, and time the predict. A code change that "fixed" ANE error may only have moved the program to the
CPU.

**L27 - Tiny programs are placed on the CPU whatever their ops; subnormal constants do not block the ANE.** `measured`
- A 6-op RMSNorm on [1, 1024, 1, 337] went to the CPU; the same op on [16, 128, 1, 337] went to the ANE.
- GDN truncations of 16-20 ops (beta, log g) went to the CPU.
- An FP16-subnormal eps constant (1e-6) placed on the ANE like 1e-4, with rel error 4.7e-4.
So do not bisect placement with tiny truncations; bisect on the compile log (L26).

**L28 - ANE compile time follows the program's structure, not its op count; ct.convert compiles twice.** `measured`
- A GDN layer (11-chunk unrolled state scan plus a recursive 32x32 unit-lower inverse, ~720 ops) took ~4.4 min
  per compile. 18 such layers cost ~80 min per T bucket.
- The program up to the inverse took 3 min 46 s in the recursive form (~370 ops). A level-batched form with ~5x
  fewer ops, but tiny batched matmuls ([16, 176, 2, 2]), took 7 min 15 s.
- `ct.convert` returns a loaded model (one ANE compile), and loading the saved package compiles again. Pass
  `skip_model_load=True` when the next step loads from disk.

**L29 - Gated DeltaNet on the ANE: accurate once FP16 range is handled, but the compiler accepts only some T.** `measured`
- Without range fixes, layer 0 placed on the ANE but had 13.4% error (MLX BF16: 0.69%).
- The range fixes:
  - power-of-two prescales through q (2^6) and U/state (2^6), since M @ U0 ~1e-6 underflows;
  - the eps-dominated gated RMSNorm computed as y·2^14 with eps·2^28;
  - the mixer output (~1e-3) carried at 2^6 into the residual add.
- With them: 0.69% mixer error on the ANE at T 64 (random weights).
- The same program is rejected at T 128, 192 and 337, and accepted at T 64 and 256; the first failing stage is
  the inter-chunk scan / y assembly.
Design a fixed-block GDN program (one validated T, state and conv tail as inputs and outputs), not one program
per request length.

**L30 - d3-lite hybrid on the M1 Pro: GDN mixers on the GPU, the rest on the ANE, fits but is not faster.** `measured`
- The 6 attention layers whole on the ANE: layer 3 4.0 ms against 6.6 ms in MLX, error 0.89% (BF16: 0.61%).
- 18 post-norm + MLP halves on the ANE (~4 ms each at T 337, about MLX speed).
- Paired against all-GPU MLX BF16: T 141 136 vs 123 ms; T 337 258 vs 253 ms; T 492 313 vs 340 ms.
- GPU-busy time is ~40% lower; top-1 agrees 3/3 with FP32; max |dp| 0.0013-0.0066.
- 617 MB of ANE weights per T bucket.

## 2026-10-17/18 (night): d3-lite all-ANE Phase 1 (M1 Pro, macOS 27.0.1, coremltools 9.0, 65 W, rebooted)

Sources: `d3-lite-ane-20261017/RESULT-phase1.md`, `PLAN-phase1.md` (addenda A-W) and `results/p1-*` (laptop).
"On the ANE" below always means: process CPU time per predict < 0.5x wall under CPU_AND_NE (it is ~1.3x wall when
Core ML runs the program on the CPU), outputs not bit-identical to CPU_ONLY.

**L31 - An ANE compile can fail at random; the fallback is silent and must be caught per load.** `measured`
- Loading the same `.mlmodelc` again (same or fresh process) can run it on the CPU one time and on the ANE the next
  (e.g. loads of 2.1 s then 14.4 s, `results/p1-layers-G.json` layer 1). aned logs "Compilation failed" (compiler
  Code 1/22), right after a reboot next to IOGPUDevice / sandbox / TCC errors; nothing reaches the caller.
- Nine variants of the layer-14 GDN block program that differ only in which intermediates are extra outputs
  (`results/p1-tap-bisect.json`): 5 ran on the CPU (2.3-4.6 s load, 6.4 ms per call, CPU time 1.1x wall), 4 on the
  ANE (~10 s load, 2.4 ms, 0.18x wall). The CPU runs were the more accurate ones (0.41% vs 1.26%): a "fix" measured
  on such a run is void.
- MLComputePlan gave 0, 8 or 393 off-ANE ops for programs of identical structure (other layers' weights) that all ran
  on the ANE by CPU time; the compiler log flagged loads that then compiled fine. Neither is a placement test.
Load every program with a check: time a few predicts with `getrusage`, and reload if CPU time >= 0.5x wall
(`d3-lite-ane-20261017/ane_check.py: load_ane`). Overturned by: a Core ML API that reports the device per load.

**L32 - The same program compiles to fast and slow ANE variants; gate the load on speed, and salt to re-roll.** `measured`
- 3-layer GDN+MLP block programs: 7.2-8.1 ms per block for some compiles, 12-13.5 ms (1.6x; once 19 ms) for others,
  all on the ANE. Fused single layers: 2.66-2.91 ms vs 3.50-3.81 ms; there the slow ones took 19-21 s to compile instead of
  14-16 s.
- The compiled-program cache is not stable: programs that loaded in 0.1 s were recompiled minutes later (22-62 s
  loads), each time with a fresh chance of a slow variant.
- A no-op change of a constant (the pre-exp mask -30 -> -30.25: exp() is 0 in FP16 either way) forces a new compile
  with identical numerics. `stack_layers.load_fast`: load, time 12 calls, accept below a threshold, else salt and
  retry (up to 4). In every later backbone load, 0-2 of 6 stacks needed a re-roll.
Time each program after loading before any speed claim; a single slow variant hides a design's real speed.

**L33 - ANE elementwise traps found in the Gated DeltaNet: softplus, tanh-form SiLU, max-prescaled RMSNorm.** `measured`
- `softplus` returns 0 for inputs >~10 on the ANE (10.65 -> 0, FP64 4.27 after the scale; `results/p1-logg-probe.log`).
  relu(x) + softplus(-|x|) is exact and fixed it (log g error 9% -> 0.05%).
- The tanh-form SiLU of L11 cancels for strongly negative inputs (1 + tanh of FP16 values near -1): 2% per-head error on
  a k head whose conv outputs are mostly negative. x · inverse(1 + exp(-x)) is 0.21% worst head; the native
  `sigmoid` gave 55% (`results/p1-silu-micro-l14.json`). Revises L11: use the exp form.
- RMSNorm with a per-token max prescale (real_div by max|x|) lost 1.7% on layer 0's input (max |x| 0.15) on the ANE,
  0.1% on CPU_ONLY. The plain form with one power-of-two prescale per layer, x·2^e · rsqrt(max(mean((x·2^e)^2) +
  eps·2^2e, 2^-14)), e = floor(log2(4 / max|x|)) from calibration maxima: 0.04% (`results/p1-convtaps-*.json`).
Tap every stage against FP64 on the ANE (verified per L31), not on CPU_ONLY.

**L34 - Matmuls against a materialized inverse lose precision on the ANE; a smaller chunk fixes it.** `measured`
- With each matmul recomputed in FP64 from the ANE's own tapped inputs, k·kᵀ, q·kᵀ and M·U0 were at FP16 rounding
  (0.02%), but U0 = Tinv·(βv) and Kt = Tinv·(βk·g) were at 0.19-0.26% (0.77% worst head), 32x32 chunks. A NumPy
  FP16 model of the whole chunked rule in the same op order (FP32 accumulate) gives its output y at 0.05%; the ANE
  program's y was 1.0-1.8% (`results/p1-taps2-l14-E.json`, `results/p1-fp16-emul-l14.json`).
- Chunk 16 instead of 32 halved the GDN half error (layer 14: 1.24% -> 0.63%; BF16 0.41%) and brought all 18 GDN
  layers within 2x BF16 (worst 1.83x). Chunk 8: 0.33%, but 20% slower.
- Inverse leaves: 2x2 closed form [[1,0],[b,1]]⁻¹ = 2I - L is exact and 16% faster than the full recursion (2.24 vs
  2.68 ms per fused layer). Any 4x4 leaf that multiplies the leaf by itself ((I-N)(I+N²)) is rejected by the
  compiler (silent CPU fallback); constant zero blocks are fine.

**L35 - Fewer, larger programs were the main speed lever for a token-recurrent model; sizes have hard compile limits.** `measured`
- d3-lite all-ANE, per request (T 141 / 256 / 337 / 492), vs all-GPU MLX BF16 paired: 18 GDN block programs + 18
  per-T MLP + 6 attention = 42 programs 1.74-2.13x; GDN+MLP fused (24 programs) 1.73-1.88x; 3 GDN layers per program
  (12 programs, speed-gated per L32) 1.53-1.66x; + 2x2 inverse leaves 1.32-1.43x (three runs).
- Fixed cost: an ANE predict of a 0.13 GFLOP program costs ~0.4 ms; host glue (FP32 NumPy <-> MLMultiArray) ~0.57 ms per
  call on ~7 MB of I/O. Two threads calling two ANE programs do not overlap (0.997x); two processes give 1.19x
  aggregate, each call 1.6x slower (`results/p1-concurrency.json`).
- Size limits: a GDN block program compiled for the ANE at B 32-128 and fell back at B 256; the 3-layer stack
  compiles at B 64 and falls back at B 128 (4 salts); the 2-layer stack at B 128 compiles on 2 of 3 salts but runs at
  51-102 us per token-layer vs 29 for one layer at B 128 (`results/p1-k4-gate.json`): past a size, programs slow down
  before they stop compiling. A Core ML state (MLState) program loads on CPU and GPU but fails on any unit set with
  the ANE ("Failed to build the model execution plan", -14). FP32 program I/O with in-program casts runs on the ANE
  1.6x slower than FP16 I/O.
- Residency: at T 492, the subsets of 18-36 of the request's 42 programs that were tried ran at isolated speed, all
  42 together 2.5-4x slower (`results/p1-residency.json`); at T 141 the same 42 (same weights) ran at full speed. The limit depends on activation size too, not only weight
  bytes (extends L14).

**L36 - All-ANE d3-lite on the M1 Pro: accurate and GPU-free, but 1.33-1.43x slower than the GPU.** `measured`
- Final design: 6 programs of 3 GDN+MLP layers on 64-token blocks (state carried, 16-token chunks, 2x2 leaves) + 6
  attention programs; 997 MB of ANE weights; stack compiles 27-36 s each, once (+ ~16 s per new length for the
  attention programs, or none with a key-masked L 512 attention program at +5 to +21 ms per request).
- Top-1 = FP32 on 4/4 calibration cells and 28/28 held-out requests; |dp| within budget on 4/4 and 27/28 (the miss is
  a T 681 request beyond the calibrated lengths).
- GPU utilization during all-ANE requests equals the idle desktop's (48% vs 49%, ioreg `IOAccelerator`
  "Device Utilization %", no sudo); all-GPU 98%. The desktop alone keeps this GPU ~49% busy.
- The Phase 0 hybrid (GDN mixers in MLX on the GPU, the rest on the ANE), measured alone the same night: 0.91-0.97x
  all-GPU, so all-ANE is ~1.4-1.6x the hybrid (indirect, separate runs; `results/p1-hybrid-only.json`). With both
  designs' programs resident at once (30 programs), both slowed by up to 1.3x / 2x: compare designs in separate runs.
- Other ANE users exist: mediaanalysisd ran ANE programs for 30 min at night (300-900 program maps per minute,
  `log show --predicate 'eventMessage CONTAINS "ProgramMemoryMapRequest"'`). Its effect on our timings was not
  separated from L32's slow variants; check the log before timed runs and record it during them.
Use all-ANE on this chip only to free the GPU; on the M4 (L17, L22) the balance may differ (not measured).

## 2026-10-27/28: MiniCPM5-2B long-context prefill on the M4 mini (macOS 27.0.1, coremltools 9.0, 16 GB)

Source: EngineTailor campaigns `minicpm5-m4-ane-ctx-20261027b` and `-20261028` on the mini; receipts under
`Agent4Kernel/et-minicpm5-ane-ctx/EngineTailor/runs/` and `.../campaigns/minicpm5-m4-ane-ctx-20261028/evidence/`.
Model: 42 layers, hidden 2048, SwiGLU MLP 6144, BF16 MLX on the GPU; workload 1K-8K token prompts.

**L37 - M4: a fused FP16 MLP program is 0.47x the GPU MLP at T 8192; int8 saves neither error nor memory.** `measured` (M4)
- One program per layer (gate/up 1x1 convs 2048->6144, SiLU in the exp form, down), every non-const op on the ANE:
  82.99 ms vs 176.50 ms for the MLX BF16 GPU MLP per layer at T 8192 (mean of layers 0, 1, 20, 41). Relative RMSE
  against float64 2.9-3.1e-3, 0.58-0.62x the GPU BF16 path's own error, flat from T 1024 to 8192.
- Per-channel int8 weights: 2.9-6.9x the GPU's error (layer 41 worst). Resident memory (wired + active +
  compressor delta after load) is not halved: K = 12 layers int8 1.81 GB vs FP16 1.12 GB, K = 42 int8 2.93 GB vs
  FP16 3.23 GB. On this host K = 8/12/21 FP16 sets were swap-clean beside the 5.4 GB engine; K = 42 FP16 paged.
  Receipt `runs/minicpm-ane-ctx-mlp-probe/RESULT.md`. Overturned by: an int8 format whose compiled program
  stays compressed in memory.

**L38 - The Core ML footprint outlives `close` and slows the GPU decode that follows.** `measured` (M4)
At 8K-token requests, ANE prefill with 21 layers raised the next GPU decode TPOT by 1.96 ms (+3.35%, n 6,
p 0.016); 12 layers +0.80%. Loaded-but-unused programs cost only 0.78%, and closing every Core ML model before
decode left +3.29%: ~3.1 GiB of wired + compressed memory stays after close. Budget the ANE share by host
memory after close too, not only by the ANE resident limit (L14) and not only during prefill. Receipt
`runs/minicpm-ctx-decode-penalty-attribution/RESULT.md`.

**L39 - ANE error that passes a teacher-forced gate can still change a free-running answer; route exact-output requests to the GPU.** `measured` (M4)
- K = 12 FP16 ANE prefill MLP (prefill calls with >= 1024 rows only; decode, attention, norms and KV on the GPU):
  teacher-forced gate PASS (100% agreement on confident tokens), -8.2% suite TTFT over 9 valid blocks (commit
  757885d2). The free-running complete-answer review then found a changed answer on the 4096-token agent
  (tool-use) case; its score fell from 85.10 to 84.10.
- Per-layer ANE error on that request was 0.0013-0.0047 relative L2 with no dominant layer, so dropping
  layers had no lever. Routing every request that carries tool-protocol turns (an exact-output request) to
  the GPU for its whole prefill made both agent cases bit-identical to the frozen originals and kept the four
  document cases meaning-equivalent; gate PASS again (591ac563, not merged). Its bench (10 clean blocks, all
  candidate-faster, -3.1 to -4.2% TTFT per block, on the int8-decode tip) has no verdict: the worker hit its
  wall first. Evidence `campaigns/minicpm5-m4-ane-ctx-20261028/evidence/minicpm-ane-prefill-retry/`.
- Run a free-running complete-answer review at every length the oracle cannot reach, and decide the ANE
  route per request class, not only per length.

## 2026-10-31 to 11-02: MiniCPM-OCR-Jev on the M1 Pro (macOS 27.0.1, coremltools 9.0, 16 GB, shared host)

Source: EngineTailor Jev campaigns d-g on the laptop; receipts under
`Infinity/Agent4Kernel/et-jev-campaign/EngineTailor/runs/<slug>/`. Model: text 24 layers, hidden 2048, MLP 6144
(FP16 compute on MLX); vision tower 24 blocks, hidden 1024, GELU-tanh MLP 4096, run before a 2x2 patch merger;
two images per request; long rows T 2288-2786 text tokens. All timings under both EngineTailor Metal locks.

**L40 - `predict` blocks its thread until the ANE finishes, so tiles issued from one thread serialize.** `measured`
Dispatch-to-return time on a worker thread equals the completion wall (T 512 5.31 vs 4.75 ms; T 2786 19.42 vs
20.36 ms). A half-column text MLP split with one predict per layer was 0.953x the GPU GEMM at T 2786 but 1.416x
at T 512; a 6-tile split was 1.611x (38.0 vs 23.6 ms). Overlap has to come from GPU work submitted before the
blocking call (L43), not from more predict calls. Receipt `runs/jev-ane-handoff-probe/RESULT.md`.

**L41 - Keep Core ML in the engine's process: a process bridge ate a 1.75x MLP gain; in-process feeds are zero-copy.** `measured`
- A fused whole-layer FP16 MLP program was 41.1 ms vs the 72.3 ms GPU MLP at T 2786 alone. Served from a second
  process (the engine venv could not take coremltools), the pipe cost 11.9 ms, the feed and join 11.0 ms and
  eval serialization ~9 ms per layer: 72.9 vs 70.75 ms per layer, and every offloaded row 14-18% slower
  (`runs/jev-ane-mlp-offload-r3/RESULT.md`).
- In process, `predict` accepts `np.asarray` of an evaluated MLX array, a zero-copy view: 46.3 vs 61.2 ms per layer
  at T 2786 against the FP16 GPU tip (`runs/jev-ane-overlap-probe/RESULT.md`). Install coremltools in the
  engine's environment.

**L42 - In a lazy MLX forward, the first host read inside a layer drains the whole upstream graph.** `measured`
Building the ANE feed at layer 12 of a 2786-token forward first evaluated every op above it: 4.9 s for `eval(x)`
vs 0.2 ms to build the feed from an already evaluated `x`. Each wired variant was 9-30% slower end to end (row
4.3-5.1 s vs 3.97 s), although each beat the GPU MLP per layer alone. A per-layer offload must keep the GPU
graph flowing (L43) or it serializes the two units. Receipt `runs/jev-ane-overlap-probe/RESULT.md`.

**L43 - A GPU/ANE diagonal wavefront gained 11.6-12.4% on long requests.** `measured`
- Split T into K = 2 chunks zero-padded to 1408 rows. Per unit (layer L, chunk k): build chunk k+1's mixer
  (attention/GDN) graph, `mx.async_eval` it, then block on the ANE MLP predict of chunk k, then add. 24 fused FP16
  MLP programs, one shape, ~1.7-2 GB resident (under L14). Rows with T <= 1600 stay on the stock path.
- Probe 10.0-17.9% on four long rows (`runs/jev-ane-wavefront-probe/RESULT.md`); integrated, 16 paired blocks:
  suite median 2533.0 -> 2240.3 ms (-11.6%); 13 of 16 blocks valid under the swap rule, Hodges-Lehmann 12.4%,
  p 1.2e-4; gate PASS; merged (`runs/jev-ane-wavefront/owner-rescore/`).
- Steady state (instrumented, `jev-ane-wavefront-2-probe/stage1-timeline.json` in the retry worktree): the ANE
  predict is 85-90% of each 36-39 ms unit, gaps between predicts p50 3-4 ms (max 21 ms), host bridge 2.9-5.7 ms
  per unit. Per-shape programs scale with T (b2b 9.4 / 12.8 / 19.1 / 26.5 ms at T 512 / 704 / 1024 / 1408);
  chunking itself cost 1.0-2.2% at K = 2 and more at K = 4.
- Splitting neurons between the lanes, balancing fill/drain and K = 3 were all priced NO-GO: the GPU mixer, not
  the MLP, fills the GPU lane.
- The gain reproduced while every bench block saw 0.4-1.1 GB of host swap-outs (desktop agents had 2.1 of 3 GB
  swap in use); a ~2 GB resident ANE set leaves a 16 GB laptop near paging. Record swap per block.

**L44 - An idle ANE wakes slowly: 4-10x the back-to-back time after 60 ms idle.** `measured`
Fused text MLP predict, back to back / after 60 ms idle / under GPU mixer load: T 512 9.40 / 88.66 / 11.32 ms;
T 704 12.81 / 98.15 / 15.55; T 1024 19.06 / 98.81 / 20.54; T 1408 26.52 / 119.91 / 28.48. Gaps up to 21 ms showed
no penalty in the wavefront; the threshold between 21 and 60 ms is not measured. Keep predicts back to back
and warm the ANE before timing. Receipt `runs/jev-ane-wavefront-probe/RESULT.md` stage 1.

**L45 - GPU memory traffic slows the ANE: +10-20% under GPU matmuls, ~1.5x under heavy attention.** `measured`, cause `inferred`
L6 had the ANE keep 88-93% of its rate beside a compute-bound GPU GEMM. In the wavefront, predicts that ran beside
the same layer's second-chunk attention (twice the keys) took 37.3 / 35.2 ms vs 25.2 ms beside the first chunk's
and 23.8 ms alone (rows 655 / 1177). Memory-bandwidth contention is the likely cause (not isolated). Price the ANE
lane against the GPU work it actually overlaps. Receipt `stage1-timeline.json` (L43).

**L46 - A fixed-shape program costs its padded shape.** `measured`
One vision MLP program (fc1 1024->4096, GELU-tanh, fc2; all on the ANE) padded to the largest image, 3392 rows:
18.5-18.7 ms for every image (2916, 1904, 352 and 300 patches), where the GPU took 3.1-18.8 ms. The same program
at 768 rows took 3.61 ms. ANE rate ~3.1 TF/s at 3392 rows, ~3.6 at 768. Use one program per real shape or a
small bucket set, and count each bucket's weight copy against L14. Receipts: the first run's
`runs/jev-ane-wavefront-2-probe/evidence/stage3-vision.json` and the retry's `stage3-vision.json`.

**L47 - Count tokens at the op: a merger after the tower made a vision ANE price 4x too low.** `inferred`
The retry probe priced the vision MLP with merged-patch counts t·h·w/4 (729 and 476 on row 655) and called it
a GO at -12 to -16% of the suite. The 24 blocks run before the 2x2 merger on t·h·w = 2916 and 1904 rows (input
[4820, 1536]); its own GPU chains ran on those 4820 rows. Its per-image GPU pieces, "4x below the chains" and
marked as stale input, had sliced merged counts. At the real sizes and the measured ANE rate (L46), the ANE MLP
should cost ~23-27 ms per block for both images vs 25.7 ms on the GPU (617 ms / 24): per-block interleave has
no speed edge, and only overlapping the two images' lanes (GPU attention of one image while the ANE runs the
other's MLP, ceiling ~600 ms on row 655 before the bridge) can gain. A 4x gap between a piece and a chain on the
same tensor is a shape error until shown otherwise. Overturned by: ANE MLP timed at 2944 / 1920 rows.

**L48 - Core ML leaves compiled models in the user temp directory; a long campaign filled the disk.** `measured`
`ct.convert` and `MLModel(path)` write `tmp*.mlpackage` and `*.mlmodelc` under `getconf DARWIN_USER_TEMP_DIR`, and
crashed or killed workers never delete them. After two days of Jev campaigns, 387 entries held 27 GB (free disk
fell toward 0). Deleting entries older than 10 minutes that no process holds open (`lsof`) was safe for the
running workers. Cache compiled programs in a named directory and prune the temp directory on a timer.

## 2026-11-02: MiniCPM5-2B wavefront transfer on the M4 mini (macOS 27.0.1, coremltools 9.0, MLX 0.32.3)

**L49 - The M4 wavefront NO-GO came from a synchronous probe and a split-K switch; overlap holds on M4.** `measured`
- The probe (`runs/minicpm5-wf-probe-1`) ran `mx.eval(mixer)` before the blocking `predict`, so its composed
  unit was the serial sum by construction (21.74 vs 21.27 ms). Same layer-20 windows and program, interleaved
  rounds: sync 20.97 / 23.34 ms, async (`mx.async_eval(mixer)`, then `predict`, then `mx.eval`) 11.62 / 14.11 ms,
  mixer alone 9.06 / 11.86, ANE unit 11.92 / 11.76. The GPU mixer retires under the predict (2.5 ms tail when
  it is the longer lane), as on the M1 Pro (L43). An overlap probe must submit with `async_eval`.
- The K=2 drift is one dispatch switch. MLX 0.32.3 `matmul.cpp` sends a GEMM to SIMD split-K when
  ceil(M/16)*ceil(N/16) <= 1024 (2048 on 's'/'d' GPUs) and K >= max(M, N). k_proj / v_proj (N 256, K 2048)
  take split-K up to M 1024 and the regular kernel from M 1025: 2 ULP on 0.06% of outputs, bit-equal within
  each kernel. q_proj, MLP, rope, norm and SDPA were bit-equal across row counts. Padding k/v inputs to >= 1025
  rows made K=2 KV bit-equal to the full prefill in all 42 layers on both long cells; with the same M=1 head
  the logits were bit-equal too (0.625 / 0.75 without).
- The ANE MLP unit is ~1.9x the GPU BF16 MLP at PAD 1024 (11.9 vs 22.3 ms) and wakes cheaply on the M4
  (13.4 ms after 60 ms idle, vs 4-10x on the M1 Pro, L44). Per-layer operator evidence only; no model timing.
  Receipts and scripts: `reports/m4-wavefront-rootcause-20261102/` (run under both Metal locks on the mini).

**L50 - The M4 wavefront is worth a third of prefill at the model level, and is blocked by resident program
footprint rather than by overlap or exactness.** `measured`
- Model-level confirmation of L49 on the real 42-layer forward (`runs/minicpm5-wf-probe-2`, MiniCPM5-2B, two
  ~2K-token cells, three arms x 6 interleaved rounds with arm order rotated per round). Wavefront prefill
  1749.7 / 1811.0 ms against the production prefill's 2661.2 / 2652.5 ms = -34.25% / -31.72%. Arm distributions
  do not overlap (full 2638-2685, wavefront-order GPU 2704-2732, wavefront 1623-1905).
- Price the schedule's own cost with a same-order GPU-only arm. Running the wavefront order with the MLP on the
  GPU and one eval per chunk pair costs +2.06% / +2.25% against one eval for the whole prefill, so the ANE lane
  is worth ~36% / ~33% like-for-like rather than the headline 34% / 32%. Without that arm the schedule's
  overhead is silently charged to the ANE.
- Overlap at model scale, not just per unit: over 83 `predict` calls per cell the `async_eval`-submitted
  attention needed 2.85 / 1.96 ms of additional wait in total. Time `mx.eval` on the already-submitted graph
  *after* `predict` returns -- a near-zero interval is what separates real overlap from a fast serial schedule.
- The blocker is footprint. A per-layer ANE MLP needs one compiled program per layer; at PAD 1024 one program
  is 75,517,159 bytes compiled, so 42 of them are 2.95 GiB on top of the target's measured 10.13 GiB MLX peak,
  against a 12 GiB process cap on a 16 GiB machine. That figure is a bound from compiled size, not a measurement
  of resident cost -- measure what a real multi-program engine holds before designing around it.
- One compiled program can stand in for all layers when every layer's MLP has the identical shape and tile
  (here 2048-6144-2048 at PAD 1024): valid for timing, and the reason such a run's own KV and logits differ from
  the baseline. State that substitution next to the number, or the timing reads as a working engine.
- A healthy A/A calibration does not catch a wrong composition. Probe-1's was 4.65% false admission and 98.6%
  power at 0.5%, and it measured a serial program cleanly. Before reading an absence-of-overlap result as a
  hardware property, audit every synchronization call in the arm.
  Receipts: `runs/minicpm5-wf-probe-2/evidence/wavefront.json` in EngineTailor (archive-only lane, no candidate,
  gate not run; run under both Metal locks on the mini, queued behind a foreign job).
