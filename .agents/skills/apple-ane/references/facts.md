# ANE facts (hardware, API, external evidence)

Status as in the lessons ledger. External numbers are `unverified` here until reproduced.

## Hardware

| chip | ANE nominal | GPU (FP32/FP16 peak, measured MLX GEMM) | ANE bandwidth (anemll-bench) | system bandwidth |
|---|---|---|---|---|
| M1 Pro | 11 TOPS, 16 cores (Apple) | 4.6 TF/s peak; 3.92 TF/s MLX FP16 GEMM 4096^3 | 55 GB/s | 200 GB/s |
| M2 | 15.8 TOPS (Apple) | 3.6 TF/s peak | 60 GB/s | 100 GB/s |
| M4 | 38 TOPS (Apple, INT8); 6-7.8 TF/s FP16 conv measured (L17) | ~4.3 TF/s peak; 3.29 TF/s MLX BF16 GEMM; 3.4-3.65 Q4 dequant+matmul (L17) | 64 GB/s | 120 GB/s |

- M4 ANE measured by maderix/ANE (private API, conv benchmark): 18.6 TOPS FP16, 35 TOPS INT8 W8A8. `unverified`
- The ANE reads memory much more slowly than the system can deliver (anemll-bench), so it suits
  compute-bound GEMMs (high T), not bandwidth-bound decode. `unverified` for our shapes beyond L1/L6.
- M5's GPU Neural Accelerators sit inside the GPU shader cores; they are not the ANE.
- GPU and ANE share unified memory and the package power budget; a weak adapter throttles both.

## Core ML API (coremltools 9.0)

- Build: `coremltools.converters.mil.Builder` program, `ct.convert(..., convert_to='mlprogram',
  compute_precision=FLOAT16, compute_units=CPU_AND_NE, minimum_deployment_target=ct.target.iOS18)`.
  In 9.0 the macOS targets are aliases of the iOS ones (`ct.target.iOS18` for macOS 15+).
- Placement: `MLComputePlan.load_from_path(compiled_path, compute_units)`; per op
  `get_compute_device_usage_for_mlprogram_operation(op).preferred_compute_device`
  (`MLNeuralEngineComputeDevice` / GPU / CPU). `const`/`constexpr_*` ops report no device.
- Timing: `MLModel.last_predict_duration_in_nano_seconds` after `predict` = Core ML time without
  Python conversion.
- Compression: `coremltools.optimize.coreml.linear_quantize_weights` (`OpLinearQuantizerConfig`:
  int8/uint8/int4/uint4, per_channel or per_block) and `palettize_weights` (`OpPalettizerConfig`:
  kmeans LUT, per_grouped_channel). Placement on the ANE depends on the format (lessons L5).
- Each distinct input shape is a separate compiled program; compile once per shape and cache.
- `MLModel.predict` blocks the calling thread until the ANE finishes; submit GPU work first with
  `mx.async_eval`, never `mx.eval`, which waits for it (lessons L40, L43, L49).
  It accepts a NumPy view of an evaluated MLX array without a copy (L41).
- `ct.convert` and `MLModel(path)` leave `tmp*.mlpackage` / `*.mlmodelc` in `getconf DARWIN_USER_TEMP_DIR`;
  killed processes never remove them (L48).

## Private API

`AppleNeuralEngine.framework` (`_ANEInMemoryModel`, `_ANEClient`, `_ANECompiler`, `_ANERequest`,
`_ANEIOSurfaceObject`): used by maderix/ANE for in-memory MIL compile, IOSurface zero-copy GPU<->ANE
and a ~119-compile-per-process limit. Not production; fails to compile on macOS 27.0.1 (lessons L9).

## External projects (read before reinventing)

- ANEMLL (github.com/Anemll/Anemll): LLM conversion to Core ML for the ANE (LLaMA, Qwen 2.5/3,
  Gemma 3), chunked models, in-model argmax, ANE profiler; notes "LUT4 quality is fairly low due to
  lack of Block Quantization on Apple Neural Engine".
- anemll-bench: ANE bandwidth per chip.
- maderix/ANE: private-API compile, training, INT8 W8A8, IOSurface sharing, SRAM probes.
- hollance/neural-engine: collected ANE knowledge.
- apple/ml-ane-transformers and apple/ml-stable-diffusion: ANE-friendly layouts ([B,C,1,S], 1x1 conv).
