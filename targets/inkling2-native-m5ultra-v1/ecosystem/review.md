# Ecosystem review — inkling2-native-m5ultra-v1 (2026-11-23)

Same discovery snapshot as `targets/inkling2-mini-m5ultra-v1/ecosystem/broad.json` (2026-11-22). The
only change is the target runtime, which is now EngineTailor's in-tree engine instead of oMLX.

| candidate | decision | why |
|---|---|---|
| `omlx` | admitted_for_trial | It is now the **source of the vendored engine** (Apache-2.0, `enginetailor/models/inkling2/vendor/VENDOR.md`) and the **comparison baseline** (clean MTP-off 703.78 s). It is not a runtime: no `omlx-server` and no `omlx` import at run time. |
| `mlx` | admitted_for_trial | The array runtime the in-tree engine executes on (0.32.4 in the bundled interpreter). Native NVFP4/MXFP8 dtypes, NAX kernels and `mx.compile`, `mx.fast`, `mx.metal` are the operator-work surface. |
| `mlx-lm` | deferred | The snapshot marks it `incompatible`: no `inkling2_loop` architecture on main. Its model code is not used. The in-tree loader calls only generic helpers (`load_config`, `infer_quant_config`, `load_tokenizer`) and cache classes. Those are a dependency of the vendored engine, not a candidate under trial. |
| `inkling2-mini` | admitted_for_trial | The anchor arm, the only arm this campaign measures. |
| `inkling2-mini-oq4e-mtp` | deferred | Weight precision was shown not to be a decode lever (oq4e: per-cycle cost unchanged). Revisit for stage 2. |
| `inkling2-mini-4bit` | deferred | Not part of this workload's comparison. |
