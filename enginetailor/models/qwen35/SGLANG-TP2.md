# Qwen3.5 SGLang TP2 adapter

This route executes **external SGLang**, while [model_moe.py](model_moe.py) is the
native Qwen3.5 MoE implementation. The adapter's protected native reference runs
in a short-lived process and exits before the two-GPU provider starts; the
reference is not the serving runtime.

| Responsibility | Source |
| --- | --- |
| Frozen workload, provider environment and native reference worker | [sglang_tp2_contract.py](sglang_tp2_contract.py) |
| Admission, managed server lifetime, reference comparison and receipts | [gate_sglang_tp2.py](gate_sglang_tp2.py) |
| Exact workload throughput/latency board and process audit | [bench_sglang_tp2.py](bench_sglang_tp2.py) |
| Hash-bound schema-v4 reference | [testdata/qwen35_sglang_tp2_reference.json](testdata/qwen35_sglang_tp2_reference.json) |
| Target-specific Runtime Host packaging | provider plugin (`../../../targets/qwen35-122b-a10b-fp8-sm100-tp2/provider_plugin/README.md`, not distributed) |

The frozen provider is Qwen3.5-122B-A10B-FP8 revision
`a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`, SGLang commit
`2a51dee179cb3ebde8cf54185017eba65217203a`, TP2 on SM100. The contract records
checkpoint metadata hashes, package versions, CUDA and physical-device
requirements. `ENGINETAILOR_QWEN35_TP2_PYTHON`, `ENGINETAILOR_QWEN35_TP2_SGLANG_ROOT` and `HF_HOME`
control local path resolution; they do not relax identity checks. Where the
repository provider config/receipt exists, its protected digests also apply.
This historical target remains SM100 even when new work uses SM103-M2.

After provisioning and admission under the matching two-GPU broker lease, the
faithful entrypoint requires `ENGINETAILOR_PREFILL_GEMM=fp8`:

```bash
python -m enginetailor.models.qwen35.gate_sglang_tp2 \
  --fp8-baseline-attr=sglang_checkpoint_native_block_fp8
```

The gate manages the localhost child server and cleanup, sends fixed token
inputs over HTTP, compares observations with the protected reference and emits
structured evidence plus a terminal verdict. Reference capture and diagnostic
flags are owner tooling; a diagnostic capture is not an acceptance receipt.
Keep the server and consumers in the same bounded broker job.

The benchmark requires the exact explicit workload:

```bash
python -m enginetailor.models.qwen35.bench_sglang_tp2 \
  --decode-batches 1 8 32 108 --decode-input-len 1024 --decode-output-len 64 \
  --prefill-lengths 1024 8192 32767 --prefill-output-len 1 \
  --rounds 3 --process-audit-seconds 1 --output /absolute/report.json
```

It writes JSON samples, aggregate metrics and provider provenance. The seven
extra admission tokens in the server context are not a change to the 32767-token
input workload. Benchmark measurements do not replace the quality gate.

The provider plugin, retained under `targets/` rather than the generic base
projection, supplies `MODEL_PLAN` and `ENGINE_PROVIDER`. Its plan binds the
checkpoint, reference/receipt, environment, topology and capacity. The provider
owns one SGLang child process: it translates a `GenerationRequest` to `/generate`
and yields the completed text with a stop marker; it does not stream individual
tokens, and its `cancel` method returns false. `close` stops the process group
and clears temporary resources. The Host owns accelerator selection and leasing.
Use the plugin's own README for build/materialization and package admission;
no qualified plugin is minted by rearranging source documentation.
