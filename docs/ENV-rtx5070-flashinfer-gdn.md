# Env: FlashInfer GDN prefill on RTX 5070 Laptop (WSL2)

> **Paper vs install:** This file is a **machine fix note**. Paper Board B numbers
> bind to `manifest_id=rtx5070-qwen35-2b-camera-ready-20260725`
> (`paper/ENVIRONMENT-INDEX.md`). `environments/requirements-lock.txt` pins Torch 2.13 for
> the `enginetailor` env; the SGLang comparator uses a separate `enginetailor-anchors` env with
> Torch 2.11 + SGLang 0.5.15.

## Symptom

`flashinfer.gdn_prefill.chunk_gated_delta_rule` (sm_120a CuTe DSL) fails at
JIT load with:

```
cudaErrorUnsupportedPtxVersion (222)
```

PTX header shows `.version 9.3` / `Cuda compilation tools, release 13.3` while
the box is **driver 595.95 / system CUDA 13.2** (ptxas max PTX **9.2**).

## Root cause

`nvidia-cutlass-dsl` **4.6.x** (`libs-cu13`) embeds CUDA **13.3** NVVM and emits
PTX 9.3. Driver 595 cannot JIT that ISA. Not a FlashInfer API bug; not an enginetailor
kernel bug.

## Fix (this machine)

```bash
conda activate enginetailor
pip install --force-reinstall --no-deps \
  'nvidia-cutlass-dsl==4.5.3' \
  'nvidia-cutlass-dsl-libs-base==4.5.3' \
  'nvidia-cutlass-dsl-libs-cu13==4.5.3'
```

4.5.3 emits PTX **8.8** (CUDA 12.9 toolchain inside the wheel) and loads on
driver 595. Verified 2026-07-17:

- `chunk_gated_delta_rule` OK for Qwen3.5-2B shapes (`H=16`, `D=128`)
- `python -m enginetailor.smoke` PASS

`environments/requirements-lock.txt` pins 4.5.3 for this laptop path. Do **not** upgrade to
4.6.x here unless the **Windows host driver** is ≥ ~610 (CUDA 13.3).

`conda activate enginetailor` also sets `CUDA_HOME=/usr/local/cuda` via
`$CONDA_PREFIX/etc/conda/activate.d/cuda_home.sh`.

## Alternate fix

Upgrade the Windows NVIDIA driver so WSL2 advertises CUDA 13.3+ / PTX 9.3, then
4.6.x is fine (matches SM100/SM103).

## Qwen3.5-2B GDN dims

`linear_key_head_dim` = `linear_value_head_dim` = **128**, 16 heads — matches
FlashInfer sm_120 DSL `D=128` requirement.
