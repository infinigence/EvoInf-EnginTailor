"""The qualified Qwen3 MLX launch envelope; restrictions belong here."""
from orchestrate.experiment_target import resolve_hf


def validate(target):
    from orchestrate.reproduce_campaign import ReproductionError
    if (target.accelerator != "metal" or target.experiment["resources"]["mode"] != "lock"
            or target.repo_id != "Qwen/Qwen3-0.6B"
            or target.revision != "c1899de289a04d12100db370d81485cdf75e47ca"
            or target.workload != {"batch": 1, "prompt_tokens": 512, "steps": 128, "max_context": 2048}
            or target.experiment["semantic"]["baseline_variant"] != "public"
            or target.experiment["semantic"]["candidate_variant"] != "fusion"):
        raise ReproductionError("mlx_qwen3 supports the reviewed Qwen3-0.6B Metal p512/o128/b1 public/fusion envelope")


def semantic_runtime(target):
    return "mlx"


def resolve_model(target, python, offline, run):
    return resolve_hf(target, python, offline, run)


def preflight(target, python, run):
    import json
    from orchestrate.reproduce_campaign import ReproductionError, hardware_mismatch
    if target.experiment:
        from orchestrate.experiment_target import device_run
        def _run(argv, **kwargs):
            return device_run(target, argv, run=run, **kwargs)
    else:
        _run = run
    _run([str(python), "-c", "import torch, mlx.core, mlx_lm, huggingface_hub; "
          "assert torch.backends.mps.is_available(), 'PyTorch MPS unavailable'"], capture=True)
    hardware = json.loads(_run([str(python), "-c", "import json, mlx.core as mx; "
                                "print(json.dumps(mx.device_info()))"], capture=True).stdout)
    if (hardware.get("device_name") != target.device_name or
            hardware.get("memory_size") != target.memory_bytes):
        raise hardware_mismatch(target, hardware.get("device_name"), hardware.get("memory_size"))
    gate_defaults = json.loads(_run([str(python), "-c", (
        "import json; from enginetailor.models.mlx import runner as r; "
        "print(json.dumps({'model':r.DEFAULT_MODEL,'revision':r.DEFAULT_REVISION,"
        "'prompt_tokens':r.DEFAULT_PROMPT_TOKENS,'steps':r.DEFAULT_STEPS,"
        "'max_context':r.DEFAULT_MAX_CONTEXT}))"
    )], capture=True).stdout)
    expected_defaults = {"model": target.repo_id, "revision": target.revision,
                         **{key: target.workload[key] for key in ("prompt_tokens", "steps", "max_context")}}
    if gate_defaults != expected_defaults:
        raise ReproductionError("trusted Qwen gate defaults differ from the reviewed target config")
    _run([str(python), "-c", (
        "import importlib.metadata as m, pathlib, sys; "
        "pins=[line.strip().split('==',1) for line in pathlib.Path(sys.argv[1]).read_text().splitlines() "
        "if line.strip() and not line.lstrip().startswith('#')]; "
        "mismatches=[f'{name}: expected {version}, found {m.version(name)}' "
        "for name,version in pins if m.version(name)!=version]; "
        "assert not mismatches, '; '.join(mismatches)"
    ), str(target.environment_lock)], capture=True)
