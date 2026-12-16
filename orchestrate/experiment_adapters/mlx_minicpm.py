"""Launch envelope for the reviewed MiniCPM5 local-agent experiment.

This module admits one measured target; it is not a model runtime abstraction.
"""
from orchestrate.experiment_target import resolve_hf


def validate(target):
    from orchestrate.reproduce_campaign import ReproductionError
    if (target.accelerator != "metal"
            or target.experiment["resources"]["mode"] != "lock"
            or target.repo_id != "openbmb/MiniCPM5-2B"
            or target.revision != "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
            or target.workload != {"name": "agent-v1-b1-ctx4096-o256", "batch": 1, "max_new_tokens": 256,
                                   "max_context": 4096, "suite_cases": 16}
            or target.experiment["semantic"]["baseline_variant"] != "public"
            or target.experiment["semantic"]["candidate_variant"] != "candidate"):
        raise ReproductionError(
            "mlx_minicpm requires the reviewed MiniCPM5-2B Metal b1/ctx4096/o256 "
            "16-question agent suite with public/candidate selections")


def semantic_runtime(target):
    return "minicpm-mlx"


def resolve_model(target, python, offline, run):
    # resolve_hf verifies the pinned snapshot identity; the trusted target loader
    # additionally validates architecture and every required checkpoint tensor.
    return resolve_hf(target, python, offline, run)


def preflight(target, python, run):
    import json
    from orchestrate.experiment_target import device_run
    from orchestrate.reproduce_campaign import ReproductionError
    probe = device_run(target, [str(python), "-c",
        "import json, mlx.core as mx; "
        "assert mx.metal.is_available(), 'MLX Metal unavailable'; "
        "print(json.dumps(mx.device_info()))"], run=run, capture=True)
    hardware = json.loads(probe.stdout)
    if (hardware.get("device_name") != target.device_name
            or hardware.get("memory_size") != target.memory_bytes):
        raise ReproductionError(
            f"hardware mismatch: expected {target.device_name}/{target.memory_bytes} bytes, "
            f"observed {hardware.get('device_name')}/{hardware.get('memory_size')} bytes")
    run([str(python), "-c", "import importlib.util; "
         "assert all(importlib.util.find_spec('enginetailor.models.minicpm.' + name) "
         "is not None for name in ('contract', 'reference', 'gate', 'bench')), "
         "'reviewed MiniCPM judge infrastructure is missing'"], capture=True)
