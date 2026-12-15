"""Qwen3 CUDA launch wiring; hardware qualification is still a campaign gate."""
import json
import os

from enginetailor.capability import class_token
from orchestrate.experiment_target import device_run, resolve_hf


def validate(target):
    from orchestrate.reproduce_campaign import ReproductionError
    if (target.accelerator != "cuda" or target.experiment["resources"]["mode"] not in {"broker", "lock"}
            or target.repo_id != "Qwen/Qwen3-4B"
            or target.revision != "1cfa9a7208912126459214e8b04321603b3df60c"
            or target.experiment["semantic"]["baseline_variant"] != "public"
            or target.experiment["semantic"]["candidate_variant"] != "public"):
        raise ReproductionError("cuda_qwen3 requires the pinned Qwen3-4B BF16 public path and broker or lock resource mode")
    w = target.workload
    if (set(w) != {"batch", "prompt_tokens", "steps", "max_context"}
            or any(type(x) is not int or x < 1 for x in w.values())
            or w["batch"] != 1 or w["max_context"] < w["prompt_tokens"] + w["steps"]):
        raise ReproductionError("cuda_qwen3 requires positive b1 generation dimensions and sufficient context")


def semantic_runtime(target):
    return "qwen3-cuda"


def resolve_model(target, python, offline, run):
    return resolve_hf(target, python, offline, run)


def preflight(target, python, run):
    from orchestrate.reproduce_campaign import ReproductionError, hardware_mismatch
    probe_env = None
    if target.experiment["resources"]["mode"] == "lock" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        probe_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(target.gpu_index)}
    output = device_run(target, [str(python), "-c", (
        "import json,torch,huggingface_hub; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "assert torch.cuda.device_count()==1, 'one admitted GPU required'; "
        "p=torch.cuda.get_device_properties(0); "
        "print('ENGINETAILOR_DEVICE='+json.dumps("
        "{'capability':[p.major,p.minor],'memory':p.total_memory}))"
    )], run=run, env=probe_env, capture=True).stdout
    rows = [line.removeprefix("ENGINETAILOR_DEVICE=") for line in output.splitlines()
            if line.startswith("ENGINETAILOR_DEVICE=")]
    if len(rows) != 1:
        raise ReproductionError("CUDA probe did not return exactly one device identity")
    observed = json.loads(rows[0])
    capability = observed.get("capability")
    observed_class = (
        class_token(tuple(capability))
        if isinstance(capability, list) and len(capability) == 2 else None
    )
    if (observed_class != target.device_name
            or observed.get("memory") != target.memory_bytes):
        raise hardware_mismatch(target, observed_class, observed.get("memory"))
