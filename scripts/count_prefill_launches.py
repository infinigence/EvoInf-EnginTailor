"""Scratch: count device kernel launches for the eager prefill, oracle vs fused.

    python scripts/count_prefill_launches.py [n_tokens]

`count_launches` (protected) is decode-only; this is the prefill analogue for
this task. Counts distinct CUDA kernel launches inside ONE eager prefill of the
ORACLE `model.forward` vs the OPTIMIZED `model.forward_prefill`, at the same
prompt length. Measurement helper, not a judge — the gate is the authority.
"""
import sys

import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3


def _self_cuda(e):
    return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)


@torch.inference_mode()
def count(model, fn_name, n_tokens, reps=5):
    from torch.profiler import ProfilerActivity, profile
    ids = torch.arange(n_tokens, device=model.device) % 32000
    fn = getattr(model, fn_name)

    def one():
        cache = KVCache(model.n_layers, n_tokens + 8, model.n_kv, model.head_dim,
                        model.device, model.dtype)
        fn(ids, cache)

    for _ in range(3):
        one()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            one()
        torch.cuda.synchronize()
    evts = prof.key_averages()
    dev = [e for e in evts if _self_cuda(e) > 0 and not e.key.startswith("aten::")]
    n_dev = sum(e.count for e in dev) // reps
    busy = sum(_self_cuda(e) for e in dev) / 1e3 / reps
    return n_dev, busy


@torch.inference_mode()
def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    cfg, weights = load_qwen3(find_model_dir("Qwen/Qwen3-4B"), device="cuda",
                              dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, "cuda")
    print(f"prefill launch count @ {n} tokens  (norm={model.norm_backend} rope={model.rope_backend})")
    for name, label in [("forward", "ORACLE forward"),
                        ("forward_prefill", "FUSED  forward_prefill")]:
        n_dev, busy = count(model, name, n)
        print(f"  {label:26s}  {n_dev:5d} device kernels/prefill   {busy:7.3f} ms GPU-busy")


if __name__ == "__main__":
    main()
