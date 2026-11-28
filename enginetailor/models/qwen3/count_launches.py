"""Count CUDA kernel launches inside ONE `forward_static` decode step — the
work that gets captured into the decode CUDA graph.

    python -m enginetailor.models.qwen3.count_launches [n_prefill]

`profile.py` counts launches on the EAGER `forward` path; the launch-count task
optimizes `forward_static` (the graph body), so we need to count THAT. We run
the static step eagerly (pre-capture) under torch.profiler and count distinct
CUDA kernel launches — the same launches the graph records. This is a
measurement helper (not a judge): the gate remains the acceptance authority.
"""

from __future__ import annotations

import sys

import torch

from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.models.qwen3.run import chat_prompt


@torch.inference_mode()
def main():
    n_prefill = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    device = "cuda"
    import os
    from tokenizers import Tokenizer
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    max_len = len(prompt) + n_prefill + 8

    dec = GraphDecoder(model, max_len)
    first = dec.prefill(prompt)
    dec.input_id[0] = first
    dec.idx[0] = dec.cur_len

    # warm up (cuBLAS workspaces, first-call costs)
    for _ in range(5):
        dec._run_static()
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile
    steps = 10
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            dec._run_static()
        torch.cuda.synchronize()
    evts = prof.key_averages()

    def _self_cuda(e):
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)

    # `aten::mm` etc. are dispatcher rows that carry the SAME self_cuda_time as
    # the device kernel they launched (double count). The real launch count is
    # the device kernels — the rows whose key is not an `aten::` op.
    dev_evts = [e for e in evts if _self_cuda(e) > 0 and not e.key.startswith("aten::")]
    n_dev = sum(e.count for e in dev_evts) // steps
    n_all = sum(e.count for e in evts if _self_cuda(e) > 0) // steps
    gpu_busy_ms = sum(_self_cuda(e) for e in dev_evts) / 1e3 / steps
    n_add = sum(e.count for e in evts if e.key == "aten::add") // steps

    print(f"\nforward_static (graph body): {n_dev} device kernel launches/token"
          f"   ({n_all} incl. aten:: dispatcher rows)")
    print(f"  aten::add launches/token: {n_add}")
    print(f"  summed kernel duration: {gpu_busy_ms:.3f} ms/token (GPU-busy floor)")
    print("\n=== top kernels (by CUDA self-time) ===")
    rows = sorted(
        ((e.key, e.count // steps, _self_cuda(e) / 1e3 / steps) for e in dev_evts),
        key=lambda r: -r[2],
    )
    for key, cnt, ms in rows[:20]:
        print(f"  {cnt:4d}x  {ms:8.4f} ms   {key[:60]}")


if __name__ == "__main__":
    main()
