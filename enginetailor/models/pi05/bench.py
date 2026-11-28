"""B=1 end-to-end latency bench for the enginetailor π₀.₅ (Pi05) oracle.

    python -m enginetailor.models.pi05.bench [num_flow_steps]

Measures the full V→L→A eager forward (SigLIP + Gemma-2B prefix + 10-step
flow-matching action expert) as a median of 5 after warmup — the primary metric
for the Pi05 bring-up cell. Uses the same seeded inputs the gate uses, so the
number is reproducible. The mizar-robo same-box eager anchor (810.2 ms, frozen
prior — runs/pi05-orin-bringup) is comparison only; mizar is not modified.
"""

from __future__ import annotations

import statistics
import sys
import time

import torch

from enginetailor.models.pi05.loader import load_pi05, make_seeded_inputs

WARMUP = 3
REPEATS = 5
MIZAR_ANCHOR_MS = 810.2


@torch.inference_mode()
def _once(net, inp, num_flow_steps):
    return net.forward(inp["images"], inp["img_masks"], inp["lang_tokens"],
                       inp["lang_masks"], num_flow_steps=num_flow_steps, noise=inp["noise"])


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    num_flow_steps = int(pos[0]) if pos else 10
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    print("=" * 72)
    print(f"enginetailor :: Pi05 e2e bench  (B=1, flow_steps={num_flow_steps}, {device})")
    print("=" * 72)

    t0 = time.perf_counter()
    cfg, net, tokenizer = load_pi05(device=device, dtype=dtype)
    print(f"loaded in {time.perf_counter() - t0:.0f}s")
    inp = make_seeded_inputs(cfg, tokenizer, device, dtype, seed=0)

    for _ in range(WARMUP):
        _once(net, inp, num_flow_steps)
    if device == "cuda":
        torch.cuda.synchronize()

    reps = []
    for _ in range(REPEATS):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        _once(net, inp, num_flow_steps)
        if device == "cuda":
            torch.cuda.synchronize()
        reps.append((time.perf_counter() - t) * 1e3)

    med = statistics.median(reps)
    print(f"\n  e2e infer  {med:7.1f} ms  median of {REPEATS}"
          f"  (min {min(reps):.1f} / max {max(reps):.1f})")
    print(f"  mizar eager anchor (frozen prior, comparison only): {MIZAR_ANCHOR_MS:.1f} ms"
          f"   ratio {med / MIZAR_ANCHOR_MS:.2f}x")


if __name__ == "__main__":
    main()
