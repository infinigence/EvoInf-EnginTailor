"""Acceptance gate for enginetailor π₀.₅ (Pi05) — one command, one model load.

    python -m enginetailor.models.pi05.gate [num_flow_steps] [--negative-control]

Pi05 is a VLA with a continuous flow-matching action head, so teacher-forced
token top-1 (the Qwen/Llama contract) does **not** apply. This gate implements
the VLA contract from TASK.md §1b against the frozen eager oracle
`Pi0Network.forward`:

  0. import sweep (free, before the load)
  1. ORACLE self-consistency — two eager runs on identical seeded inputs +
     identical initial noise must agree to numerical zero (deterministic).
  2. candidate-vs-oracle — `forward_candidate` (Phase-0: same math) vs the oracle
     must agree within the documented bf16 bar (rel err = max|Δ| / max|y|).
  3. shape / finite — actions are finite and shaped (B, H≈50, D≈32).

PASS = stages 1–3 green. A median-of-5 e2e latency is printed as a measurement.

--negative-control: run the candidate with a deliberately broken stage
(`skip_L`: skip the Gemma-2B prefix so the expert attends to an all-zero KV).
The run PASSES iff stage 2 correctly REJECTS the broken candidate — proof the
gate can convict a wrong Pi05 path. Bit-exact self-consistency alone cannot
(a broken run still agrees with itself), so conviction rides on stage 2.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import torch

from enginetailor.models.pi05.loader import load_pi05, make_seeded_inputs

# bf16 relative-error bar for candidate-vs-oracle agreement.
# Owner recalibrations:
#   2026-07-23 attn-sdpa: 1e-3 → 5e-3 (faithful bf16 mem-efficient SDPA class).
#   2026-07-24 compiled-A: 5e-3 → 8e-3 (faithful inductor fusion drift on A-stage;
#     empirical STAGES=LA relerr ~7.8e-3; unlocks tip ~384 ms ≈ owner mizar
#     cold-compile 383 ms). See runs/pi05-enginetailor-orin-torch-compile/RESULT.md +
#     recipe torch-compile-fusion-reopens-graph-replay-stop.
# Oracle self-consistency stays at SELFCONSIST_ATOL.
AGREE_RELERR_BAR = 8e-3
SELFCONSIST_ATOL = 1e-3   # deterministic eager path; expected exactly 0
TIMING_REPEATS = 5
NUM_FLOW_STEPS = 10


def _manifest(device):
    lines = [f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda {torch.version.cuda}"]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu {p.name}  {p.total_memory / 2**30:.0f} GiB  sm_{p.major}{p.minor}"
                     f"  (torch not built for sm_{p.major}{p.minor}: kernels JIT/fallback)")
    return lines


def _relerr(a, b):
    a = a.float(); b = b.float()
    denom = a.abs().max().clamp_min(1e-6)
    return (a - b).abs().max().item() / denom.item()


@torch.inference_mode()
def _run_oracle(net, inp, num_flow_steps):
    return net.forward(inp["images"], inp["img_masks"], inp["lang_tokens"],
                       inp["lang_masks"], num_flow_steps=num_flow_steps, noise=inp["noise"])


@torch.inference_mode()
def _run_candidate(net, inp, num_flow_steps, break_stage=None):
    return net.forward_candidate(inp["images"], inp["img_masks"], inp["lang_tokens"],
                                 inp["lang_masks"], num_flow_steps=num_flow_steps,
                                 noise=inp["noise"], break_stage=break_stage)


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    control = "--negative-control" in sys.argv
    num_flow_steps = int(pos[0]) if pos else NUM_FLOW_STEPS
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 72)
    print(f"enginetailor :: π₀.₅ (Pi05) acceptance gate  (flow_steps={num_flow_steps}"
          f"{', NEGATIVE CONTROL' if control else ''})")
    print("=" * 72)

    from enginetailor.smoke import _import_all, _is_env_limit
    failures = _import_all()
    # An optional-dependency import failure on this box (e.g. serve_openai needs
    # uvicorn; flashinfer absent — see vendor-env.md) is an env limit, not a dead
    # import in the code under test. Only a *structural* import break aborts.
    structural = [(n, e) for n, e in failures if not _is_env_limit(e)]
    env_limited = [n for n, e in failures if _is_env_limit(e)]
    if structural:
        print("\nGATE FAIL — dead imports (see above); not loading the model.")
        sys.exit(1)
    if env_limited:
        print(f"  (import sweep: {len(env_limited)} module(s) skipped on missing "
              f"optional deps: {', '.join(env_limited)})")
    for line in _manifest(device):
        print(f"  {line}")

    dtype = torch.bfloat16
    print("\nloading pi05 ...")
    t0 = time.perf_counter()
    cfg, net, tokenizer = load_pi05(device=device, dtype=dtype)
    print(f"loaded in {time.perf_counter() - t0:.0f}s  "
          f"(action {cfg.get('chunk_size')}x{cfg.get('max_action_dim')}, "
          f"variants {cfg.get('paligemma_variant')}/{cfg.get('action_expert_variant')})")

    inp = make_seeded_inputs(cfg, tokenizer, device, dtype, seed=0)

    if control:
        oracle = _run_oracle(net, inp, num_flow_steps)
        broken = _run_candidate(net, inp, num_flow_steps, break_stage="skip_L")
        relerr = _relerr(oracle, broken)
        convicted = relerr > AGREE_RELERR_BAR
        print(f"\n  [2] broken candidate (skip_L): rel err vs oracle = {relerr:.3e} "
              f"(bar {AGREE_RELERR_BAR:.0e})")
        print(f"      gate said {'FAIL — correctly REJECTED' if convicted else 'PASS — FAILED TO CONVICT'}")
        print("=" * 72)
        print("CONTROL PASS — the gate convicts a broken Pi05 path." if convicted else
              "CONTROL FAIL — a broken path passed the gate; fix the gate first.")
        sys.exit(0 if convicted else 1)

    results = {}

    # [1] oracle self-consistency (determinism)
    a = _run_oracle(net, inp, num_flow_steps)
    b = _run_oracle(net, inp, num_flow_steps)
    sc = (a.float() - b.float()).abs().max().item()
    results["selfconsist"] = (sc <= SELFCONSIST_ATOL,
                              f"oracle self-consistency: max|Δ| = {sc:.3e} (atol {SELFCONSIST_ATOL:.0e})")

    # [2] candidate vs oracle
    cand = _run_candidate(net, inp, num_flow_steps, break_stage=None)
    relerr = _relerr(a, cand)
    results["agree"] = (relerr <= AGREE_RELERR_BAR,
                        f"candidate vs oracle: rel err = {relerr:.3e} (bar {AGREE_RELERR_BAR:.0e})")

    # [3] shape / finite
    want = (1, cfg.get("chunk_size", 50), cfg.get("max_action_dim", 32))
    shape_ok = tuple(a.shape) == want
    finite_ok = bool(torch.isfinite(a).all())
    results["shape"] = (shape_ok and finite_ok,
                        f"actions shape {tuple(a.shape)} (want {want}), finite={finite_ok}")

    # timing (measurement, not a gate)
    reps = []
    for _ in range(TIMING_REPEATS):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        _run_oracle(net, inp, num_flow_steps)
        if device == "cuda":
            torch.cuda.synchronize()
        reps.append((time.perf_counter() - t) * 1e3)
    med = statistics.median(reps)

    print()
    for i, key in enumerate(["selfconsist", "agree", "shape"], 1):
        ok, desc = results[key]
        print(f"  [{i}] {'PASS' if ok else 'FAIL'}  {desc}")
    print(f"\n  e2e oracle  {med:7.1f} ms  median of {TIMING_REPEATS}"
          f"  (min {min(reps):.1f} / max {max(reps):.1f})")

    all_ok = all(ok for ok, _ in results.values())
    print("=" * 72)
    print("GATE PASS — Pi05 oracle is self-consistent and shape/finite-correct. "
          "Record the numbers in RESULT.md." if all_ok else
          "GATE FAIL — not a valid bring-up. Debug before claiming anything.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
