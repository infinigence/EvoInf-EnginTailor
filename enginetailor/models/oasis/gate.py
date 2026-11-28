"""Acceptance gate for Oasis-500M — one command, one model load.

    python -m enginetailor.models.oasis.gate [n_frames] [--negative-control] [--variant graph]

Oasis emits latent video frames, not tokens, so teacher-forced top-1 does not
apply.  This gate uses the repo's continuous-output comparison (relative L2 +
cosine, as `enginetailor/gate_pi05.py` and `enginetailor/gate_walloss.py` do) against the frozen
eager oracle in `enginetailor/model_oasis.py`.

  0. import sweep (free, before the load)
  1. candidate-vs-oracle latent agreement over a rollout that REACHES the
     saturated window — rel-L2 and cosine, THE authority
  2. worst single-frame rel-L2, so late drift cannot hide inside a whole-
     trajectory norm
  3. decoded uint8 frame agreement (end-to-end through the VAE)
  4. determinism: the oracle rerun in-process must be bit-identical, which is
     what proves the pinned noise stream (TASK §4) actually pinned anything
  5. weights untouched: the candidate seam may shadow methods, never mutate
     parameters
  6. coverage: the run must actually have exercised saturated-window frames,
     otherwise a graph-replay candidate was never executed at all
  7. timing: candidate ms/frame. Measurement, not acceptance.

PASS = stages 1-6 green.  Exit 0 iff PASS.

## Where the bar comes from

TASK §4 asks for the bar to be derived, not assumed.  Measured on this box
(`runs/oasis500m-sm100-bringup/`, and reprinted by `--calibrate`):

  * oracle rerun, same process, same seed  -> rel-L2 0.000e+00  (the floor)
  * oracle seed 0 vs seed 1                -> rel-L2 6.619e-01  (a genuinely
    different trajectory — the scale a real divergence lands at)

So the noise floor is exactly zero and the signal is ~0.66.  The repo's
existing VLA values (8e-3 / 0.999) sit ~80x below a real divergence and
infinitely above the floor, which makes them a comfortable, auditable choice
here rather than an arbitrary one.  Both shipped candidates in fact land at
0.000e+00 — bit-identical — so the bar is not doing load-bearing work for
them; it is there for a future candidate that trades exactness for speed.

--negative-control: install the candidate with one deliberate off-by-one in the
spatial rotary position table.  The run PASSES iff stage 1 correctly REJECTS
it — proof the gate can convict.
"""

from __future__ import annotations

import statistics
import sys
import time

REL_L2_BAR = 8e-3
COSINE_BAR = 0.999
# Production length, not "just past the saturated window".
#
# This was 36 (>= max_frames + 4), which exercises the saturated window and is
# ~5x faster. The campaign proved that is not merely optimistic but BLIND: on a
# rollout that eats its own output, error compounds with frame index, so a
# shape-changing candidate scored rel-L2 0.000e+00 with 0/24,883,200 decoded
# bytes differing at 36 frames -- and 1.637e-01, worst frame 3.969e-01, 43.55%
# of bytes differing, at 200. See recipes/feedback-rollout-gate-length-must-
# match-production.md and runs/oasis-context-frame-redundant-recompute.
#
# The declared workload is --num-frames 200; the acceptance authority must cover
# it. A shorter run is available as an explicit positional argument for fast
# iteration, but it is not an acceptance result. The bar itself (REL_L2_BAR,
# COSINE_BAR) is unchanged -- this widens coverage, not tolerance.
DEFAULT_FRAMES = 200
DEFAULT_DDIM_STEPS = 10
DEFAULT_VARIANT = "graph"
TIMING_REPEATS = 3
SEED = 0


def _import_sweep():
    """Same idea as enginetailor.smoke: surface a dead import before a 15s model load."""
    import importlib
    import pkgutil

    import enginetailor

    failures = []
    for info in pkgutil.walk_packages(enginetailor.__path__, prefix="enginetailor."):
        try:
            importlib.import_module(info.name)
        except ImportError as exc:
            if info.name in ("enginetailor.serve_openai",):
                continue
            failures.append((info.name, exc))
        except Exception as exc:  # noqa: BLE001
            failures.append((info.name, exc))
    return failures


def _agreement(candidate, reference):
    import torch

    a = candidate.detach().to(torch.float32).flatten()
    b = reference.detach().to(torch.float32).flatten()
    denominator = torch.linalg.vector_norm(b)
    rel_l2 = float(torch.linalg.vector_norm(a - b) / denominator)
    cosine = float(
        torch.nn.functional.cosine_similarity(a[None], b[None], dim=1).squeeze()
    )
    return rel_l2, cosine


def _per_frame_rel_l2(candidate, reference):
    import torch

    worst, worst_frame = -1.0, -1
    for frame in range(reference.shape[1]):
        a = candidate[:, frame].to(torch.float32).flatten()
        b = reference[:, frame].to(torch.float32).flatten()
        denominator = float(torch.linalg.vector_norm(b))
        if denominator == 0.0:
            continue
        value = float(torch.linalg.vector_norm(a - b)) / denominator
        if value > worst:
            worst, worst_frame = value, frame
    return max(worst, 0.0), worst_frame


def _fingerprint(dit):
    import torch

    with torch.no_grad():
        return [
            (name, float(p.detach().to(torch.float64).sum()))
            for name, p in sorted(dit.named_parameters())
        ]


def main():
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    control = "--negative-control" in sys.argv
    calibrate = "--calibrate" in sys.argv
    variant = DEFAULT_VARIANT
    for argument in sys.argv[1:]:
        if argument.startswith("--variant="):
            variant = argument.split("=", 1)[1]
    n_frames = int(positional[0]) if positional else DEFAULT_FRAMES

    print("=" * 72)
    print(f"enginetailor :: Oasis-500M acceptance gate   ({n_frames} frames, "
          f"{DEFAULT_DDIM_STEPS} DDIM steps, variant={variant}"
          f"{', NEGATIVE CONTROL' if control else ''})")
    print("=" * 72)

    failures = _import_sweep()
    for name, exc in failures:
        print(f"  dead import {name}: {type(exc).__name__}: {exc}")
    if failures:
        print("\nGATE FAIL — dead imports (see above); not loading the model.")
        sys.exit(1)

    import torch

    from enginetailor.models.oasis.loader import import_reference, load_inputs, load_oasis
    from enginetailor.models.oasis.model import OasisRollout

    reference = import_reference()
    started = time.perf_counter()
    dit, vae, provenance = load_oasis(device="cuda")
    engine = OasisRollout(dit, vae, device="cuda")
    properties = torch.cuda.get_device_properties(0)
    print(f"  loaded {provenance['dit_params']:,}-param DiT in "
          f"{time.perf_counter() - started:.0f}s on {properties.name} "
          f"sm_{properties.major}{properties.minor}; reference @ "
          f"{provenance['reference_git_revision'][:12]}")
    if n_frames < engine.max_frames + 2:
        print(f"\nGATE FAIL — n_frames={n_frames} never reaches the saturated "
              f"window (max_frames={engine.max_frames}); the gate would not "
              "exercise the candidate's fixed-shape path.")
        sys.exit(1)

    frames, actions = load_inputs(
        reference, n_prompt_frames=1, total_frames=n_frames
    )
    frames = frames.to("cuda")
    actions = actions.to("cuda")
    x0 = engine.encode_prompt(frames, n_prompt_frames=1)
    rollout_kwargs = dict(
        x=x0, actions=actions, total_frames=n_frames,
        ddim_steps=DEFAULT_DDIM_STEPS, n_prompt_frames=1, seed=SEED,
    )

    saturated_seen = []
    engine.disable_candidate()
    before = _fingerprint(dit)
    oracle = engine.rollout(
        forward=None,
        frame_hook=lambda i, s: saturated_seen.append(i)
        if i >= engine.max_frames - 1 else None,
        **rollout_kwargs,
    )
    oracle_rerun = engine.rollout(forward=None, **rollout_kwargs)

    engine.enable_candidate(variant, negative_control=control)
    candidate = engine.rollout(forward=engine.forward_candidate, **rollout_kwargs)
    after = _fingerprint(dit)

    rel_l2, cosine = _agreement(candidate, oracle)
    worst, worst_frame = _per_frame_rel_l2(candidate, oracle)

    if calibrate:
        other = engine.disable_candidate().rollout(
            forward=None, **dict(rollout_kwargs, seed=SEED + 1))
        seed_rel, _ = _agreement(other, oracle)
        rerun_rel, _ = _agreement(oracle_rerun, oracle)
        print(f"\n  bar calibration: oracle rerun rel-L2 {rerun_rel:.3e} (floor), "
              f"seed {SEED} vs {SEED + 1} rel-L2 {seed_rel:.3e} (a real divergence), "
              f"bar {REL_L2_BAR:.3e}")
        engine.enable_candidate(variant, negative_control=control)

    results = {}
    results["agreement"] = (
        rel_l2 <= REL_L2_BAR and cosine >= COSINE_BAR,
        f"candidate({variant}) vs oracle latents: rel-L2 {rel_l2:.3e} "
        f"(bar {REL_L2_BAR:.3e}), cosine {cosine:.6f} (bar {COSINE_BAR})",
    )
    results["per_frame"] = (
        worst <= REL_L2_BAR,
        f"worst single-frame rel-L2 {worst:.3e} at frame {worst_frame} "
        f"(bar {REL_L2_BAR:.3e})",
    )

    if control:
        # Only stage 1/2 are meaningful for a control run: a broken denoiser
        # must be convicted by the authority stage, not by a side check.
        convicted = not results["agreement"][0] or not results["per_frame"][0]
        print(f"\n  [1] off-by-one rotary control: gate said "
              f"{'FAIL — correctly REJECTED' if convicted else 'PASS — FAILED TO CONVICT'}")
        print(f"      ({results['agreement'][1]})")
        print(f"      ({results['per_frame'][1]})")
        print("=" * 72)
        print("CONTROL PASS — the gate convicts a broken denoiser." if convicted
              else "CONTROL FAIL — a broken denoiser passed the gate; fix the gate first.")
        sys.exit(0 if convicted else 1)

    try:
        oracle_frames = engine.decode(oracle, n_frames)
        candidate_frames = engine.decode(candidate, n_frames)
        differing = int((oracle_frames != candidate_frames).sum())
        total = oracle_frames.numel()
        decoded_rel, _ = _agreement(candidate_frames, oracle_frames)
        results["decoded"] = (
            decoded_rel <= REL_L2_BAR,
            f"decoded uint8 frames: {differing}/{total} bytes differ "
            f"({differing / total:.4%}), rel-L2 {decoded_rel:.3e}",
        )
    except Exception as exc:  # noqa: BLE001
        results["decoded"] = (
            False,
            f"decode — CRASHED: {type(exc).__name__}: {str(exc).splitlines()[0][:60]}",
        )

    rerun_rel, _ = _agreement(oracle_rerun, oracle)
    results["determinism"] = (
        rerun_rel == 0.0,
        f"oracle rerun is bit-identical (rel-L2 {rerun_rel:.3e}) — the pinned "
        "noise stream is actually pinned",
    )

    drifted = [name for (name, a), (_, b) in zip(before, after) if a != b]
    results["weights"] = (
        not drifted,
        f"candidate seam left all {len(before)} parameter tensors untouched"
        + (f" (DRIFTED: {drifted[:4]})" if drifted else ""),
    )
    results["coverage"] = (
        len(saturated_seen) >= 2,
        f"exercised {len(saturated_seen)} saturated-window frames "
        f"(i >= {engine.max_frames - 1}) of {n_frames}",
    )

    samples = []
    for _ in range(TIMING_REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.rollout(forward=engine.forward_candidate, **rollout_kwargs)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3 / (n_frames - 1))

    print()
    for index, key in enumerate(
        ["agreement", "per_frame", "decoded", "determinism", "weights", "coverage"], 1
    ):
        ok, description = results[key]
        print(f"  [{index}] {'PASS' if ok else 'FAIL'}  {description}")
    print(f"\n  candidate rollout {statistics.median(samples):7.2f} ms/frame "
          f"(median of {TIMING_REPEATS}, whole-rollout incl. ramp — "
          f"enginetailor.models.oasis.bench owns the metric)")

    all_ok = all(ok for ok, _ in results.values())
    print("=" * 72)
    print("GATE PASS — eligible for acceptance. Record the numbers in RESULT.md."
          if all_ok else "GATE FAIL — not a win. Debug before claiming anything.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
