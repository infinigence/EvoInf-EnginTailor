# New-Model Bring-Up — Owner Phase-0 Sign-Off Checklist

Complete this compact bundle before authorizing Stage 1 autonomous optimization:

```text
Target ID:          <model>-<hardware>-<workload>-v1
Checkpoint / SHA:   <repo>@<exact revision> (weights hash verified)
Hardware & OS:      <accelerator, memory, driver/CUDA/macOS/Xcode>
Primary Metric:     <name> (direction: lower | higher)
Precision Policy:   <bf16 | fp8 | int8 | same_quant>
```

## Stage 0 — Scoping Evidence
- [ ] Exact resident memory math confirms checkpoint + KV + activations fit with zero swap growth.
- [ ] Adopt-vs-Build audit completed (upstream runtimes & in-tree EngineTailor ops checked).
- [ ] Workload cases frozen with explicit supported & excluded grid (`docs/BENCHMARK-METHODOLOGY.md`), real prompts/media (zlib ≥ 0.20).
- [ ] Unmodified stock **Frozen Golden Capture** archived with SHA-256 manifest.
- [ ] Stock **A/A Twin** measured: median spread = `___%`, max spread = `___%`, swap growth = `0 B`.
- [ ] Coarse cost-class profile + measured `python -m enginetailor.roofline calibrate --backend auto` recorded.
- [ ] External **Peer Anchor** measured on the exact same workload & timing boundary (or explicitly marked `none_available`).

## Stage 0.5 — Protected Acceptance Plane
- [ ] Minimal `enginetailor/models/<family>/` (`model.py`, `family.py`, `gate.py`, `bench.py`) landed on trusted base.
- [ ] Registered in `orchestrate/gate_registry.py` and `orchestrate/guard.py` (`pytest tests/test_module_layout_is_consistent.py` green).
- [ ] **Check 1 (Faithful)**: unmodified minimal engine prints `GATE PASS`.
- [ ] **Check 2 (Negative Control)**: corrupted candidate fails gate (`CONTROL PASS`).
- [ ] **Check 3 (Positive Control)**: known delay injection matches between bench and e2e path.
- [ ] **Check 4 (A/A Calibration)**: full acceptance protocol passes A/A; calibrated `noise_floor_pct` recorded for `campaign advise`.

## Owner Authorization
- [ ] `OBJECTIVE.md` pinned with explicit budget (`max_wall_hours`, `max_tasks`), ROI floor, and constraint policy (e.g. strict bit-exact vs opt-in human review).
- [ ] Ready to run `python -m enginetailor campaign init ...`.
