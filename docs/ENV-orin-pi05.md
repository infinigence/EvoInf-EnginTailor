# Env: π₀.₅ / Jetson AGX Orin (sm_87) — install vs paper evidence

## Critical rule

`environments/requirements-lock.txt` currently pins **Torch 2.13**. Orin paper numbers were
produced under **Torch 2.11.0+cu130**. Do **not** treat the global lock as the
historical experiment environment.

Paper-facing fair claim binds to the frozen manifest:

- `runs/pi05-enginetailor-orin-fair-remeasure-beat/evidence/environment.json`
- cell `paper:pi05-orin:fair-phyai-cuda-event`
- index: `paper/ENVIRONMENT-INDEX.md`

## This box (live tip interpreter)

| role | interpreter | torch | notes |
|---|---|---|---|
| EngineTailor tip | `mizar-robo/.venv-gr00t` | 2.11.0+cu130 | Triton 3.6.0; tip env FUSED_A/FUSED_A2 default-ON |
| PhyAI peer | `phyai/.venv` | 2.11.0+cu130 | FlashInfer 0.6.12; whole-step CUDA graph |

Weights: `pi05_libero_base` (hashes in frozen `environment.json`).

## Hardware policy used for fair remasure

- Board: NVIDIA Jetson AGX Orin Developer Kit
- L4T R39.2.0 / Ubuntu 24.04 / driver 595.78
- `nvpmodel` MAXN; `jetson_clocks` **not** locked
- GPU exclusivity via `flock /tmp/enginetailor-sm100-gpu-0.lock`

## Reproduce fair remasure

```bash
# from repo root, with tip + PhyAI interpreters on PATH via the remasure wrapper
bash scratch/remeasure_fair_tip_vs_phyai.sh
python scripts/capture_experiment_env.py \
  --run-dir runs/pi05-enginetailor-orin-fair-remeasure-beat --verify
```

## Capture a new Orin cell

```bash
python scripts/capture_experiment_env.py \
  --run-dir runs/<slug> \
  --cell-id paper:pi05-orin:<cell> \
  --commands-file ... --benchmark-json ... --raw-runs-json ... \
  --overrides ... --freeze
```
