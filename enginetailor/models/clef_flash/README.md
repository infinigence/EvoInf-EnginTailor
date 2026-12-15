# Clef-Flash local prediction

This entry runs the pinned `mlx-community/clef-flash-4bit` revision
`b5adbe2c3a95200d4bf04a0727c8ec457157d5e1` on two qualified chips: the Apple M1 Pro
(16 GB, the M1 Pro MLP frontier) and the Apple M4 (Mac mini, 16 GB, the M4 MLP frontier).
It accepts serial text requests and requests with one to four images, with at most
4096 total encoded tokens. Image entries are absolute file paths or
`data:image/...;base64,` URLs. Image tokens count against the limit; videos are refused.
The existing chip qualification covers text. Image support and its corpus do not
extend that qualification without a separate source-bound image receipt.
The backbone keeps its original affine 4-bit group-64 weights. The joint head
and vision tower retain their supplied weights. Inputs over the limit fail
without truncation.

The optimized M1 Pro and M4 frontiers read their shared Metal shaders and
headers from MetalInfer. For a new environment, install the full CLEF stack
from the repository root. It includes the pinned MetalInfer revision:

```bash
python -m pip install -r environments/requirements-clef-mac.txt
```

For an existing CLEF environment, install only
`python -m pip install -r environments/requirements-metalinfer.txt`.
The stock path does not require MetalInfer. Kernel selection, launch geometry
and the GPU/ANE split remain in the chip-specific frontier.

Use MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM 0.7.4 in the campaign's isolated
environment, plus `coremltools==9.0` for the Neural Engine share (see below). Keep one external
checkpoint copy; the loader verifies its files and never downloads missing weights.

Supply a JSON file containing `state`, `questions` and optional `images`, or an `{id, record}`
evaluation row. The command returns complete raw logits, probabilities,
encoded input IDs and the upstream SystemOne serialization.

```bash
python -m enginetailor.models.clef_flash.run --stock --request request.json
python -m enginetailor.models.clef_flash.smoke
```

Model runs must be wrapped by `orchestrate.lock_run` using
`/tmp/enginetailor-metal.lock` and an external campaign deadline timeout.
The manager's `bootstrap/run-bounded.py` supplies that timeout after lock
acquisition. Do not nest the same lock.

## Chip selection

`chip.py` maps the host chip to its frontier, experiment protocol and quality rule:

| Chip (`mlx.core.device_info()["device_name"]`) | Frontier | Protocol and rule key | Campaign |
| --- | --- | --- | --- |
| `Apple M1 Pro` | `m1pro_mlp_frontier.py` | `m1pro` | `campaigns/clef-flash9b-m1pro-mlx-12h-20261010/` |
| `Apple M4` | `m4_mlp_frontier.py` | `m4` | `campaigns/clef-flash9b-m4-ane-20261018/` |

`engine.load` installs the frontier for the chip that MLX reports and raises on any other chip,
naming both qualified chips. `protocol_contract` (campaign, stock commit, data root, bindings,
snapshot default) and `qualify` (accepted flips, loss limits, flip-ratio guard) select the same key
from the CPU brand string without importing MLX; on any other host they use `m1pro`.
`ENGINETAILOR_CLEF_FRONTIER=m1pro_mlp_frontier|m4_mlp_frontier` selects the frontier, protocol and rule together, for tests
and explicit use. `ENGINETAILOR_CLEF_DATA_ROOT` overrides either protocol's data root. Both
protocols use the M1 Pro target's request suite (`targets/clef-flash9b-4bit-m1pro-text-b1-4k/`).
The M4 experiment (dependency lock, environment, snapshot inventory and the stock originals frozen
on the M4) lives in its data root, not in this repository. The campaign deadline is part of the
selected protocol: the M1 Pro keeps its historical `2026-10-11` timestamp and the M4 carries the
owner-set `2026-12-21T00:00:00+00:00` 30-day deadline. A protocol with `DEADLINE = None` keeps the
direct gate path closed with an explicit "no owner-approved campaign deadline" message instead of
borrowing another protocol's date; the trusted HMZ adapter continues to override the deadline from
its bound configuration. Expiry is reported as an overdue blocked result, never as an automatic
extension.

## Frontiers

Both frontiers replace all 32 layers. A GDN call with a mask, a cache, a batch above one or a
length outside 2..4096 runs the stock mixer.

The M1 Pro frontier (C14) (the previous frontier: every Gated DeltaNet mixer, the q/k/v/o projections of
the eight full-attention layers and the GPU share of each MLP on the C14 Metal kernels) with 5632
of each MLP's 12288 intermediate columns on the Apple Neural Engine as one Core ML program per
layer (per-channel int8 weights, 512-token tiles); the two shares are summed on the GPU. The GPU
kernels decode the stored Q4 weights within each call and keep no decoded copy. The ANE weights
(~2.2 GB) live in Core ML. Install guard: 64 MiB of MLX persistent growth.

The M4 frontier ranks each MLP's 12288 neurons by the error their int8 Neural Engine encoding would
add: the 5632 lowest run on the Apple Neural Engine as per-channel int8, the next 1248 on the
Neural Engine as FP16 (one Core ML program per layer, 128-token tiles, one batch prediction per
layer), and the other 5408 on the GPU with the C14 MLP kernels; fused kernels write both shares'
inputs and add the Neural Engine share to the GPU share. The Gated DeltaNet mixers keep the C14
kernels; the GDN and attention projections run as Metal 4 MPP matmul2d GEMMs. The Neural Engine
weights (~3.2 GB) live in Core ML. Install guard: the decoded FP16 GPU share (3.23 GB) plus 64 MiB.
The M4 frontier is measured on the M4 only; the M1 Pro keeps about 2.4 GB of Neural Engine weights
resident, so this design does not fit it.

The default ANE share remains the 56.0% split (5632 int8 + 1248 FP16). The 68.5% split
(7168 + 1248 = 8416/12288) is an **opt-in** candidate selected with `CLEF_ANE_INT8=7168`; #599
measured it median +9.72% on `inventory-064-zh` (T=1873, 1024-2047), 5/5 blocks, A/A floor 3.61%.
It is not the default: the registered gate (`qualify` / `gate.faithful` / `controls` /
`bench.paired`) is NOT RUN (the m4 `DATA_ROOT` is absent), its magnitude lower bound only reaches
the A/A floor, and the 542-request semantic review is unrun. `CLEF_ANE=off` is the GPU-only
rollback; 78.125% (`CLEF_ANE_INT8=8352`) also stays opt-in.

The Neural Engine share needs `coremltools==9.0` in the same environment (it is not in the M1 Pro
campaign's dependency lock). `ane.py` builds the 32 programs at the first `engine.load` (about
80 s on the M1 Pro) and keeps them in `~/.cache/enginetailor/clef-ane`
(`ENGINETAILOR_CLEF_ANE_CACHE`); later loads reuse them. Core ML memory is outside MLX's memory
accounting.

## Quality rule

Owner and user decisions, 2026-10-15/16/17, against the frozen stock outputs of the chip's
campaign and the gate's probes: no decision with a stock top-two margin of at least 2% may change
its top label, except the changes listed in `qualify.ACCEPTED_FLIPS` with their reasons; near-ties
below 2% may change and are all recorded, and no suite may lose more than one correct decision. By
default the qualification runs the at-risk requests (every request with a decision at stock margin
below 8%, 164 of 542) and fails with `full_542_required` when decisions at margins 4-8% move by 90%
of half their margin; `--full` runs all 542. Probability drift is reported:

```bash
python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- \
  python -m enginetailor.models.clef_flash.qualify
```

On the M4 (`qualify.RULES["m4"]`, user decisions 2026-10-18) the rule also accepts
`incidents-04-en` / `severity`, allows typed-test to lose up to 5 correct decisions
(`SUITE_CORRECT_LOSS_LIMITS`), and reports the flip-ratio guard without enforcing it
(`FLIP_RATIO_GUARD_WAIVER`) for the text at-risk scope only. Image at-risk runs
enforce the guard on both chips. None of these text waivers apply on the M1 Pro
(`qualify.RULES["m1pro"]`).

`qualify --images --full` checks the pinned 48-row Decision Index Vision 0.3
subset. Its original images, requests and outputs remain outside Git.
`vision_corpus check` checks those bytes without loading a model. Each chip uses
its own frozen stock-output pin; an override of `ENGINETAILOR_CLEF_VISION_ROOT`
does not change the selected chip or permit another chip's originals.

`reference.py` is a byte-identical copy of the upstream loader under the
accompanying Apache license. `loader.py` selects its original VLM path.
`engine.py` is the bounded candidate construction entry and initially uses
the same stock loader. The stock CLI imports only the protected loader.
CPU smoke and initial prediction do not qualify an optimization. Probability
gates, independent review and paired measurements are separate obligations.
