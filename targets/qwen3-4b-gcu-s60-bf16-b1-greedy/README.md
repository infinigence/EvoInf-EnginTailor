# Qwen3-8B BF16 / Enflame L600 / b1 greedy

L1-L3 skeleton target for the GCU bring-up. Nothing here is hardware-qualified.
The directory name is a historical recipe id; the actual model is Qwen3-8B at
`/home/pretrained_models/Qwen3-8B/` and the device is Enflame L600.

Files:

- `target-spec.json` — identity, scope, commands, delivery; gate/bench point at `enginetailor.models.gcu`.
- `experiment.json` — campaign config; `accelerator.kind=gcu`, `adapter=gcu`.
- `OBJECTIVE.md` — correctness gate, benchmark board, GCU-specific checks.
- `questions.json` — minimal original question corpus.
- `requirements.lock` — pinned torch/torch_gcu versions.
- `ecosystem/intake.json` — ecosystem candidates; versions PENDING.

The acceptance gate lives in the `enginetailor/models/gcu/` family. It compares
CPU eager forward (oracle) against `device='gcu'` (candidate) over the same
local snapshot, and includes an int64 precision probe that reports
`KNOWN-LIMITATION` (torch_gcu has no int64 support: `int64(2**40+1)` returns
`1`). That probe is diagnostic only and does not block qualification, because
Qwen3-8B token ids and positions stay within int32 range. The qualification
authority is the teacher-forced top-1 stage (bar 0.98).

To verify locally without a GCU, run `GCU-上游PR验证清单.md` K1-K4 and E1-E5.
To qualify on hardware, run gate/bench per `GCU适配验证清单.md` group E and
sign the receipt in E5.
