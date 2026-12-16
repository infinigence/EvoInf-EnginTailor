# MiniCPM5 M4 wavefront transfer review

Issue: https://github.com/qhy991/EngineTailor/issues/148

Prepared environment and source seed are explicitly different from the old October snapshot. This new snapshot records verified installed versions and official release pins; it does not re-label old target qualification. First collect a source-bound baseline and pass the unchanged oracle/control in that environment. Source seed is merged main76703822, not the live unqualified semantic-verification branch.

Admit mlx, mlx-lm and coreml-ane only for bounded archive-only fit/placement/numerics and paired screening. Defer llama.cpp: separate conversion and runtime outside this transfer's causal comparison. Do not install or replace runtime packages. MiniCPM5 is pure causal attention,42layers,H2048,I6144; preserve native KV offsets and full answer/decode semantics. One-layer GO precedes42-program setup. Two real long inputs drive initial screening; all16 outputs and case guards remain. No1K–4K speed or full-model claim follows from nominal context capacity.

Main bench is single-arm diagnostic; prepare an independently reviewed run-local paired wrapper with A/A/admission power before comparative timing. Existing MiniCPM semantic-verification campaign must be fully terminal/quiescent and both device locks free before model work. Root is sole Project writer.

Primary method references: https://arxiv.org/html/2407.05858v2 and https://arxiv.org/html/2501.14794v2. Those are policy references, not imported or reproduced QNN engines.
