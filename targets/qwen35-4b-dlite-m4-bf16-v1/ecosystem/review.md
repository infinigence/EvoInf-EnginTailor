# Qwen3.5-4B + DLite M4 broad intake review

2026-10-30: read the DLite paper, model card and reference code (draft architecture, 8-row verification,
GDN state transaction), the installed mlx-lm 0.32.0 `qwen3_5` and cache sources, EngineTailor's
`metal-library/` speculation, GDN and projection entries, and the oMLX single-request comparison on this
M4. Coverage is partial, not exhaustive.

Admit installed MLX and mlx-lm for bounded graph, kernel, compile, scheduling and weight-precision trials
on the target and the draft. Admit the SJTU DLite reference as the algorithm the engine ports; its
proposals and verification rule stay as published. Admit EngineTailor's Metal library as one reuse
candidate: d3-lite and Clef cover the same Qwen3.5 GDN, conv and RoPE operators, and the MiniCPM5 DSpark
lane already measured the same 7-proposal / 8-row schedule on this chip, but every kernel was sized for
other widths, causality or weight formats and must be re-gated at Qwen3.5-4B shapes.

Defer oMLX: it serves the same mlx-lm model and measured within 1.5 % of stock MLX on single fresh
requests here; its batching and cache reuse do not apply to this serial fresh-state target. Admission is
permission to try, never evidence of a gain.
