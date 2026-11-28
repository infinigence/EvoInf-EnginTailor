# Sources and portability boundaries

Primary references inspected 2026-10-11; verify installed help when using them:

- [Apple Metal tools](https://developer.apple.com/metal/tools/)
- [Xcode Metal debugger](https://developer.apple.com/documentation/xcode/metal-debugger)
- [Interactive command-line tools](https://developer.apple.com/documentation/xcode/debugging-with-interactive-command-line-tools)
- [Investigating GPU issues with AI agents](https://developer.apple.com/documentation/xcode/investigating-gpu-issues-with-ai-agents)
- [GPU counters and counter sample buffers](https://developer.apple.com/documentation/metal/gpu-counters-and-counter-sample-buffers)
- [Apple GPU counter statistics](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)
- [MLX Metal debugger integration](https://ml-explore.github.io/mlx/build/html/dev/metal_debugger.html)

Local command syntax was checked against `gpudebug(1)`, `gpucapture(1)`,
`metalperftrace(1)` and Xcode's `xctrace(1)`. A successful help invocation is a
tool-availability check, not hardware capture/replay validation. Keep deployment
results outside this reusable skill so one machine's failure is not a universal rule.

## NCU and IKET ideas

The user supplied [ncu-report-skill at d1887948](https://github.com/mit-han-lab/ncu-report-skill/tree/d1887948c7d53690cfe6605f59c1329b8a1c6bb5).
Borrow its workflow: collect evidence, read metrics, explain a limiter, propose a
test. Nsight Compute's metrics and execution model are NVIDIA-specific.

The authorized comparison also inspected the private KDA repository's IKET skill at
`src/kda/resources/skills/iket-profiling/SKILL.md`, blob
`8352be901b31578fac431049e9b6c197753fda9c`. No private source is bundled here.
See public [CUTLASS IKET documentation](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/iket_profiling.html).
Borrow the discipline of coarse phase markers, bounded trace buffers, explicit
profiling overhead and timeline inspection. Its CuTe DSL / GPU-architecture APIs
cannot be called from MSL. This skill therefore does not claim a Metal IKET
implementation or fabricate internal shader event timestamps.
