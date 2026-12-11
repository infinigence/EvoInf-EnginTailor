---
id: metal-profiler-enablement-needs-recorded-device-evidence
op: e2e.pipeline
technique: profiling
bottleneck: attribution-gap
hardware: Apple M1 Pro
regime: headless native MLX full-layer diagnostic
verdict: CONDITIONAL
effect: valid captures with Shader Timeline Disabled then Enabled both export zero timed shader rows; enabled run reports selected counter profile unsupported
evidence: docs/research/layer-optimization-20261013/evidence/profiling/profile-owner-recovery-v1.json and profile-shader-timeline-v1.json
source: source-bound profiling receipts retained by the layer-optimization package
date: 2026-10-13
preconditions: current tool starts, installed components initialized, actual recorded settings and selected device inspected, exclusive device ownership
failure-modes: assuming help proves capture readiness, assuming template boolean proves supported collection, treating empty rows as zero work, blind shader-ID join
---
# A recorded setting and nonempty timed data are separate checks

License success and a template inventory do not prove device enumeration or capture readiness. In the retained run, first-launch completion repaired a reproducible device-plugin symbol error. This observation does not isolate the individual component behind the weak-symbol failure.

A task-local template enabled the public Shader Timeline field without changing the installed template. The actual trace confirmed Enabled, but the selected counter profile was unsupported and the timed shader table was empty. That evidence is selection-specific; it does not prove every counter or profiler unavailable on M1 Pro.

Save original failures, actual device/settings, raw local trace, parsed schema and target-only records. A shader registration supplies identity, not timed cost. A repeated numeric shader ID is not a safe unique join key. No source bottleneck, traffic, spill or shader time follows from an empty table.
