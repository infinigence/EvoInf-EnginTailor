# Gate calibration

A gate is meaningful only when it accepts the faithful baseline and rejects
a deliberately broken candidate on the pinned target. Preserve the oracle,
workload, precision policy, controls and thresholds during source changes.

For the LLM gates, compare per-step top-1 decisions on the same reference
trajectory. The registered 98% threshold permits isolated rounding-induced
argmax changes; free-running token identity confounds those with trajectory
divergence. Bit-exact checks apply only to algebraically identical changes.
Each non-LLM family uses its own output-quality contract.

Record the exact source, hardware, checkpoint revision, environment, faithful
result, negative-control result and timing protocol. Run calibration before
interpreting an optimization's speed. Changing a threshold is an independently
reviewed protocol change, not an optimization.

Historical calibration measurements are retained in the separate
[research archive](ARCHIVE.md). They do not certify the renamed source on a
new machine. The CPU substrate check exercises a full small Llama path and a
corrupted-candidate control; real targets require their registered family gate.
