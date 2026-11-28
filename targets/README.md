# Targets

A target fixes the model, hardware, precision, workload, correctness gate, and
performance acceptance rule. A directory name alone does not establish support.

The paper release keeps public target examples for:

- Qwen3-4B on SM100
- Qwen3-0.6B on Apple M-series
- quantization and real-question evaluation

Weights are not included. Use an immutable local snapshot and rerun every
hardware-dependent check on the declared host.
