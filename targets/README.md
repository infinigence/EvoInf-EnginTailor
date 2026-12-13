# Targets

A target fixes the model, hardware, precision, workload, correctness gate, and
performance acceptance rule. A directory name alone does not establish support.

Choose a [supported target](../README.md#supported-targets) or
[define your own](../README.md#optimize-your-own-target). Keep reusable launch
inputs here. `campaign init` copies the objective into `campaigns/<name>/`;
the manager writes task drafts in that campaign's `tasks/` directory.

Weights are not included. Use an immutable local snapshot and rerun every
hardware-dependent check on the declared host.
