# Reproduce a task

1. Choose a [recipe](../recipes/INDEX.md) and record the conditions that make it
   relevant. Define one falsifiable hypothesis and its stopping rule.
2. Pin the source revision, inputs, hardware, environment, acceptance command
   and budget in the [campaign](TARGET-LIFECYCLE.md) and [task](TASK-CONTRACT.md).
3. Reproduce the baseline before changing source. Keep the oracle independent.
4. Compare real outputs, run the trusted gate and measure the declared workload
   using the [paired protocol](BENCHMARK-METHODOLOGY.md).
5. Preserve the full [local archive](ARCHIVE.md), including failed attempts.
   Extract a recipe only when another task can use the mechanism or failure mode.
