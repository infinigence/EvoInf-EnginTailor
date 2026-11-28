# Reproduce a fixed target

Start with [the minimal substrate](../SUBSTRATE.md) for the weight-free Mac/CPU
check. Real-model reproduction requires an explicit model revision, hardware,
workload, environment lock and trusted gate. The current model paths and their
dependencies are described in [the model source map](../../enginetailor/models/README.md).

```bash
python -m enginetailor reproduce --help
```

The reproduction launcher manages a configured MLX campaign. It is not a
generic new-model adapter. Prepare and review a target configuration for your
actual machine before using it. Previous machine-specific configurations,
successor plans and results are preserved in the research archive; see
[the archive policy](../ARCHIVE.md).

For a new model/hardware/workload tuple, follow the
[target lifecycle](../TARGET-LIFECYCLE.md) and compile a bounded task against
its reviewed gate. Do not relabel an earlier machine's receipt as a new run.
