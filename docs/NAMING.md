# EngineTailor naming

| Surface | Canonical name |
|---|---|
| Project, paper and system | EngineTailor |
| Python package and CLI | `enginetailor` |
| Runtime source directory | `enginetailor/` |
| Environment configuration | `ENGINETAILOR_*` |
| Contracts and artifact kinds | `enginetailor.*` |
| Sessions, locks, caches and generated build names | `enginetailor-*` |

This is a direct namespace migration. Imports, selectors, schemas, registrations,
export closures and the generated base use these names. There are no alternate
project names, import aliases, environment translation layers or old-name CLI
entry points. External installations must rebuild generated native assets and
create fresh plans and qualifications from this source.

```bash
python -m enginetailor smoke
python -m enginetailor substrate
python -m enginetailor campaign init --help
python -m enginetailor campaign start <campaign-name>
python -m enginetailor campaign status --name <campaign-name>
```

```bash
export ENGINETAILOR_MODEL_DIR=/absolute/model/snapshot
python -m enginetailor.models.llama.gate
```

The substrate is the minimal engine and trusted method. A target engine belongs
to one fixed model, hardware and workload. Manager, Worker and Supervisor name
execution roles. “One model, one engine” describes the design principle.

Previous research records are stored outside the public working tree, with
original bytes, hashes and Git source retained. They are not rewritten as new
qualifications. New campaigns write their own evidence to `runs/`; recipes
retain transferable mechanisms. See [the archive policy](ARCHIVE.md).
