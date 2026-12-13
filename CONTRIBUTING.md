# Contributing

Open an issue before changing runtime, evaluator, oracle, target, or benchmark
code. State the target, the exact workload, the acceptance rule, and the
commands used for verification.

Start every campaign with `python -m enginetailor campaign start` and let the
durable Manager/Worker control plane own dispatch and verification.

Do not modify a frozen oracle or gate to make a candidate pass. Performance
changes require correctness evidence and end-to-end measurements on the
declared target.

Keep one-off experiment code under `experiments/<slug>/`, outside `main`.
Archive results and reusable lessons as described in [the archive policy](docs/ARCHIVE.md).

Before opening a pull request:

```bash
python -m enginetailor.smoke
python -m pytest -q
```

Do not commit model weights, caches, raw traces, credentials, personal paths,
or private experiment data.

