"""Launch-time target adapters, never a model runtime abstraction.

An adapter implements validate(target), preflight(target, python, run),
resolve_model(target, python, offline, run), and semantic_runtime(target).
Hardware probes use experiment_target.device_run so broker admission is shared.
Adapters must reject unsupported model/workload/judge combinations explicitly.
"""
