"""Owner-reviewed acceptance-gate capabilities and argument validation.

The capability registry is derived from the per-family manifests under
``enginetailor/models/<family>/family.py`` (see
``enginetailor/models/_manifest.py``); this module owns only the invocation
validation the acceptance plane runs against a registered gate.
"""

from __future__ import annotations

import re

from enginetailor.models import _manifest
from enginetailor.models._manifest import ControlInvocation, GateCapability

__all__ = ["ControlInvocation", "GateCapability", "GATES", "capability", "validate_invocation"]

# Registration is intentionally explicit and owner-reviewed. Bootstrap and
# ablation gates are not optimization acceptance authorities and must never
# become eligible just because their filenames happen to start with ``gate_``.
GATES: dict[str, GateCapability] = _manifest.gates()

_POSITIVE_INT_RE = re.compile(r"[1-9][0-9]*\Z")


def capability(module: str) -> GateCapability:
    try:
        return GATES[module]
    except KeyError as exc:
        raise ValueError(
            f"unregistered acceptance gate {module!r}; owner review is required"
        ) from exc


def validate_invocation(
    module: str,
    argv: list[str],
    *,
    precision: str,
    fp8_baseline_attr: str,
) -> GateCapability:
    """Validate the complete faithful argv against a gate's capability."""
    registered = capability(module)
    if precision not in registered.precisions:
        raise ValueError(
            f"{module} does not support precision={precision!r} as an "
            "acceptance authority"
        )
    if len(argv) < 3 or argv[0] not in ("python", "python3"):
        raise ValueError("gate_command must start with 'python -m' or 'python3 -m'")
    if argv[1:3] != ["-m", module]:
        raise ValueError(
            f"gate_command must directly invoke declared gate_module {module!r}"
        )

    positionals: list[str] = []
    seen_flags: set[str] = set()
    fp8_values: list[str] = []
    value_flags = dict(registered.value_flags)
    for argument in argv[3:]:
        if argument == "--negative-control" or argument.startswith(
            "--negative-control="
        ):
            raise ValueError(
                "gate_command must describe the faithful gate, not "
                "--negative-control"
            )
        if argument.startswith("--"):
            name, separator, value = argument.partition("=")
            if name not in registered.allowed_flags:
                raise ValueError(f"{module} does not register gate flag {name!r}")
            if name == "--fp8-baseline-attr":
                if not separator or not value:
                    raise ValueError("--fp8-baseline-attr requires '=NAME'")
                fp8_values.append(value)
            elif name in value_flags:
                if not separator or value not in value_flags[name]:
                    raise ValueError(
                        f"{name} requires one of {sorted(value_flags[name])} as '=VALUE'"
                    )
            elif separator:
                raise ValueError(f"{name} does not accept a value")
            if name in seen_flags:
                raise ValueError(f"duplicate gate flag {name}")
            seen_flags.add(name)
            continue
        positionals.append(argument)

    if not registered.required_flags <= seen_flags:
        raise ValueError("gate_command lacks required explicit selection flag")
    if len(positionals) > registered.max_shape_positionals:
        if registered.max_shape_positionals == 0:
            raise ValueError(f"{module} does not register positional gate arguments")
        raise ValueError("gate shape must be at most one positive integer")
    if positionals and not _POSITIVE_INT_RE.fullmatch(positionals[0]):
        raise ValueError("gate shape must be at most one positive integer")

    if precision == "fp8":
        if fp8_values != [fp8_baseline_attr]:
            raise ValueError(
                "fp8 gate_command must contain exactly one matching "
                f"--fp8-baseline-attr={fp8_baseline_attr}"
            )
    elif fp8_values:
        raise ValueError("bf16 gate_command must not set --fp8-baseline-attr")
    return registered
