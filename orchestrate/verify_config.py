#!/usr/bin/env python3
"""Resolve and validate a worker's acceptance-gate configuration."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrate.campaign.collect import parse_front_matter
from orchestrate.gate_registry import capability, validate_invocation
from orchestrate.task_contract import verify_compiled_contract


_ATTR_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ENV_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def resolve(worktree: Path) -> dict[str, Any]:
    compiled_path = worktree / ".task-contract.json"
    if compiled_path.is_file():
        contract = verify_compiled_contract(
            worktree / "TASK.md",
            compiled_path,
            repo_root=worktree,
        )
        acceptance = contract["acceptance"]
        config = {
            "mode": str(contract["mode"]),
            "gate_module": str(acceptance["gate_module"]),
            "precision": str(acceptance["precision"]),
            "fp8_baseline_attr": str(acceptance["fp8_baseline_attr"] or ""),
            "argv": acceptance["argv"],
            "environment": acceptance["environment"],
        }
        if "precision_policy" in acceptance:
            config["precision_policy"] = str(acceptance["precision_policy"])
        result_path = worktree / "RESULT.md"
        if result_path.is_file():
            result_values = parse_front_matter(result_path.read_text(errors="replace"))
            for key in ("gate_module", "precision", "fp8_baseline_attr"):
                expected = config[key]
                reported = result_values.get(key, "").strip()
                if reported and reported.lower() != expected.lower():
                    raise ValueError(
                        f"RESULT.md {key}={reported!r} conflicts with "
                        f"dispatch contract {expected!r}"
                    )
        return _validate(worktree, config)

    values: dict[str, str] = {}
    combined = ""
    # TASK supplies target defaults; RESULT may explicitly refine them.
    for filename in ("TASK.md", "RESULT.md"):
        path = worktree / filename
        if path.exists():
            text = path.read_text(errors="replace")
            combined += "\n" + text
            values.update(parse_front_matter(text))

    module = values.get("gate_module", "").strip()
    if not module:
        mentioned = set(
            re.findall(
                r"python(?:3)?\s+-m\s+(enginetailor\.gate(?:_[A-Za-z0-9_]+)?)",
                combined,
            )
        )
        if len(mentioned) > 1:
            raise ValueError(f"ambiguous gate modules in task/report: {sorted(mentioned)}")
        module = next(iter(mentioned), "enginetailor.models.qwen3.gate")

    precision = values.get("precision", "").strip().lower()
    if not precision:
        precision = (
            "fp8"
            if re.search(r"(?:ENGINETAILOR_PREFILL_GEMM=|--dtype\s+)fp8\b", combined)
            else "bf16"
        )
    attr = values.get("fp8_baseline_attr", "").strip()

    return _validate(
        worktree,
        {
            "mode": "legacy",
            "gate_module": module,
            "precision": precision,
            "fp8_baseline_attr": attr,
        },
    )


def _validate(worktree: Path, config: dict[str, Any]) -> dict[str, Any]:
    module = config["gate_module"]
    precision = config["precision"]
    attr = config["fp8_baseline_attr"]
    # Defer to the owner-reviewed gate registry for the per-gate precision class
    # rather than a hardcoded LLM allowlist: non-LLM gates may legitimately
    # run precisions outside {bf16, fp8}. capability() still fails closed for
    # any unregistered module.
    registered = capability(module)
    if precision not in registered.precisions:
        raise ValueError(
            f"invalid precision {precision!r} for gate {module}; "
            f"expected one of {sorted(registered.precisions)}"
        )
    if attr and not _ATTR_RE.fullmatch(attr):
        raise ValueError(f"invalid fp8_baseline_attr {attr!r}")
    if precision == "fp8" and not attr:
        raise ValueError("precision=fp8 requires fp8_baseline_attr for the dual gate")
    declared_policy = config.get("precision_policy")
    if declared_policy is not None and declared_policy != registered.precision_policy:
        raise ValueError("compiled precision_policy conflicts with gate registry")
    if registered.precision_policy == "same_quant":
        if declared_policy != "same_quant":
            raise ValueError("same_quant gate requires a compiled precision_policy")
        if attr:
            raise ValueError(
                f"precision={precision} must leave fp8_baseline_attr blank"
            )

    gate_root = Path(__file__).resolve().parents[1] if registered.trusted_entry else worktree
    module_path = gate_root / (module.replace(".", "/") + ".py")
    if not module_path.is_file():
        raise ValueError(f"gate module does not exist in worktree: {module_path}")
    smoke_module = registered.smoke_module
    if smoke_module != "enginetailor.smoke":
        smoke_path = worktree / (smoke_module.replace(".", "/") + ".py")
        if not smoke_path.is_file():
            raise ValueError(f"smoke module does not exist in worktree: {smoke_path}")
        config["smoke_module"] = smoke_module

    argv = config.get("argv")
    environment = config.get("environment")
    if argv is None:
        argv = ["python", "-m", module]
        environment = {}
        if precision == "fp8":
            environment["ENGINETAILOR_PREFILL_GEMM"] = "fp8"
            argv.append(f"--fp8-baseline-attr={attr}")
        config["argv"] = argv
        config["environment"] = environment

    if (
        not isinstance(argv, list)
        or len(argv) < 3
        or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in argv)
    ):
        raise ValueError("acceptance argv must be a non-empty string list")
    validate_invocation(
        module,
        argv,
        precision=precision,
        fp8_baseline_attr=attr,
    )

    if not isinstance(environment, dict):
        raise ValueError("acceptance environment must be a string mapping")
    for key, value in environment.items():
        if (
            not isinstance(key, str)
            or not _ENV_RE.fullmatch(key)
            or not isinstance(value, str)
            or "\0" in value
        ):
            raise ValueError("acceptance environment must be a valid string mapping")
    return config


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: verify_config.py <worktree>", file=sys.stderr)
        return 2
    try:
        config = resolve(Path(args[0]))
    except ValueError as exc:
        print(f"verify config: FAIL — {exc}", file=sys.stderr)
        return 1
    print(config["gate_module"])
    print(config["precision"])
    print(config["fp8_baseline_attr"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
