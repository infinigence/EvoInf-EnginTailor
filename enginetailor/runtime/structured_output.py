"""Structured-output compiler plugins and fail-closed reference validation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from .contracts import RuntimeContractError
from .requests import StructuredOutput


@runtime_checkable
class StructuredOutputConstraint(Protocol):
    """Token-mask state consumed by a native generation loop."""

    @property
    def kind(self) -> str: ...

    def allowed_token_ids(
        self,
        generated_token_ids: Sequence[int],
        decoded_text: str,
    ) -> frozenset[int]: ...

    def can_terminate(
        self,
        generated_token_ids: Sequence[int],
        decoded_text: str,
    ) -> bool: ...

    def validate_complete(self, decoded_text: str) -> None: ...


@runtime_checkable
class StructuredOutputCompiler(Protocol):
    """Model/tokenizer-specific compiler registered by an executable plugin."""

    @property
    def name(self) -> str: ...

    @property
    def kinds(self) -> frozenset[str]: ...

    def compile(
        self,
        specification: StructuredOutput,
        tokenizer: object,
    ) -> StructuredOutputConstraint: ...


_COMPILERS: dict[str, StructuredOutputCompiler] = {}
_KIND_OWNERS: dict[str, str] = {}


def register_structured_output_compiler(
    compiler: StructuredOutputCompiler,
    *,
    replace: bool = False,
) -> None:
    if not isinstance(compiler, StructuredOutputCompiler):
        raise RuntimeContractError(
            "structured-output compiler does not satisfy the public contract"
        )
    if not isinstance(compiler.name, str) or not compiler.name:
        raise RuntimeContractError("structured-output compiler name must be non-empty")
    known = {"json_object", "json_schema", "grammar"}
    if not compiler.kinds or not compiler.kinds <= known:
        raise RuntimeContractError("structured-output compiler kinds are invalid")
    conflicts = {
        kind: _KIND_OWNERS[kind]
        for kind in compiler.kinds
        if kind in _KIND_OWNERS and _KIND_OWNERS[kind] != compiler.name
    }
    if conflicts and not replace:
        raise RuntimeContractError(
            "structured-output kind already has a compiler: "
            + ", ".join(f"{kind}={owner}" for kind, owner in sorted(conflicts.items()))
        )
    previous = _COMPILERS.get(compiler.name)
    if previous is not None:
        for kind in previous.kinds:
            if _KIND_OWNERS.get(kind) == compiler.name:
                _KIND_OWNERS.pop(kind, None)
    for kind, owner in conflicts.items():
        incumbent = _COMPILERS.get(owner)
        if incumbent is not None and incumbent.kinds <= compiler.kinds:
            _COMPILERS.pop(owner, None)
        _KIND_OWNERS.pop(kind, None)
    _COMPILERS[compiler.name] = compiler
    for kind in compiler.kinds:
        _KIND_OWNERS[kind] = compiler.name


def known_structured_output_compilers() -> tuple[str, ...]:
    return tuple(sorted(_COMPILERS))


def compile_structured_output(
    specification: StructuredOutput,
    tokenizer: object,
) -> StructuredOutputConstraint:
    if not isinstance(specification, StructuredOutput):
        raise TypeError("specification must be StructuredOutput")
    owner = _KIND_OWNERS.get(specification.kind)
    if owner is None:
        raise RuntimeContractError(
            f"no structured-output compiler is registered for {specification.kind}"
        )
    constraint = _COMPILERS[owner].compile(specification, tokenizer)
    if not isinstance(constraint, StructuredOutputConstraint):
        raise RuntimeContractError(
            "structured-output compiler returned an invalid constraint"
        )
    if constraint.kind != specification.kind:
        raise RuntimeContractError("structured-output constraint kind drifted")
    return constraint


def validate_structured_output(
    specification: StructuredOutput,
    decoded_text: str,
) -> Any:
    """Reference terminal validator; unsupported schema features fail closed."""
    if not isinstance(specification, StructuredOutput):
        raise TypeError("specification must be StructuredOutput")
    if not isinstance(decoded_text, str):
        raise TypeError("decoded_text must be a string")
    if specification.kind == "grammar":
        raise RuntimeContractError(
            "grammar completion validation requires its registered compiler"
        )
    try:
        value = json.loads(decoded_text)
    except json.JSONDecodeError as exc:
        raise RuntimeContractError("structured output is not valid JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeContractError("structured JSON output must be an object")
    if specification.kind == "json_object":
        return value

    schema = json.loads(specification.definition)
    if "schema" in schema:
        schema = schema["schema"]
    _validate_schema_node(value, schema, path="$")
    return value


def _validate_schema_node(value: Any, schema: Any, *, path: str) -> None:
    if not isinstance(schema, Mapping):
        raise RuntimeContractError("JSON schema nodes must be objects")
    supported = {
        "$schema",
        "title",
        "description",
        "type",
        "enum",
        "required",
        "properties",
        "additionalProperties",
        "items",
    }
    unsupported = set(schema) - supported
    if unsupported:
        raise RuntimeContractError(
            "unsupported JSON schema keywords: " + ", ".join(sorted(unsupported))
        )
    if "enum" in schema and value not in schema["enum"]:
        raise RuntimeContractError(f"structured output {path} is outside enum")
    expected = schema.get("type")
    type_checks = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "number": lambda item: (
            isinstance(item, (int, float)) and not isinstance(item, bool)
        ),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
    }
    if expected is not None:
        checker = type_checks.get(expected)
        if checker is None:
            raise RuntimeContractError(f"unsupported JSON schema type: {expected}")
        if not checker(value):
            raise RuntimeContractError(
                f"structured output {path} does not match type {expected}"
            )
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, Mapping) or not isinstance(required, list):
            raise RuntimeContractError("JSON schema properties/required are invalid")
        missing = [name for name in required if name not in value]
        if missing:
            raise RuntimeContractError(
                f"structured output {path} is missing: " + ", ".join(missing)
            )
        if schema.get("additionalProperties") is False:
            extras = set(value) - set(properties)
            if extras:
                raise RuntimeContractError(
                    f"structured output {path} has extra properties: "
                    + ", ".join(sorted(extras))
                )
        for name, child in properties.items():
            if name in value:
                _validate_schema_node(value[name], child, path=f"{path}.{name}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _validate_schema_node(item, schema["items"], path=f"{path}[{index}]")
