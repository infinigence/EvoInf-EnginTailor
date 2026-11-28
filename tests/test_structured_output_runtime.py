from __future__ import annotations

import json

import pytest

from enginetailor.runtime import (
    RuntimeContractError,
    StructuredOutput,
    compile_structured_output,
    known_structured_output_compilers,
    register_structured_output_compiler,
    validate_structured_output,
)


class _Constraint:
    kind = "grammar"

    def allowed_token_ids(self, generated_token_ids, decoded_text):
        assert isinstance(generated_token_ids, tuple)
        assert isinstance(decoded_text, str)
        return frozenset({1, 2})

    def can_terminate(self, generated_token_ids, decoded_text):
        return decoded_text == "ok"

    def validate_complete(self, decoded_text):
        if decoded_text != "ok":
            raise RuntimeContractError("grammar output is incomplete")


class _Compiler:
    name = "test-grammar-compiler"
    kinds = frozenset({"grammar"})

    def compile(self, specification, tokenizer):
        assert specification.kind == "grammar"
        assert tokenizer == "tokenizer"
        return _Constraint()


def test_structured_output_compiler_registry_is_explicit_and_fail_closed() -> None:
    specification = StructuredOutput("grammar", "root ::= 'ok'")
    with pytest.raises(RuntimeContractError, match="no structured-output compiler"):
        compile_structured_output(specification, "tokenizer")

    register_structured_output_compiler(_Compiler())
    assert "test-grammar-compiler" in known_structured_output_compilers()
    constraint = compile_structured_output(specification, "tokenizer")
    assert constraint.allowed_token_ids((), "") == frozenset({1, 2})
    assert constraint.can_terminate((1,), "ok")
    constraint.validate_complete("ok")

    class ConflictingCompiler(_Compiler):
        name = "conflicting-grammar-compiler"

    with pytest.raises(RuntimeContractError, match="already has a compiler"):
        register_structured_output_compiler(ConflictingCompiler())


def test_reference_json_object_and_schema_validation() -> None:
    object_spec = StructuredOutput("json_object", "{}")
    assert validate_structured_output(object_spec, '{"answer":42}') == {"answer": 42}
    with pytest.raises(RuntimeContractError, match="must be an object"):
        validate_structured_output(object_spec, "[1,2]")

    schema = {
        "type": "object",
        "required": ["answer"],
        "properties": {
            "answer": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": False,
    }
    specification = StructuredOutput("json_schema", json.dumps(schema))
    valid = '{"answer":42,"tags":["a","b"]}'
    assert validate_structured_output(specification, valid)["answer"] == 42
    with pytest.raises(RuntimeContractError, match="missing"):
        validate_structured_output(specification, '{"tags":[]}')
    with pytest.raises(RuntimeContractError, match="extra properties"):
        validate_structured_output(specification, '{"answer":42,"extra":true}')
    with pytest.raises(RuntimeContractError, match="type integer"):
        validate_structured_output(specification, '{"answer":"42"}')


def test_reference_validator_rejects_unimplemented_semantics() -> None:
    unsupported_schema = StructuredOutput(
        "json_schema",
        '{"type":"object","oneOf":[]}',
    )
    with pytest.raises(RuntimeContractError, match="unsupported JSON schema"):
        validate_structured_output(unsupported_schema, "{}")
    with pytest.raises(RuntimeContractError, match="registered compiler"):
        validate_structured_output(StructuredOutput("grammar", "root"), "ok")
