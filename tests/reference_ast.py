"""Stable AST digests for reference and runtime layout tests.

Ignore empty type parameters added in Python 3.12. Each test owns its
frozen digests and any model-specific transformations before hashing.
"""

import ast
import hashlib
import json
from pathlib import Path

from orchestrate.guard import _func


def _canonical(node):
    if isinstance(node, ast.AST):
        return [
            type(node).__name__,
            [
                (name, _canonical(value))
                for name, value in ast.iter_fields(node)
                if not (name == "type_params" and not value)
            ],
        ]
    if isinstance(node, list):
        return [_canonical(value) for value in node]
    if node is Ellipsis:
        return {"literal": "Ellipsis"}
    if isinstance(node, bytes):
        return {"bytes": node.hex()}
    return node


def ast_digest(node):
    return hashlib.sha256(
        json.dumps(_canonical(node), sort_keys=True).encode()
    ).hexdigest()


def assert_reference_digests(expected_by_file):
    root = Path(__file__).resolve().parents[1]
    for relative, functions in expected_by_file.items():
        tree = ast.parse((root / relative).read_text())
        for name, expected in functions.items():
            node = _func(tree, name)
            assert node is not None, (relative, name)
            assert ast_digest(node) == expected, (relative, name)
