"""Keep external-adapter navigation executable without loading external engines."""
from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = (
    "enginetailor/models/qwen35/SGLANG-TP2.md",
)


@pytest.mark.parametrize("relative", DOCS)
def test_adapter_local_navigation_resolves(relative):
    document = ROOT / relative
    targets = re.findall(r"\[[^\]]+\]\(([^)]+)\)", document.read_text())
    assert targets, f"{relative} lacks source navigation"
    for target in targets:
        if "://" not in target:
            assert (document.parent / target.split("#", 1)[0]).is_file(), target


@pytest.mark.parametrize("relative", DOCS)
def test_documented_commands_match_real_entrypoints_and_options(relative):
    """Catch stale module moves or renamed options without running a gate."""
    text = (ROOT / relative).read_text().replace("\\\n", " ")
    commands = re.findall(r"^python -m (enginetailor\.[\w.]+)([^\n]*)", text, re.MULTILINE)
    assert commands, f"{relative} lacks a runnable entrypoint"
    for module, arguments in commands:
        source_path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
        tree = ast.parse(source_path.read_text())
        assert any(isinstance(node, ast.FunctionDef) and node.name == "main"
                   for node in tree.body), module
        literal_strings = {
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        for option in re.findall(r"--[\w-]+", arguments):
            assert option in literal_strings, (module, option)
