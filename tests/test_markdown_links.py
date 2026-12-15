"""Behavior of the tracked-Markdown link gate: it survives a fixture tree and
reconciles the repository's own tree."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_markdown_links as links


def test_reports_the_line_of_a_broken_relative_link(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "present.md").write_text("a document\n", encoding="utf-8")
    (tmp_path / "docs" / "good.md").write_text("See [the doc](present.md).\n", encoding="utf-8")
    (tmp_path / "docs" / "bad.md").write_text("See [the doc](missing.md).\n", encoding="utf-8")

    assert links.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "docs/bad.md:1\tmissing.md" in out
    assert "docs/good.md" not in out


def test_repository_markdown_links_reconcile(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    assert links.main([]) == 0
    assert "all resolve" in capsys.readouterr().out
