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
    assert links.main(["--include-main"]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_main_links_are_checked_only_against_the_full_tree(tmp_path, capsys):
    guide = tmp_path / "docs/guide.md"
    guide.parent.mkdir()
    guide.write_text(f"[full guide]({links.PUBLIC_MAIN}full%20guide.md#intro)\n")
    args = ["--root", str(tmp_path)]
    assert links.main(args) == 0
    assert links.main([*args, "--include-main"]) == 1
    assert "docs/guide.md:1" in capsys.readouterr().out
    (tmp_path / "full guide.md").touch()
    assert links.main([*args, "--include-main"]) == 0
