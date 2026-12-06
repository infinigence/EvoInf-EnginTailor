"""Read-only, dependency-free browser and auditor for ``recipes/*.md``.

Run from the repository root with::

    python3 -m enginetailor.recipe_browser

The server binds to loopback by default, reads recipes on startup, and never
offers a write endpoint.  It deliberately has no dependency on torch or a
third-party Markdown parser so knowledge review also works in a small control
plane environment.
"""

from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import subprocess
import threading
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse


REQUIRED_KEYS = (
    "id",
    "op",
    "technique",
    "bottleneck",
    "hardware",
    "regime",
    "verdict",
    "effect",
    "evidence",
    "source",
    "date",
)
VERDICTS = ("WIN", "ANTI", "CONDITIONAL")
BROWSABLE_DIRS = {
    "campaigns",
    "docs",
    "enginetailor",
    "orchestrate",
    "paper",
    "recipes",
    "runs",
    "scripts",
    "tasks",
}
BROWSABLE_FILES = {
    "docs/ARCHITECTURE.md",
    "BACKLOG.md",
    "CAMPAIGNS.md",
    "EXPERIENCE.md",
    "docs/EXPERIMENT.md",
    "docs/PHILOSOPHY.md",
    "README.md",
}
INDEX_ROW = re.compile(
    r"^\|\s*\[([A-Za-z0-9][A-Za-z0-9._-]*)\]\(([^)]+\.md)\)\s*\|"
    r"\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|\s*(.*)\|\s*$"
)
LOCAL_REF = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"((?:runs|docs|campaigns|recipes|tasks)/[A-Za-z0-9_./@+:-]+)"
)


@dataclass
class Issue:
    severity: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "message": self.message}


@dataclass
class Recipe:
    path: Path
    metadata: dict[str, str]
    body: str
    hook: str = ""
    index_line: int | None = None
    issues: list[Issue] = field(default_factory=list)
    change: str = ""
    diff: str = ""
    references: list[dict[str, Any]] = field(default_factory=list)

    @property
    def recipe_id(self) -> str:
        return self.metadata.get("id") or self.path.stem


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_browsable(path: Path, root: Path) -> bool:
    if not _is_within(path, root):
        return False
    relative = path.relative_to(root)
    if not relative.parts or any(part.startswith(".") for part in relative.parts):
        return False
    return relative.parts[0] in BROWSABLE_DIRS or relative.as_posix() in BROWSABLE_FILES


def _parse_frontmatter(path: Path) -> tuple[dict[str, str], str, list[Issue]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    issues: list[Issue] = []
    if not lines or lines[0].strip() != "---":
        return {}, text, [Issue("error", "Missing opening frontmatter marker")]
    try:
        end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == "---")
    except StopIteration:
        return {}, text, [Issue("error", "Missing closing frontmatter marker")]

    metadata: dict[str, str] = {}
    current_key = ""
    for number, line in enumerate(lines[1:end], 2):
        if not line.strip():
            continue
        if ":" not in line:
            # Several established recipes use YAML's indented folded-value
            # style even though the schema remains otherwise flat.  Preserve
            # that prose instead of silently discarding it like a naive
            # key/value reader would.
            if current_key and line[:1].isspace():
                metadata[current_key] = f"{metadata[current_key]} {line.strip()}"
            else:
                issues.append(Issue("error", f"Malformed frontmatter line {number}"))
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if key in metadata:
            issues.append(Issue("error", f"Duplicate frontmatter key: {key}"))
        metadata[key] = value.strip()
        current_key = key
    body = "\n".join(lines[end + 1 :]).strip()
    return metadata, body, issues


def _parse_index(index_path: Path) -> tuple[dict[str, dict[str, Any]], list[Issue]]:
    entries: dict[str, dict[str, Any]] = {}
    issues: list[Issue] = []
    if not index_path.is_file():
        return entries, [Issue("error", "recipes/INDEX.md is missing")]
    for line_number, raw in enumerate(
        index_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        if not raw.startswith("| ["):
            continue
        match = INDEX_ROW.match(raw)
        if not match:
            issues.append(Issue("warning", f"Unparseable index row at line {line_number}"))
            continue
        recipe_id, filename, op, bottleneck, verdict, hook = match.groups()
        if recipe_id in entries:
            issues.append(Issue("error", f"Duplicate index id: {recipe_id}"))
            continue
        entries[recipe_id] = {
            "filename": filename.strip(),
            "op": op.strip(),
            "bottleneck": bottleneck.strip(),
            "verdict": verdict.strip(),
            "hook": hook.strip(),
            "line": line_number,
        }
    return entries, issues


def _git_versions(root: Path, relative: Path, current: str) -> tuple[str, str]:
    """Return a friendly worktree state and a bounded unified diff."""
    try:
        result = subprocess.run(
            ["git", "show", f"HEAD:{relative.as_posix()}"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "", ""
    if result.returncode != 0:
        if "not a git repository" in result.stderr.lower():
            return "", ""
        base = ""
        change = "new"
    else:
        base = result.stdout
        if base == current:
            return "", ""
        change = "modified"
    diff = "".join(
        difflib.unified_diff(
            base.splitlines(keepends=True),
            current.splitlines(keepends=True),
            fromfile=f"HEAD/{relative.as_posix()}",
            tofile=relative.as_posix(),
            n=3,
        )
    )
    return change, diff


def _collect_references(recipe: Recipe, root: Path) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    values = "\n".join(
        (recipe.metadata.get("source", ""), recipe.metadata.get("evidence", ""))
    )
    for match in LOCAL_REF.finditer(values):
        raw = match.group(1).rstrip(".,;:)")
        candidate = (root / raw).resolve()
        if not _is_within(candidate, root):
            continue
        found[raw] = {
            "path": raw,
            "exists": candidate.exists(),
            "url": f"/file?path={quote(raw)}" if candidate.exists() else "",
        }
    return list(found.values())


def build_catalog(root: Path) -> dict[str, Any]:
    """Parse and cross-check every recipe without mutating repository state."""
    root = root.resolve()
    recipes_dir = root / "recipes"
    index, global_issues = _parse_index(recipes_dir / "INDEX.md")
    recipes: list[Recipe] = []
    seen_ids: set[str] = set()

    for path in sorted(recipes_dir.glob("*.md")):
        if path.name in {"INDEX.md", "SCHEMA.md", "PRINCIPLES.md"}:
            continue
        metadata, body, issues = _parse_frontmatter(path)
        recipe = Recipe(path=path, metadata=metadata, body=body, issues=issues)
        recipe_id = recipe.recipe_id
        if recipe_id in seen_ids:
            recipe.issues.append(Issue("error", f"Duplicate recipe id: {recipe_id}"))
        seen_ids.add(recipe_id)

        for key in REQUIRED_KEYS:
            if not metadata.get(key):
                recipe.issues.append(Issue("error", f"Missing required key: {key}"))
        if metadata.get("id") and metadata["id"] != path.stem:
            recipe.issues.append(
                Issue("error", f"id does not match filename stem {path.stem!r}")
            )
        verdict = metadata.get("verdict", "")
        if verdict and verdict not in VERDICTS:
            recipe.issues.append(Issue("error", f"Unknown verdict: {verdict}"))
        if verdict in {"ANTI", "CONDITIONAL"} and not metadata.get("preconditions"):
            recipe.issues.append(
                Issue("warning", f"{verdict} recipe has no preconditions")
            )
        if not body:
            recipe.issues.append(Issue("warning", "Recipe body is empty"))

        entry = index.get(recipe_id)
        if entry is None:
            recipe.issues.append(Issue("error", "Recipe is not listed in INDEX.md"))
        else:
            recipe.hook = entry["hook"]
            recipe.index_line = entry["line"]
            if entry["filename"] != path.name:
                recipe.issues.append(
                    Issue("error", f"Index points to {entry['filename']!r}")
                )
            for key in ("op", "bottleneck", "verdict"):
                if entry[key] != metadata.get(key, ""):
                    recipe.issues.append(
                        Issue(
                            "warning",
                            f"Index {key}={entry[key]!r} differs from frontmatter "
                            f"{metadata.get(key, '')!r}",
                        )
                    )

        relative = path.relative_to(root)
        current = path.read_text(encoding="utf-8", errors="replace")
        recipe.change, recipe.diff = _git_versions(root, relative, current)
        recipe.references = _collect_references(recipe, root)
        recipes.append(recipe)

    for recipe_id, entry in index.items():
        if recipe_id not in seen_ids:
            global_issues.append(
                Issue(
                    "error",
                    f"Stale index entry {recipe_id!r} points to {entry['filename']!r}",
                )
            )

    payload_recipes = []
    counts = {verdict: 0 for verdict in VERDICTS}
    issue_counts = {"error": 0, "warning": 0}
    changed_count = 0
    for recipe in recipes:
        verdict = recipe.metadata.get("verdict", "")
        if verdict in counts:
            counts[verdict] += 1
        if recipe.change:
            changed_count += 1
        for issue in recipe.issues:
            issue_counts[issue.severity] = issue_counts.get(issue.severity, 0) + 1
        relative = recipe.path.relative_to(root).as_posix()
        payload_recipes.append(
            {
                "id": recipe.recipe_id,
                "path": relative,
                "metadata": recipe.metadata,
                "hook": recipe.hook,
                "index_line": recipe.index_line,
                "issues": [issue.as_dict() for issue in recipe.issues],
                "change": recipe.change,
                "diff": recipe.diff,
                "references": recipe.references,
                "body_html": render_markdown(recipe.body, recipe.path, root),
                "search": " ".join(
                    [recipe.recipe_id, recipe.hook, recipe.body]
                    + list(recipe.metadata.values())
                ).lower(),
            }
        )
    for issue in global_issues:
        issue_counts[issue.severity] = issue_counts.get(issue.severity, 0) + 1

    def facet(key: str) -> list[str]:
        return sorted({r["metadata"].get(key, "") for r in payload_recipes} - {""})

    return {
        "root": str(root),
        "recipes": payload_recipes,
        "stats": {
            "total": len(payload_recipes),
            "verdicts": counts,
            "changed": changed_count,
            "issues": issue_counts,
        },
        "facets": {
            "op": facet("op"),
            "bottleneck": facet("bottleneck"),
            "hardware": facet("hardware"),
        },
        "global_issues": [issue.as_dict() for issue in global_issues],
    }


def _relative_link(target: str, source: Path, root: Path) -> tuple[str, bool]:
    if target.startswith(("https://", "http://")):
        return target, True
    if target.startswith("#"):
        return target, True
    path_part, marker, fragment = target.partition("#")
    candidate = (source.parent / path_part).resolve()
    if not _is_browsable(candidate, root) or not candidate.exists():
        return "", False
    relative = candidate.relative_to(root).as_posix()
    url = f"/file?path={quote(relative)}"
    if marker:
        url += f"#{quote(fragment)}"
    return url, True


INLINE = re.compile(r"(`[^`]+`|\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*)")


def _inline_markdown(text: str, source: Path, root: Path) -> str:
    output: list[str] = []
    cursor = 0
    for match in INLINE.finditer(text):
        output.append(html.escape(text[cursor : match.start()]))
        token = match.group(0)
        if token.startswith("`"):
            output.append(f"<code>{html.escape(token[1:-1])}</code>")
        elif token.startswith("["):
            label, target = match.group(2), match.group(3)
            href, valid = _relative_link(target, source, root)
            if valid:
                external = href.startswith(("https://", "http://"))
                attrs = ' target="_blank" rel="noreferrer"' if external else ""
                output.append(
                    f'<a href="{html.escape(href, quote=True)}"{attrs}>'
                    f"{html.escape(label)}</a>"
                )
            else:
                output.append(
                    f'<span class="dead-link" title="Link is outside this repo or missing">'
                    f"{html.escape(label)}</span>"
                )
        else:
            output.append(f"<strong>{html.escape(match.group(4))}</strong>")
        cursor = match.end()
    output.append(html.escape(text[cursor:]))
    return "".join(output)


def render_markdown(markdown: str, source: Path, root: Path) -> str:
    """Render the small Markdown subset used by recipes, escaping all input."""
    output: list[str] = []
    paragraph: list[str] = []
    list_kind = ""
    in_code = False
    code_lines: list[str] = []
    table_rows: list[list[str]] = []

    def flush_paragraph() -> None:
        if paragraph:
            joined = " ".join(line.strip() for line in paragraph)
            output.append(f"<p>{_inline_markdown(joined, source, root)}</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            output.append(f"</{list_kind}>")
            list_kind = ""

    def flush_table() -> None:
        if not table_rows:
            return
        has_header = len(table_rows) > 1 and all(
            re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in table_rows[1]
        )
        output.append('<div class="table-wrap"><table>')
        start = 0
        if has_header:
            output.append("<thead><tr>")
            for cell in table_rows[0]:
                output.append(f"<th>{_inline_markdown(cell, source, root)}</th>")
            output.append("</tr></thead>")
            start = 2
        output.append("<tbody>")
        for row in table_rows[start:]:
            output.append("<tr>")
            for cell in row:
                output.append(f"<td>{_inline_markdown(cell, source, root)}</td>")
            output.append("</tr>")
        output.append("</tbody></table></div>")
        table_rows.clear()

    for line in markdown.splitlines():
        if line.startswith("```"):
            flush_paragraph()
            close_list()
            flush_table()
            if in_code:
                output.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
                code_lines.clear()
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(line)
            continue
        if line.strip().startswith("|") and line.strip().endswith("|"):
            flush_paragraph()
            close_list()
            raw_cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
            table_rows.append([cell.strip().replace(r"\|", "|") for cell in raw_cells])
            continue
        flush_table()
        if not line.strip():
            flush_paragraph()
            close_list()
            continue
        heading = re.match(r"^(#{1,4})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            close_list()
            level = len(heading.group(1))
            title = heading.group(2)
            anchor = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            output.append(
                f'<h{level} id="{html.escape(anchor, quote=True)}">'
                f"{_inline_markdown(title, source, root)}</h{level}>"
            )
            continue
        bullet = re.match(r"^\s*[-*]\s+(.+)$", line)
        numbered = re.match(r"^\s*\d+[.)]\s+(.+)$", line)
        if bullet or numbered:
            flush_paragraph()
            desired = "ul" if bullet else "ol"
            if list_kind != desired:
                close_list()
                output.append(f"<{desired}>")
                list_kind = desired
            value = (bullet or numbered).group(1)
            output.append(f"<li>{_inline_markdown(value, source, root)}</li>")
            continue
        if line.startswith("> "):
            flush_paragraph()
            close_list()
            output.append(
                f"<blockquote>{_inline_markdown(line[2:], source, root)}</blockquote>"
            )
            continue
        close_list()
        paragraph.append(line)
    flush_paragraph()
    close_list()
    flush_table()
    if in_code:
        output.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
    return "\n".join(output)


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def render_app(catalog: dict[str, Any]) -> str:
    data = _json_for_script(catalog)
    return APP_HTML.replace("__CATALOG_JSON__", data)


def _render_file(path: Path, root: Path) -> str:
    relative = path.relative_to(root).as_posix()
    if path.is_dir():
        entries = []
        for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name)):
            if child.name.startswith("."):
                continue
            child_relative = child.relative_to(root).as_posix()
            suffix = "/" if child.is_dir() else ""
            entries.append(
                f'<li><a href="/file?path={quote(child_relative)}">'
                f"{html.escape(child.name + suffix)}</a></li>"
            )
        content = f"<h1>{html.escape(relative)}/</h1><ul>{''.join(entries)}</ul>"
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".md":
            content = render_markdown(text, path, root)
        else:
            content = f"<pre><code>{html.escape(text)}</code></pre>"
    return SOURCE_HTML.replace("__TITLE__", html.escape(relative)).replace(
        "__CONTENT__", content
    )


def make_handler(root: Path, catalog: dict[str, Any]):
    app = render_app(catalog).encode("utf-8")
    recipes = {record["id"]: record for record in catalog["recipes"]}

    class Handler(BaseHTTPRequestHandler):
        server_version = "enginetailor-recipe-browser/1"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(HTTPStatus.OK, app, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/recipes":
                body = json.dumps(catalog, ensure_ascii=False, indent=2).encode("utf-8")
                self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")
                return
            if parsed.path == "/raw":
                recipe_id = parse_qs(parsed.query).get("id", [""])[0]
                record = recipes.get(recipe_id)
                if record is None:
                    self._send(HTTPStatus.NOT_FOUND, b"unknown recipe\n", "text/plain")
                    return
                body = (root / record["path"]).read_bytes()
                self._send(HTTPStatus.OK, body, "text/plain; charset=utf-8")
                return
            if parsed.path == "/file":
                raw_path = parse_qs(parsed.query).get("path", [""])[0]
                candidate = (root / raw_path).resolve()
                if (
                    not raw_path
                    or not _is_browsable(candidate, root)
                    or not candidate.exists()
                ):
                    self._send(HTTPStatus.NOT_FOUND, b"file not found\n", "text/plain")
                    return
                page = _render_file(candidate, root).encode("utf-8")
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
                return
            self._send(HTTPStatus.NOT_FOUND, b"not found\n", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            self._send(HTTPStatus.METHOD_NOT_ALLOWED, b"read-only\n", "text/plain")

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def _repo_root(value: str | None) -> Path:
    if value:
        root = Path(value).resolve()
    else:
        root = Path(__file__).resolve().parents[1]
    if not (root / "recipes").is_dir():
        raise argparse.ArgumentTypeError(f"no recipes/ directory under {root}")
    return root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Browse and audit recipes without changing repository state."
    )
    parser.add_argument("--repo", help="repository root (auto-detected by default)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    parser.add_argument(
        "--check",
        action="store_true",
        help="print audit summary and exit; errors return status 1",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the parsed catalog as JSON and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = _repo_root(args.repo)
    except argparse.ArgumentTypeError as exc:
        print(f"recipe-browser: {exc}")
        return 2
    catalog = build_catalog(root)
    if args.json:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return 0
    if args.check:
        stats = catalog["stats"]
        print(
            f"recipes={stats['total']} changed={stats['changed']} "
            f"errors={stats['issues']['error']} warnings={stats['issues']['warning']}"
        )
        for issue in catalog["global_issues"]:
            print(f"{issue['severity'].upper()}: {issue['message']}")
        for recipe in catalog["recipes"]:
            for issue in recipe["issues"]:
                print(f"{issue['severity'].upper()}: {recipe['id']}: {issue['message']}")
        return 1 if stats["issues"]["error"] else 0

    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(root, catalog))
    except OSError as exc:
        print(f"recipe-browser: cannot listen on {args.host}:{args.port}: {exc}")
        return 2
    host, port = server.server_address[:2]
    display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{display_host}:{port}/"
    print(f"Recipe browser: {url}")
    print("Read-only; press Ctrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.2, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nRecipe browser stopped.")
    finally:
        server.server_close()
    return 0


APP_HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EngineTailor Recipe Review</title>
<style>
:root{--bg:#f4f1ea;--paper:#fffdf8;--ink:#20221f;--muted:#6a6c65;--line:#d8d3c8;--win:#247a4a;--anti:#a43f37;--conditional:#9b6715;--accent:#315b73;--shadow:0 14px 40px rgba(45,42,34,.09)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}button,input,select{font:inherit}a{color:var(--accent)}
.shell{min-height:100vh;display:grid;grid-template-rows:auto 1fr}.top{padding:24px 28px 18px;border-bottom:1px solid var(--line);background:rgba(255,253,248,.92);position:sticky;top:0;z-index:4;backdrop-filter:blur(12px)}
.title-row{display:flex;align-items:flex-end;justify-content:space-between;gap:20px}.eyebrow{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}h1{font:600 30px/1.1 ui-serif,Georgia,serif;margin:3px 0}.root{color:var(--muted);font:12px ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere}
.stats{display:flex;gap:8px;flex-wrap:wrap}.stat{border:1px solid var(--line);border-radius:999px;padding:5px 10px;background:var(--paper);font-size:12px}.stat b{margin-right:4px}.controls{display:grid;grid-template-columns:minmax(240px,2fr) repeat(3,minmax(125px,1fr)) auto auto;gap:9px;margin-top:18px}.controls input,.controls select{width:100%;border:1px solid var(--line);border-radius:8px;background:white;padding:9px 10px;color:var(--ink)}.toggle{white-space:nowrap;border:1px solid var(--line);border-radius:8px;padding:9px 11px;background:white;cursor:pointer}.toggle.active{background:#e8eef0;border-color:#7994a2}
.workspace{display:grid;grid-template-columns:minmax(320px,38%) 1fr;min-height:0}.list-pane{border-right:1px solid var(--line);padding:18px;overflow:auto;height:calc(100vh - 157px)}.result-count{font-size:12px;color:var(--muted);margin:0 3px 10px}.cards{display:grid;gap:9px}.card{width:100%;text-align:left;border:1px solid var(--line);border-radius:10px;background:var(--paper);padding:13px 14px;cursor:pointer;box-shadow:0 2px 8px rgba(45,42,34,.025)}.card:hover,.card.active{border-color:#77909d;box-shadow:0 5px 20px rgba(49,91,115,.11)}.card-id{font-weight:650;overflow-wrap:anywhere}.card-meta{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}.tag{font-size:11px;border-radius:999px;padding:2px 7px;background:#ece9e1;color:#52544f}.verdict-WIN{background:#dcecdf;color:var(--win)}.verdict-ANTI{background:#f1ddda;color:var(--anti)}.verdict-CONDITIONAL{background:#f3e7ce;color:var(--conditional)}.changed{background:#dce9ef;color:#24536c}.issue-tag{background:#f2dddd;color:#96372f}.hook{font-size:13px;color:var(--muted);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.detail-pane{padding:24px 34px 80px;overflow:auto;height:calc(100vh - 157px)}.detail{max-width:980px;margin:auto;background:var(--paper);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);padding:30px 34px}.empty{color:var(--muted);text-align:center;padding-top:20vh}.detail h2{font:600 29px/1.25 ui-serif,Georgia,serif;margin:0;overflow-wrap:anywhere}.detail-head{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.actions{display:flex;gap:8px;flex-shrink:0}.button{display:inline-block;border:1px solid var(--line);border-radius:7px;padding:6px 9px;text-decoration:none;color:var(--ink);background:white;font-size:12px}.lead{font-size:16px;color:#4d514b;border-left:3px solid #78909c;padding-left:14px;margin:18px 0 22px}.section-title{font-size:12px;text-transform:uppercase;letter-spacing:.11em;color:var(--muted);margin:25px 0 9px}.metadata{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:9px;overflow:hidden}.field{background:var(--paper);padding:10px 12px}.field.wide{grid-column:1/-1}.field dt{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}.field dd{margin:3px 0 0;overflow-wrap:anywhere}.issues{display:grid;gap:7px}.issue{border-radius:8px;padding:9px 11px;background:#f6e4df;color:#7e302a}.issue.warning{background:#f6ecd7;color:#76510f}.refs{display:flex;gap:7px;flex-wrap:wrap}.missing-ref{color:var(--anti);border-bottom:1px dotted currentColor}.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin-top:26px}.tab{border:0;background:none;padding:9px 12px;cursor:pointer;color:var(--muted);border-bottom:2px solid transparent}.tab.active{color:var(--ink);border-color:var(--accent)}.panel{display:none;padding-top:17px}.panel.active{display:block}.prose{font:16px/1.7 ui-serif,Georgia,serif}.prose h1,.prose h2,.prose h3,.prose h4{font-family:ui-sans-serif,system-ui,sans-serif;margin:1.6em 0 .5em}.prose h2{font-size:21px}.prose h3{font-size:17px}.prose code{font:13px ui-monospace,SFMono-Regular,monospace;background:#efede7;padding:2px 4px;border-radius:4px}.prose pre,.diff{white-space:pre-wrap;overflow-wrap:anywhere;background:#252723;color:#ecece7;border-radius:9px;padding:15px;font:12px/1.55 ui-monospace,SFMono-Regular,monospace}.prose blockquote{margin:1em 0;padding:8px 14px;border-left:3px solid var(--line);color:var(--muted)}.table-wrap{overflow-x:auto;margin:1em 0}.prose table{width:100%;border-collapse:collapse;font:13px/1.45 ui-sans-serif,system-ui,sans-serif}.prose th,.prose td{text-align:left;vertical-align:top;border:1px solid var(--line);padding:8px 9px}.prose th{background:#eeece5}.dead-link{color:var(--anti);border-bottom:1px dotted currentColor}.global{margin:0 0 12px;padding:10px 12px;border:1px solid #e2b5ac;border-radius:8px;background:#f9e8e3;color:#7e302a}.no-results{padding:35px 10px;text-align:center;color:var(--muted)}
@media(max-width:900px){.top{position:static}.controls{grid-template-columns:1fr 1fr}.controls input{grid-column:1/-1}.workspace{grid-template-columns:1fr}.list-pane,.detail-pane{height:auto}.list-pane{border-right:0;border-bottom:1px solid var(--line);max-height:46vh}.detail-pane{padding:18px}.detail{padding:23px}.metadata{grid-template-columns:1fr}.field.wide{grid-column:auto}.title-row{align-items:flex-start;flex-direction:column}.detail-head{display:block}.actions{margin-top:12px}}
</style>
</head>
<body>
<div class="shell">
  <header class="top">
    <div class="title-row"><div><div class="eyebrow">Transferable knowledge audit</div><h1>Recipe Review</h1><div class="root" id="root"></div></div><div class="stats" id="stats"></div></div>
    <div class="controls">
      <input id="search" type="search" placeholder="搜索 id、机制、硬件、效果…" autofocus>
      <select id="verdict"><option value="">全部 verdict</option><option>WIN</option><option>ANTI</option><option>CONDITIONAL</option></select>
      <select id="op"><option value="">全部 op</option></select>
      <select id="bottleneck"><option value="">全部 bottleneck</option></select>
      <button class="toggle" id="changed">仅看改动</button>
      <button class="toggle" id="issues">仅看问题</button>
    </div>
  </header>
  <main class="workspace"><aside class="list-pane"><div id="global"></div><div class="result-count" id="count"></div><div class="cards" id="cards"></div></aside><section class="detail-pane" id="detail"><div class="empty">选择一条 recipe 开始审查</div></section></main>
</div>
<script id="catalog" type="application/json">__CATALOG_JSON__</script>
<script>
const data=JSON.parse(document.getElementById('catalog').textContent);let selected='';
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function options(id,values){const node=$(id);values.forEach(v=>node.insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`))}
options('op',data.facets.op);options('bottleneck',data.facets.bottleneck);$('root').textContent=data.root;
const s=data.stats;$('stats').innerHTML=`<span class="stat"><b>${s.total}</b> recipes</span><span class="stat"><b>${s.verdicts.WIN}</b> WIN</span><span class="stat"><b>${s.verdicts.ANTI}</b> ANTI</span><span class="stat"><b>${s.verdicts.CONDITIONAL}</b> CONDITIONAL</span><span class="stat"><b>${s.changed}</b> changed</span><span class="stat"><b>${s.issues.error+s.issues.warning}</b> findings</span>`;
$('global').innerHTML=data.global_issues.map(i=>`<div class="global">${esc(i.message)}</div>`).join('');
function filtered(){const q=$('search').value.trim().toLowerCase();return data.recipes.filter(r=>(!q||r.search.includes(q))&&(!$('verdict').value||r.metadata.verdict===$('verdict').value)&&(!$('op').value||r.metadata.op===$('op').value)&&(!$('bottleneck').value||r.metadata.bottleneck===$('bottleneck').value)&&(!$('changed').classList.contains('active')||r.change)&&(!$('issues').classList.contains('active')||r.issues.length))}
function renderList(){const rows=filtered();$('count').textContent=`显示 ${rows.length} / ${data.recipes.length}`;$('cards').innerHTML=rows.length?rows.map(r=>`<button class="card ${r.id===selected?'active':''}" data-id="${esc(r.id)}"><div class="card-id">${esc(r.id)}</div><div class="card-meta"><span class="tag verdict-${esc(r.metadata.verdict)}">${esc(r.metadata.verdict)}</span><span class="tag">${esc(r.metadata.op)}</span>${r.change?`<span class="tag changed">${esc(r.change)}</span>`:''}${r.issues.length?`<span class="tag issue-tag">${r.issues.length} finding${r.issues.length>1?'s':''}</span>`:''}</div><div class="hook">${esc(r.hook||r.metadata.effect)}</div></button>`).join(''):'<div class="no-results">没有匹配的 recipe</div>';$('cards').querySelectorAll('.card').forEach(n=>n.onclick=()=>show(n.dataset.id))}
function field(k,v){if(!v)return '';const wide=['effect','evidence','preconditions','failure-modes','transfer'].includes(k);return `<div class="field ${wide?'wide':''}"><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`}
function show(id){const r=data.recipes.find(x=>x.id===id);if(!r)return;selected=id;location.hash=encodeURIComponent(id);renderList();const metaOrder=['verdict','op','technique','bottleneck','hardware','regime','model-scope','effect','preconditions','failure-modes','evidence','source','date','transfer'];const extras=Object.keys(r.metadata).filter(k=>k!=='id'&&!metaOrder.includes(k));const issueHtml=r.issues.length?`<div class="section-title">Review findings</div><div class="issues">${r.issues.map(i=>`<div class="issue ${esc(i.severity)}"><b>${esc(i.severity.toUpperCase())}</b> · ${esc(i.message)}</div>`).join('')}</div>`:'';const refs=r.references.length?`<div class="section-title">Resolved evidence paths</div><div class="refs">${r.references.map(x=>x.exists?`<a class="button" href="${esc(x.url)}" target="_blank">${esc(x.path)}</a>`:`<span class="missing-ref">missing: ${esc(x.path)}</span>`).join('')}</div>`:'';const diffTab=r.diff?`<button class="tab" data-panel="diff">Current diff</button>`:'';const diffPanel=r.diff?`<div class="panel" id="panel-diff"><pre class="diff">${esc(r.diff)}</pre></div>`:'';$('detail').innerHTML=`<article class="detail"><div class="detail-head"><div><div class="card-meta"><span class="tag verdict-${esc(r.metadata.verdict)}">${esc(r.metadata.verdict)}</span>${r.change?`<span class="tag changed">${esc(r.change)}</span>`:''}</div><h2>${esc(r.id)}</h2></div><div class="actions"><a class="button" href="/raw?id=${encodeURIComponent(r.id)}" target="_blank">Raw Markdown</a></div></div><div class="lead">${esc(r.hook||r.metadata.effect)}</div>${issueHtml}<div class="section-title">Transfer contract</div><dl class="metadata">${metaOrder.concat(extras).map(k=>field(k,r.metadata[k])).join('')}</dl>${refs}<div class="tabs"><button class="tab active" data-panel="body">Mechanism & procedure</button>${diffTab}</div><div class="panel active" id="panel-body"><div class="prose">${r.body_html}</div></div>${diffPanel}</article>`;$('detail').querySelectorAll('.tab').forEach(t=>t.onclick=()=>{$('detail').querySelectorAll('.tab,.panel').forEach(n=>n.classList.remove('active'));t.classList.add('active');$('panel-'+t.dataset.panel).classList.add('active')});$('detail').scrollTop=0}
['search','verdict','op','bottleneck'].forEach(id=>$(id).addEventListener(id==='search'?'input':'change',renderList));['changed','issues'].forEach(id=>$(id).onclick=()=>{$(id).classList.toggle('active');renderList()});
const initial=decodeURIComponent(location.hash.slice(1));if(initial&&data.recipes.some(r=>r.id===initial))show(initial);else renderList();
</script>
</body></html>'''


SOURCE_HTML = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>__TITLE__</title><style>body{max-width:920px;margin:40px auto;padding:0 24px;color:#252620;font:16px/1.7 ui-serif,Georgia,serif}a{color:#315b73}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#252723;color:#ecece7;padding:16px;border-radius:8px;font:13px/1.5 ui-monospace,monospace}code{background:#efede7;padding:2px 4px;border-radius:4px}pre code{background:none;padding:0}h1,h2,h3{font-family:ui-sans-serif,system-ui,sans-serif}blockquote{border-left:3px solid #bbb;padding-left:14px;color:#666}.dead-link{color:#a43f37;border-bottom:1px dotted}</style></head><body><p><a href="/">← Recipe Review</a></p>__CONTENT__</body></html>'''


if __name__ == "__main__":
    raise SystemExit(main())
