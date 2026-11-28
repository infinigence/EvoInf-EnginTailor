import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from enginetailor.recipe_browser import (
    build_catalog,
    make_handler,
    render_app,
    render_markdown,
)


class RecipeBrowserTest(unittest.TestCase):
    def _repo(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        (root / "recipes").mkdir()
        return tmp, root

    def test_catalog_folds_frontmatter_and_flags_index_drift(self):
        tmp, root = self._repo()
        self.addCleanup(tmp.cleanup)
        (root / "recipes" / "INDEX.md").write_text(
            "# index\n\n"
            "| id | op | bottleneck | verdict | hook |\n"
            "|---|---|---|---|---|\n"
            "| [folded](folded.md) | attention.decode | launch-bound | "
            "WIN (method) | readable hook |\n",
            encoding="utf-8",
        )
        (root / "recipes" / "folded.md").write_text(
            """---
id: folded
op: attention.decode
technique: scheduling
bottleneck: launch-bound
hardware: sm_100
regime: decode
verdict: WIN
effect: first line
        second line
evidence: runs/example/RESULT.md
source: runs/example
date: 2026-08-08
---

## Mechanism

Useful body.
""",
            encoding="utf-8",
        )

        catalog = build_catalog(root)

        self.assertEqual(catalog["stats"]["total"], 1)
        self.assertEqual(catalog["stats"]["issues"]["error"], 0)
        recipe = catalog["recipes"][0]
        self.assertEqual(recipe["metadata"]["effect"], "first line second line")
        self.assertTrue(
            any("Index verdict" in issue["message"] for issue in recipe["issues"])
        )
        refs = {item["path"]: item for item in recipe["references"]}
        self.assertIn("runs/example/RESULT.md", refs)
        self.assertFalse(refs["runs/example/RESULT.md"]["exists"])

    def test_catalog_reports_structural_and_stale_index_errors(self):
        tmp, root = self._repo()
        self.addCleanup(tmp.cleanup)
        (root / "recipes" / "INDEX.md").write_text(
            "| [stale](stale.md) | op | bound | WIN | stale |\n",
            encoding="utf-8",
        )
        (root / "recipes" / "broken.md").write_text(
            "---\nid: broken\n---\n",
            encoding="utf-8",
        )

        catalog = build_catalog(root)

        self.assertGreater(catalog["stats"]["issues"]["error"], 1)
        self.assertTrue(
            any(
                "Stale index entry" in issue["message"]
                for issue in catalog["global_issues"]
            )
        )
        self.assertTrue(
            any(
                "not listed" in issue["message"]
                for issue in catalog["recipes"][0]["issues"]
            )
        )

    def test_markdown_renderer_escapes_html_and_rejects_unsafe_links(self):
        tmp, root = self._repo()
        self.addCleanup(tmp.cleanup)
        source = root / "recipes" / "safe.md"

        rendered = render_markdown(
            "## Review\n\n<script>alert(1)</script> "
            "[unsafe](javascript:alert(2)) `code`\n\n"
            "| Field | Value |\n|---|---|\n| verdict | **WIN** |",
            source,
            root,
        )

        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertNotIn("javascript:", rendered)
        self.assertIn("dead-link", rendered)
        self.assertIn("<code>code</code>", rendered)
        self.assertIn("<table>", rendered)
        self.assertIn("<th>Field</th>", rendered)

    def test_app_embeds_catalog_without_script_breakout(self):
        catalog = {
            "root": "</script><script>alert(1)</script>",
            "recipes": [],
            "stats": {
                "total": 0,
                "verdicts": {"WIN": 0, "ANTI": 0, "CONDITIONAL": 0},
                "changed": 0,
                "issues": {"error": 0, "warning": 0},
            },
            "facets": {"op": [], "bottleneck": [], "hardware": []},
            "global_issues": [],
        }

        page = render_app(catalog)
        payload = page.split(
            '<script id="catalog" type="application/json">', 1
        )[1].split("</script>", 1)[0]

        self.assertEqual(json.loads(payload)["root"], catalog["root"])
        self.assertNotIn("</script><script>alert", payload)

    def test_http_surface_is_read_only_and_blocks_private_paths(self):
        tmp, root = self._repo()
        self.addCleanup(tmp.cleanup)
        (root / "recipes" / "INDEX.md").write_text("# empty\n", encoding="utf-8")
        (root / ".git").mkdir()
        (root / ".git" / "config").write_text("secret", encoding="utf-8")
        catalog = build_catalog(root)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root, catalog))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        with urllib.request.urlopen(base + "/", timeout=2) as response:
            self.assertEqual(response.status, 200)
            self.assertIn(b"EngineTailor Recipe Review", response.read())
        with self.assertRaises(urllib.error.HTTPError) as private:
            urllib.request.urlopen(base + "/file?path=.git/config", timeout=2)
        self.assertEqual(private.exception.code, 404)
        request = urllib.request.Request(base + "/", data=b"x", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as post:
            urllib.request.urlopen(request, timeout=2)
        self.assertEqual(post.exception.code, 405)


if __name__ == "__main__":
    unittest.main()
