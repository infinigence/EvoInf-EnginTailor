"""Oracle guard — mechanically enforce "never edit the judges".

    python3 orchestrate/guard.py <branch> [--worktree <path>]

The teacher-forced gate compares the graph path against the eager oracle
*inside the worktree* — so a worker that edits the oracle passes its own gate
self-consistently. Prose ("the oracle is sacred") cannot stop that; this does.
The orchestrator runs it (via verify.sh) before trusting any gate re-run.

Three protection levels, matching PHILOSOPHY's infrastructure/task split:

  WHOLE-FILE  the trusted infrastructure — any committed diff vs main fails.
              Patterns may be exact paths or fnmatch globs (e.g. enginetailor/bench_*.py).
  FUNCTION    files workers legitimately edit, whose ORACLE functions are
              frozen (AST-identical to main).
  WARN        model.py / model_qwen35.py changes outside frozen functions.

Fail-closed: git/show/parse errors and missing baseline blobs are violations,
not silent skips. Also fails on UNCOMMITTED edits to protected paths in the
worktree — the gate re-run happens there, so dirty state can fool it.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

# Running as `python orchestrate/guard.py` puts this dir on sys.path[0], so
# `import orchestrate` fails without the repo root (same pattern as verify_config).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrate.change_policy import is_whole_file_protected
from enginetailor.models import _manifest

# A model/oracle module inside a lane package. Anything matching this must be
# registered in MODEL_SPECS so its oracle functions are frozen by the AST check.
_MODEL_MODULE_RE = re.compile(r"enginetailor/models/[^/]+/model[^/]*\.py$")

# Frozen oracle specs are derived from the per-family manifests. A model/oracle
# module inside a lane package that no manifest claims still matches
# ``_MODEL_MODULE_RE`` and is rejected below (fail-closed).
MODEL_SPECS = _manifest.oracle_specs()

OPS_FROZEN = ["reference", "make_inputs"]


def _git(*args, cwd=None):
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False, cwd=cwd
    )


def _show(rev, path):
    r = _git("show", f"{rev}:{path}")
    if r.returncode != 0:
        return None, (r.stderr or r.stdout or f"git show {rev}:{path} failed")
    return r.stdout, None


def _func(tree, qualname):
    """Find a (possibly Class.method) function node; None if absent."""
    scope = tree.body
    parts = qualname.split(".")
    for i, part in enumerate(parts):
        want_class = i < len(parts) - 1
        for node in scope:
            if want_class and isinstance(node, ast.ClassDef) and node.name == part:
                scope = node.body
                break
            if not want_class and isinstance(node, ast.FunctionDef) and node.name == part:
                return node
        else:
            return None
    return None


def _frozen_diffs(base_src, new_src, names, label):
    """Return violations: a frozen function whose AST changed or vanished."""
    try:
        base_t, new_t = ast.parse(base_src), ast.parse(new_src)
    except SyntaxError as e:
        return [f"{label} PARSE ERROR (fail-closed): {e}"]
    bad = []
    expanded = _reachable_local_functions(base_t, names)
    for name in expanded:
        b, n = _func(base_t, name), _func(new_t, name)
        if b is None:
            bad.append(f"{label}::{name} MISSING FROM TRUSTED BASE")
            continue
        if n is None:
            bad.append(f"{label}::{name} DELETED")
        elif ast.dump(b) != ast.dump(n):
            bad.append(f"{label}::{name} CHANGED")
    return bad


def _review_required_diffs(base_src, new_src, label):
    """Flag model edits that can silently change a frozen function's meaning.

    Candidate method bodies are safe to change once frozen functions compare
    AST-identically.  Imports, module/class data, and __init__ are different:
    they can rebind names or state read by an unchanged oracle and therefore
    require owner review before automated verification may proceed.
    """
    try:
        base_t, new_t = ast.parse(base_src), ast.parse(new_src)
    except SyntaxError as exc:
        return [f"{label} PARSE ERROR (fail-closed): {exc}"]

    def ambient(tree):
        values = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.ClassDef):
                class_data = [
                    child for child in node.body
                    if not isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef)
                    )
                ]
                values.append((node.name, [ast.dump(child) for child in class_data]))
            else:
                values.append(ast.dump(node))
        return values

    review = []
    if ambient(base_t) != ambient(new_t):
        review.append(f"{label} module/class bindings changed")
    base_init = {name: node for name, node in _function_map(base_t).items() if name.endswith(".__init__")}
    new_init = {name: node for name, node in _function_map(new_t).items() if name.endswith(".__init__")}
    if {
        name: ast.dump(node) for name, node in base_init.items()
    } != {
        name: ast.dump(node) for name, node in new_init.items()
    }:
        review.append(f"{label} __init__ changed")
    return review


def _function_map(tree):
    funcs = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    funcs[f"{node.name}.{child.name}"] = child
    return funcs


def _reachable_local_functions(tree, roots):
    """Include same-module helpers called by frozen oracle functions."""
    funcs = _function_map(tree)
    pending = [name for name in roots if name in funcs]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        class_name = name.split(".", 1)[0] if "." in name else None
        for call in (n for n in ast.walk(funcs[name]) if isinstance(n, ast.Call)):
            target = None
            if isinstance(call.func, ast.Name) and call.func.id in funcs:
                target = call.func.id
            elif (
                class_name
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in ("self", "cls")
            ):
                candidate = f"{class_name}.{call.func.attr}"
                if candidate in funcs:
                    target = candidate
            if target and target not in seen:
                pending.append(target)
    return sorted(seen)


def _is_whole_file_protected(path: str) -> bool:
    """Compatibility wrapper; the policy source lives in change_policy."""

    return is_whole_file_protected(path)


def _protected_dirty_path(path: str) -> bool:
    if _is_whole_file_protected(path):
        return True
    if path in MODEL_SPECS:
        return True
    if path.startswith("enginetailor/ops/") and path.endswith(".py"):
        return True
    return False


def main():
    branch = sys.argv[1] if len(sys.argv) > 1 else None
    if not branch:
        print("usage: guard.py <branch> [--worktree <path>]", file=sys.stderr)
        sys.exit(2)
    wt = None
    warnings_as_errors = "--warnings-as-errors" in sys.argv
    if "--worktree" in sys.argv:
        idx = sys.argv.index("--worktree")
        if idx + 1 >= len(sys.argv):
            print("guard: FAIL — --worktree requires a path (fail-closed)", file=sys.stderr)
            sys.exit(1)
        wt = sys.argv[idx + 1]

    violations, warns = [], []

    # Compare to the exact dispatch base when spawn.sh recorded one. Using
    # origin/main is unsafe when local main legitimately leads the remote;
    # using today's main can hide the branch's original judge diff.
    base_ref = ""
    if wt:
        base_file = Path(wt) / ".task-base"
        if base_file.exists():
            candidate = base_file.read_text(errors="replace").strip()
            probe = _git("cat-file", "-e", f"{candidate}^{{commit}}")
            if probe.returncode == 0:
                base_ref = candidate
            else:
                violations.append(
                    f"invalid .task-base {candidate!r} (fail-closed)"
                )
    if not base_ref:
        merge_base = _git("merge-base", "main", branch)
        if merge_base.returncode == 0 and merge_base.stdout.strip():
            base_ref = merge_base.stdout.strip()
        else:
            violations.append(
                f"cannot resolve dispatch base for {branch} (fail-closed): "
                f"{(merge_base.stderr or merge_base.stdout).strip()}"
            )
            base_ref = "main"

    diff = _git("diff", "--name-only", f"{base_ref}...{branch}")
    if diff.returncode != 0:
        violations.append(
            f"git diff {base_ref}...{branch} failed (fail-closed): "
            f"{(diff.stderr or diff.stdout).strip()}"
        )
        changed = []
    else:
        changed = [p for p in diff.stdout.split() if p]

    for path in changed:
        if _is_whole_file_protected(path):
            base_src, base_err = _show(base_ref, path)
            if base_src is None:
                violations.append(
                    f"{path} is NEW protected infrastructure; land and review it "
                    f"on main before dispatch ({base_err.strip()[:160]})"
                )
                continue
            violations.append(f"{path} (protected infrastructure) modified")
            continue
        if (
            _MODEL_MODULE_RE.match(path)
            and path not in MODEL_SPECS
        ):
            violations.append(
                f"{path} is an unregistered model/oracle module; owner must add a MODEL_SPECS entry"
            )
            continue
        if path in MODEL_SPECS or (path.startswith("enginetailor/ops/") and path.endswith(".py")):
            base_src, base_err = _show(base_ref, path)
            new_src, new_err = _show(branch, path)
            if base_src is None and new_src is not None:
                violations.append(
                    f"{path} is NEW oracle/op infrastructure; land and review it "
                    "on main before dispatch"
                )
                continue
            if base_src is None:
                violations.append(
                    f"{path}: cannot read {base_ref}:{path} (fail-closed): {base_err}"
                )
                continue
            if new_src is None:
                violations.append(
                    f"{path}: cannot read {branch}:{path} (fail-closed): {new_err}"
                )
                continue
            names = MODEL_SPECS.get(path, OPS_FROZEN)
            violations += _frozen_diffs(base_src, new_src, names, path)
            if path in MODEL_SPECS:
                warns.extend(_review_required_diffs(base_src, new_src, path))

    if wt:
        dirty = _git("-C", wt, "status", "--short")
        if dirty.returncode != 0:
            violations.append(
                f"git status in worktree failed (fail-closed): "
                f"{(dirty.stderr or dirty.stdout).strip()}"
            )
        else:
            for line in dirty.stdout.splitlines():
                path = line[3:].strip().split(" -> ")[-1]
                if _protected_dirty_path(path):
                    violations.append(
                        f"UNCOMMITTED edit to protected path in worktree: {path}"
                    )

    for w in warns:
        print(f"  WARN  {w}")
    if warnings_as_errors:
        violations.extend(f"REVIEW REQUIRED: {w}" for w in warns)
    if violations:
        for v in violations:
            print(f"  GUARD VIOLATION  {v}")
        print(
            "guard: FAIL — the branch touches the judges/oracle. Auto-reject: "
            "a gate re-run in this worktree proves nothing."
        )
        sys.exit(1)
    print("guard: PASS — judges and oracle untouched by this branch.")
    sys.exit(0)


if __name__ == "__main__":
    main()
