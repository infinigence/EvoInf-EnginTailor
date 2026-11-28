#!/usr/bin/env bash
# Project the skill library onto both agent-runtime discovery trees.
#
#   scripts/sync-skills.sh           # write the projections
#   scripts/sync-skills.sh --check   # report drift, write nothing, exit 1 if any
#
# Two sources, because the two kinds of skill arrive differently:
#
#   authored  skills/<name>/            -> .claude/skills/ AND .agents/skills/
#   vendored  .agents/skills/<name>/    -> .claude/skills/
#
# Claude Code discovers from .claude/skills and Codex from .agents/skills, and a
# worker worktree is a `git worktree add` of a commit — not an rsync — so BOTH
# trees must stay committed or half the workers see no skills. That makes the
# duplication structural. What is avoidable is having no source of truth: the
# three vendored skills used to be hand-copied into both trees with no canonical
# side, so an edit could land in one and not the other. `.agents/skills` is
# canonical for them (they ship agents/openai.yaml and came from that
# ecosystem); copying them a third time into skills/ would add ~6.2k lines to
# the base projection to say the same thing.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/skills"
CLAUDE="$ROOT/.claude/skills"
AGENTS="$ROOT/.agents/skills"

CHECK=0
[ "${1:-}" = "--check" ] && CHECK=1

[ -d "$SRC" ] || { echo "no $SRC" >&2; exit 1; }

drift=0

# rsync into dest, or report what would change.
project() {  # project <src-dir> <dest-dir> <label>
  local s="$1" d="$2" label="$3"
  if [ "$CHECK" = 1 ]; then
    if ! diff -rq "$s" "$d" >/dev/null 2>&1; then
      echo "DRIFT  $label"
      drift=1
    fi
  else
    mkdir -p "$(dirname "$d")"
    rsync -a --delete "$s/" "$d/"
    echo "synced $label"
  fi
}

# ---- authored: skills/<name> -> both trees
for dir in "$SRC"/*/; do
  [ -f "${dir}SKILL.md" ] || continue
  name="$(basename "$dir")"
  project "$dir" "$CLAUDE/$name" "$name → .claude/skills/$name"
  project "$dir" "$AGENTS/$name" "$name → .agents/skills/$name"
done

# ---- vendored: .agents/skills/<name> -> .claude/skills, for names with no
#      source under skills/. Anything with a source is authored, handled above.
for dir in "$AGENTS"/*/; do
  [ -f "${dir}SKILL.md" ] || continue
  name="$(basename "$dir")"
  [ -d "$SRC/$name" ] && continue
  project "$dir" "$CLAUDE/$name" "$name (vendored) → .claude/skills/$name"
done

# ---- a skill that exists only on the Claude side has no source at all
for dir in "$CLAUDE"/*/; do
  [ -f "${dir}SKILL.md" ] || continue
  name="$(basename "$dir")"
  if [ ! -d "$SRC/$name" ] && [ ! -d "$AGENTS/$name" ]; then
    echo "ORPHAN $name exists only in .claude/skills — add it to skills/ (authored)" \
         "or .agents/skills (vendored) so it has a source" >&2
    drift=1
  fi
done

if [ "$CHECK" = 1 ]; then
  [ "$drift" = 0 ] && echo "skills: both discovery trees match their sources"
  exit "$drift"
fi
exit 0
