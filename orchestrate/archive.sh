#!/usr/bin/env bash
# Archive a WORKER's artifacts into runs/<slug>/ in the main checkout — BEFORE cleanup.
#
#   orchestrate/archive.sh <slug>
#
# AGENTS step 8 removes the worktree; RESULT.md and the working diff die with
# it. That is the experiment's raw data (the paper's dataset: what was tried,
# what the verdict was, at what cost) — so archiving is a precondition of
# cleanup, not an optional extra. Archives whatever exists; records what didn't.
# Only RESULT.md and META.md are committed; the rest of runs/<slug>/ is
# gitignored and stays on this disk (docs/ARCHIVE.md).
set -euo pipefail

SLUG="${1:?usage: archive.sh <slug>}"
[[ "$SLUG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$SLUG" != *..* ]] || {
  echo "invalid slug: $SLUG" >&2
  exit 1
}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"
DEST_ROOT="${ENGINETAILOR_ARCHIVE_ROOT:-$REPO/runs}"
DEST="$DEST_ROOT/$SLUG"
PINNED_BASE="${ENGINETAILOR_ARCHIVE_BASE_COMMIT:-}"
PINNED_HEAD="${ENGINETAILOR_ARCHIVE_CANDIDATE_COMMIT:-}"
EVIDENCE_MAX_BYTES="${ENGINETAILOR_ARCHIVE_EVIDENCE_MAX_BYTES:-134217728}"
EVIDENCE_MAX_FILE_BYTES="${ENGINETAILOR_ARCHIVE_EVIDENCE_MAX_FILE_BYTES:-52428800}"

[ -d "$WT" ] || { echo "no worktree: $WT" >&2; exit 1; }
[ -e "$DEST" ] && { echo "already archived: $DEST (remove it first to re-archive)" >&2; exit 1; }

BRANCH="$(git -C "$WT" rev-parse --abbrev-ref HEAD)"
HEAD_SHA="$(git -C "$WT" rev-parse --verify HEAD^{commit})"
if [ -n "$PINNED_BASE" ] || [ -n "$PINNED_HEAD" ]; then
  [ -n "$PINNED_BASE" ] && [ -n "$PINNED_HEAD" ] || {
    echo "FATAL: archive commit pin is incomplete" >&2
    exit 1
  }
  [ -s "$WT/.task-base" ] || {
    echo "FATAL: pinned archive requires .task-base" >&2
    exit 1
  }
  WORKER_BASE="$(cat "$WT/.task-base")"
  [ "$WORKER_BASE" = "$PINNED_BASE" ] || {
    echo "FATAL: .task-base moved from pinned dispatch base" >&2
    exit 1
  }
  [ "$HEAD_SHA" = "$PINNED_HEAD" ] || {
    echo "FATAL: worker HEAD moved from pinned candidate commit" >&2
    exit 1
  }
  BRANCH_SHA="$(git -C "$WT" rev-parse --verify "refs/heads/task/$SLUG^{commit}")"
  [ "$BRANCH_SHA" = "$PINNED_HEAD" ] || {
    echo "FATAL: task/$SLUG moved from pinned candidate commit" >&2
    exit 1
  }
  BASE_SHA="$PINNED_BASE"
else
  # Backward-compatible only for direct, non-campaign archive.sh use. Campaign
  # merge.py always supplies both trusted pins and refuses legacy state.
  if [ -s "$WT/.task-base" ] && git -C "$WT" cat-file -e "$(cat "$WT/.task-base")^{commit}" 2>/dev/null; then
    BASE_SHA="$(cat "$WT/.task-base")"
  else
    BASE_SHA="$(git -C "$WT" merge-base main HEAD)"
  fi
fi

# Fail before creating a partial archive. Raw traces/tensors above these
# limits belong in external storage with a URI + SHA-256 + byte-size manifest
# in their place.
for value_name in EVIDENCE_MAX_BYTES EVIDENCE_MAX_FILE_BYTES; do
  value="${!value_name}"
  [[ "$value" =~ ^[0-9]+$ ]] || {
    echo "FATAL: $value_name must be an integer" >&2
    exit 1
  }
done

WORKER_EVIDENCE="$WT/runs/$SLUG"
evidence_bytes=0
evidence_roots=()
retention_spec="${ENGINETAILOR_ARCHIVE_RETENTION_SPEC:-}"
if [ -n "$retention_spec" ]; then
  # Controller authority is committed on main and pins every omitted tensor.
  # The helper stages a byte-verified compact copy without touching originals.
  evidence_bytes="$("${PYTHON:-python3}" "$REPO/orchestrate/archive_projection.py" \
    --repo "$REPO" --worktree "$WT" --slug "$SLUG" \
    --base "$PINNED_BASE" --head "$PINNED_HEAD" \
    --spec "$retention_spec" --destination "$DEST" \
    --max-bytes "$EVIDENCE_MAX_BYTES" \
    --max-file-bytes "$EVIDENCE_MAX_FILE_BYTES")"
else
for evidence_root in "$WT/evidence" "$WORKER_EVIDENCE"; do
  [ -d "$evidence_root" ] || continue
  evidence_roots+=("$evidence_root")
  evidence_link="$(find "$evidence_root" -type l -print -quit)"
  [ -z "$evidence_link" ] || {
    echo "FATAL: worker evidence contains a symlink: $evidence_link" >&2
    exit 1
  }
  oversized_file="$({
    find "$evidence_root" -type f -size "+${EVIDENCE_MAX_FILE_BYTES}c" \
      -print -quit
  } 2>/dev/null)"
  [ -z "$oversized_file" ] || {
    echo "FATAL: evidence file exceeds per-file archive limit " \
      "$EVIDENCE_MAX_FILE_BYTES bytes: $oversized_file" >&2
    echo "store it externally and archive a URI/SHA-256/byte-size manifest" >&2
    exit 1
  }
  root_bytes="$("${PYTHON:-python3}" - "$evidence_root" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
print(sum(path.stat().st_size for path in root.rglob("*") if path.is_file()))
PY
)"
  evidence_bytes=$((evidence_bytes + root_bytes))
done
[ "$evidence_bytes" -le "$EVIDENCE_MAX_BYTES" ] || {
  echo "FATAL: worker evidence is $evidence_bytes bytes; aggregate archive limit is $EVIDENCE_MAX_BYTES" >&2
  echo "store large objects externally and archive their manifests" >&2
  exit 1
}
if [ "${#evidence_roots[@]}" -gt 0 ]; then
  "${PYTHON:-python3}" "$REPO/orchestrate/archive_intake.py" --check "${evidence_roots[@]}"
fi
fi

mkdir -p "$DEST"

# 1. the contract, the report, and the cost stamp (archive what exists,
#    note what doesn't)
missing=""
for f in TASK.md RESULT.md .task-started .task-base .task-contract.json; do
  if [ -f "$WT/$f" ]; then cp "$WT/$f" "$DEST/$f"; else missing="$missing $f"; fi
done
if [ -z "$retention_spec" ] && [ -d "$WT/evidence" ]; then
  cp -R "$WT/evidence" "$DEST/evidence"
fi

# Worker measurements live outside the branch at runs/<slug>/. Preserve the
# whole directory under evidence/ so a source merge cannot collide with its
# runtime report, and so cleanup never destroys the raw gate/profile record.
transient_files=0
if [ -z "$retention_spec" ] && [ -d "$WORKER_EVIDENCE" ]; then
  mkdir -p "$DEST/evidence"
  cp -a "$WORKER_EVIDENCE/." "$DEST/evidence/"
fi

# Process ids and Python bytecode describe a dead worker/runtime process, are
# machine-local, and can make a copied archive fail the gitignore tripwire
# below. Omit them from the archive copy while leaving the worker's original
# evidence untouched.
if [ -d "$DEST/evidence" ]; then
  transient_files="$(
    find "$DEST/evidence" -type f \
      \( -name '*.pid' -o -name '*.pyc' -o -name '*.pyo' \) \
      -print | wc -l | tr -d ' '
  )"
  if [ "$transient_files" -gt 0 ]; then
    find "$DEST/evidence" -type f \
      \( -name '*.pid' -o -name '*.pyc' -o -name '*.pyo' \) \
      -exec rm -f -- {} +
    find "$DEST/evidence" -depth -type d -name '__pycache__' -empty \
      -exec rmdir -- {} +
  fi
fi

# Tripwire: a committed archive file that git would IGNORE will be silently
# dropped at commit time — exactly how runs/*/RESULT.md was lost on 2026-07-12.
# Everything else in the archive is meant to be ignored. Fail loud.
case "$DEST" in
  "$REPO"/*)
    for f in "$DEST/RESULT.md" "$DEST/META.md"; do
      if git -C "$REPO" check-ignore -q --no-index "$f"; then
        echo "FATAL: $f is gitignored — fix .gitignore (anchor the pattern)." >&2
        exit 1
      fi
    done
    ;;
esac

# 2. the code: exact pinned commits + full diff vs the dispatch base
git -C "$WT" log --oneline "$BASE_SHA..$HEAD_SHA" > "$DEST/commits.txt" || true
git -C "$WT" diff "$BASE_SHA" "$HEAD_SHA" --stat > "$DEST/diffstat.txt" || true
git -C "$WT" diff "$BASE_SHA" "$HEAD_SHA" > "$DEST/diff.patch" || true
# uncommitted leftovers are part of the record too (a halted worker's WIP)
git -C "$WT" status --short > "$DEST/uncommitted.txt" || true
git -C "$WT" diff HEAD > "$DEST/uncommitted.patch" || true

# 3. metadata
{
  echo "# run: $SLUG"
  echo "- branch:      $BRANCH"
  echo "- base:        $BASE_SHA"
  echo "- head:        $HEAD_SHA"
  echo "- archived-at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "- worktree:    $WT"
  echo "- evidence:    $evidence_bytes bytes copied from worktree runs/$SLUG/"
  echo "- transient:   $transient_files runtime-cache/process-id files omitted from the archive copy"
  if [ -n "$retention_spec" ]; then
    echo "- external:    EXTERNAL-RETENTION.json binds omitted raw evidence; local originals retained, cleanup blocked"
  fi
  [ -n "$missing" ] && echo "- MISSING:    $missing (worker did not produce these)"
  echo
  echo "Files: TASK.md (human contract), .task-contract.json (compiled agent brief),"
  echo "RESULT.md (worker report), evidence/ (raw task evidence, when present), commits.txt,"
  echo "diffstat.txt, diff.patch (branch vs dispatch base), uncommitted.txt and"
  echo "uncommitted.patch (WIP state), and evidence/ (raw worker measurements)."
  echo "Only RESULT.md and this file are committed; the rest stays on the archiving"
  echo "host (docs/ARCHIVE.md)."
} > "$DEST/META.md"

echo "archived -> runs/$SLUG/"
ls -a "$DEST"
echo
echo "next: stage the run, refresh its navigation index, then commit:"
echo "  git add runs/$SLUG"
echo "  python scripts/build_run_index.py"
echo "  git add runs/INDEX.md && git commit"
if [ -n "$retention_spec" ]; then
  echo "local raw evidence originals, task ref and worktree must remain intact: $WT"
  echo "compact archive success does not authorize cleanup; cleanup-task is blocked"
else
  echo "after that it is safe to:"
  echo "  tmux kill-session -t enginetailor-$SLUG"
  echo "  git worktree remove $WT"
fi
