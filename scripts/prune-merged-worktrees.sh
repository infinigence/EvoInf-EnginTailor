#!/bin/bash
# prune-merged-worktrees.sh — remove clean worktrees whose branch's work has
# already landed on the integration branch. Dry-run unless --apply is given.
#
# Why: every experiment creates a task worktree; `gh pr merge --delete-branch`
# removes the remote branch but leaves the local worktree (and its devlocal/
# results) behind. On this host that grew to 94 worktrees and pinned the disk
# at ~12 GiB, which makes `git worktree add` hang and voids measurements.
#
# Safety: a worktree is only removed when all of these hold -- (a) it is neither
# the main checkout nor the worktree this script is running from, (b) it is on a
# branch (a detached HEAD is refused: no ref would keep its commits), (c) it
# carries no uncommitted work, including evidence under ignored paths, (d) it is
# not marked .ACTIVE-DO-NOT-PRUNE, (e) git does not report it locked, (f) no
# other local ref (an archive/candidate copy) points at its HEAD, (g) its branch
# has commits of its own and their content has landed on the integration ref,
# and (h) --older-than=N, when given, also passes. Every one of (b)-(h) is a
# veto; none of them substitutes for another. The script never deletes a branch
# or any other ref, so removing a worktree cannot lose landed history.
#
# Round 58 fixed three defects found by running the dry-run on a 28-worktree
# host (round 57, docs/MEASUREMENT-FRICTION.md F4):
#  - (a) was computed with `git rev-parse --show-toplevel`, which inside a
#    worktree returns *that worktree*, not the main checkout.  Run from a
#    worktree, the guard therefore skipped the wrong directory and the real
#    main checkout entered the loop as an ordinary candidate.  It is normally
#    clean with HEAD = main, which is an ancestor of the integration ref, so it
#    would print `WOULD REMOVE`.  `git worktree remove` refuses a main working
#    tree, so --apply could not actually delete it -- what was broken is the
#    answer, not the deletion, which is the worse of the two (F6).
#  - registrations whose directory no longer exists were `continue`d before
#    either counter, so the totals could not be reconciled with
#    `git worktree list` (28 registrations reported as 0 + 24).  They are what
#    `git worktree prune` is for; this script now names them instead.
#  - the skip reason printed `not older than ?d` when --older-than was absent.
#
# Round 96 (#459) replaced the ancestry test (`merge-base --is-ancestor HEAD
# BASE`, which only asks "does this branch lack commits BASE has?") with
# merge_state(): a branch must have commits of its own, and those commits must
# be shown to have landed.  An empty branch is no longer evidence of anything,
# so a freshly created worktree at BASE is refused, and --older-than becomes a
# further restriction instead of an alternative route to deletion.
#
# Round 121 (#537) found that the report behind this round came from a checkout
# 160 commits behind origin/main, still running the pre-#460 ancestry test --
# the exact output shape (`?d`, every squash-merged branch `SKIP`) is the
# round-58 script.  Three consequences, all fixed here:
#  - the running copy is now compared with `$BASE:scripts/prune-merged-worktrees.sh`;
#    a stale copy refuses to answer (exit 2) instead of printing a verdict from
#    outdated criteria.  --allow-stale is for developing this script only.
#  - merge evidence is content-level and can *refute* a message-level match.
#    merge_state() first tries `git cherry` (every commit's patch-id upstream),
#    then looks for a commit on BASE after the divergence at which every path
#    the branch changed has the branch's exact blob.  That is the squash-merge
#    shape, and it survives BASE moving on afterwards.  Commit subjects are
#    still searched, but only to explain a refusal: leftover-fix-2eb877ed2996
#    (round 121) lists its subject in BASE's squash commit while one hunk of
#    docs/CI.md was rewritten before the squash, so its work is NOT on BASE;
#    the old subject-only heuristic would have offered it for deletion.
#  - ignored bytecode under an evidence root is not uncommitted work.  Six
#    finished worktrees were blocked only by `experiments/**/__pycache__/`;
#    .pyc files are regenerated, not evidence.  Real ignored evidence (runs/
#    JSONL, devlocal/, experiment result JSON) still vetoes removal.
# Every SKIP now names every veto that applied; a HEAD that cannot be resolved
# and a failed removal are reported instead of silently changing a counter.
set -u
REPO=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not a git repo"; exit 2; }
BASE=${BASE:-origin/main}
APPLY=0
OLDER_THAN=""
ALLOW_STALE=0
DO_FETCH=1

usage() {
  cat >&2 <<'EOF'
usage: bash scripts/prune-merged-worktrees.sh [--dry-run] [--apply]
                                             [--older-than=N] [--no-fetch]
                                             [--allow-stale]
  --dry-run       print the verdicts without removing anything (default)
  --apply         remove the worktrees the dry run would remove
  --older-than=N  additionally require the worktree directory to be untouched
                  for N days (N is a non-negative integer)
  --no-fetch      use the existing BASE; do not contact origin (offline)
  --allow-stale   run even when this script differs from the copy on BASE
                  (development only; a stale script may use outdated criteria)
EOF
}

for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=1 ;;
    --dry-run) : ;;
    --allow-stale) ALLOW_STALE=1 ;;
    --no-fetch) DO_FETCH=0 ;;
    --older-than=*)
      OLDER_THAN="${arg#--older-than=}"
      case "$OLDER_THAN" in
        ''|*[!0-9]*) echo "--older-than needs a non-negative integer, got '$OLDER_THAN'" >&2; exit 2 ;;
      esac
      ;;
    --older-than)
      echo "use --older-than=N (with the =), not a separate argument" >&2; exit 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      # Round 121: `--older-than-days 0` used to be silently ignored (the case
      # statement had no default), so the caller believed a filter had run.
      echo "unknown argument: $arg" >&2
      usage
      exit 2
      ;;
  esac
done

# Ignored paths that still count as uncommitted work.  `git status --porcelain`
# hides them, so the old dirty test could not see them at all: on the audited
# host one worktree's entire 164 KiB of results sat in devlocal/, and another's
# runs/<slug>/ evidence was ignored by .gitignore's `/runs/*/**` (which re-adds
# only RESULT.md and META.md).  Listing the evidence roots explicitly, rather
# than counting every ignored file, is deliberate: a blanket rule would call
# every __pycache__ uncommitted work and nothing would ever be prunable again.
# Bytecode inside an evidence root is excluded for the same reason -- a .pyc is
# regenerated, not evidence; six finished worktrees were held only by that.
EVIDENCE_PATHS=${EVIDENCE_PATHS:-runs experiments devlocal}

# Generated files: rewritten by `scripts/build_run_index.py` on every run, so a
# branch can never own their bytes after BASE moves on.  Excluding them from the
# content comparison is what lets a squash-merged run be recognised after later
# runs regenerate the same file.  A branch that changed *only* these is refused
# (there is no content to compare), which fails toward keeping the worktree.
GENERATED_PATHS=${GENERATED_PATHS:-runs/INDEX.md}

cd "$REPO" || exit 2
# The fetch only refreshes BASE; it must not turn a local cleanup into a network
# wait.  Round 121 ran this script while GitHub was unreachable and the fetch
# hung indefinitely, so it is bounded (PRUNE_FETCH_TIMEOUT, default 15s) and
# --no-fetch skips it entirely, using the local BASE as it stands.
FETCH_TIMEOUT=${PRUNE_FETCH_TIMEOUT:-15}
case "$FETCH_TIMEOUT" in ''|*[!0-9]*) FETCH_TIMEOUT=15 ;; esac
if [ "$DO_FETCH" = 1 ]; then
  # No subshell: `$!` must be the git process itself, or killing the wrapper
  # leaves the fetch (and its remote helper) running in the background.
  git fetch -q origin main 2>/dev/null &
  fetch_pid=$!
  waited=0
  while kill -0 "$fetch_pid" 2>/dev/null && [ "$waited" -lt "$FETCH_TIMEOUT" ]; do
    sleep 1
    waited=$((waited+1))
  done
  if kill -0 "$fetch_pid" 2>/dev/null; then
    kill -TERM "$fetch_pid" 2>/dev/null
    wait "$fetch_pid" 2>/dev/null
    echo "WARN git fetch origin main did not finish within ${FETCH_TIMEOUT}s; using the existing $BASE" >&2
    echo "WARN (re-run with --no-fetch to skip the fetch, or fetch by hand first)" >&2
  else
    wait "$fetch_pid" 2>/dev/null
  fi
fi

# A stale copy of this script answers with the criteria of its own commit.  That
# is exactly how the round-121 report was produced: the main checkout was 160
# commits behind, its script predated #460, and every squash-merged branch read
# "branch not merged".  Refusing beats a plausible wrong answer (F6).
SELF_SCRIPT=$(cd "$(dirname "$0")" 2>/dev/null && pwd -P)/$(basename "$0")
STALE=0
if [ -f "$SELF_SCRIPT" ] && git cat-file -e "$BASE:scripts/prune-merged-worktrees.sh" 2>/dev/null; then
  if ! git show "$BASE:scripts/prune-merged-worktrees.sh" 2>/dev/null | cmp -s - "$SELF_SCRIPT"; then
    STALE=1
  fi
fi
if [ "$STALE" = 1 ]; then
  echo "WARN $SELF_SCRIPT differs from the copy on $BASE; its merge criteria may be out of date." >&2
  echo "WARN Run the $BASE copy from an updated checkout (git fetch && git checkout main && git pull)." >&2
  if [ "$ALLOW_STALE" = 0 ]; then
    echo "refusing to answer from a stale script (re-run with --allow-stale only while developing it)" >&2
    exit 2
  fi
  echo "WARN --allow-stale given; verdicts below come from this local copy." >&2
fi

# The main worktree is the first entry of `git worktree list`; `show-toplevel`
# is the current worktree, which must also never be removed from under us.
PRIMARY=$(git worktree list --porcelain | sed -n 's/^worktree //p' | head -1)
PRIMARY=$(cd "$PRIMARY" 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null)
SELF=$(git rev-parse --show-toplevel)

# Locked worktrees and any ref that is not the worktree's own branch or its
# remote-tracking copy are protection evidence (archive/candidate copies).  A
# locked worktree is never removed, and neither is one whose HEAD another local
# ref already preserves -- round 121's red-gates-fix-79943ae4f715 is still
# pointed at by refs/heads/fix/r100-a-real-defects.
LOCKED_PATHS=""
CUR_PATH=""
while IFS= read -r line; do
  case "$line" in
    "worktree "*) CUR_PATH="${line#worktree }" ;;
    locked*) LOCKED_PATHS="$LOCKED_PATHS$CUR_PATH"$'\n' ;;
  esac
done < <(git worktree list --porcelain 2>/dev/null)

# Does any changed path of this branch exist on BASE with different bytes at
# every candidate commit?  Return the first commit at which all of them match:
# that is the squash/merge point.  False negatives (kept worktrees) are
# accepted; a false positive would delete unlanded work, so the comparison is
# exact and never reads a commit message.
content_evidence() {
  local head="$1" mb="$2" p c hb cb ok
  local -a paths=()
  while IFS= read -r -d '' p; do
    [ -z "$p" ] && continue
    case " $GENERATED_PATHS " in *" $p "*) continue ;; esac
    paths+=("$p")
  done < <(git diff --name-only -z --no-renames "$mb" "$head" 2>/dev/null)
  [ "${#paths[@]}" -eq 0 ] && return 1
  while IFS= read -r c; do
    [ -z "$c" ] && continue
    ok=1
    for p in "${paths[@]}"; do
      hb=$(git rev-parse -q --verify "$head:$p" 2>/dev/null) || hb=""
      cb=$(git rev-parse -q --verify "$c:$p" 2>/dev/null) || cb=""
      [ "$hb" = "$cb" ] || { ok=0; break; }
    done
    if [ "$ok" = 1 ]; then echo "$c"; return 0; fi
  done < <(git rev-list "$mb..$BASE" -- "${paths[@]}" 2>/dev/null)
  return 1
}

# Every commit subject of the branch appears in a BASE commit that touches one
# of the branch's changed paths.  This is what the squash button writes into the
# squash message, and it is useful *explanation* evidence -- but it can be true
# while the content is not on BASE (a hunk was rewritten before the squash), so
# it never authorises removal.
subject_evidence() {
  local head="$1" mb="$2" subject hits total=0 found=0
  local -a paths=()
  while IFS= read -r -d '' p; do
    [ -n "$p" ] && paths+=("$p")
  done < <(git diff --name-only -z --no-renames "$mb" "$head" 2>/dev/null)
  while IFS= read -r subject; do
    [ -z "$subject" ] && continue
    total=$((total+1))
    if [ "${#paths[@]}" -gt 0 ]; then
      hits=$(git log "$BASE" "^$mb" --format=%H --fixed-strings --grep="$subject" \
               --max-count=1 -- "${paths[@]}" 2>/dev/null)
    else
      hits=$(git log "$BASE" "^$mb" --format=%H --fixed-strings --grep="$subject" \
               --max-count=1 2>/dev/null)
    fi
    [ -n "$hits" ] && found=$((found+1))
  done < <(git log "$BASE..$head" --format=%s 2>/dev/null)
  [ "$total" -gt 0 ] && [ "$total" = "$found" ]
}

# How a branch's own commits can be shown to have landed on BASE: "patch" (every
# commit's patch-id is upstream), "content:<sha>" (the changed-path bytes exist
# at a later BASE commit), "subject" (message only; never authorises), "none".
merge_state() {
  local head="$1" mb="$2" ahead="$3" found
  [ "$ahead" = 0 ] && { echo none; return 0; }
  if ! git cherry "$BASE" "$head" 2>/dev/null | grep -q '^+'; then
    echo patch; return 0
  fi
  [ -n "$mb" ] || { echo none; return 0; }
  if found=$(content_evidence "$head" "$mb"); then
    echo "content:$found"; return 0
  fi
  if subject_evidence "$head" "$mb"; then
    echo subject; return 0
  fi
  echo none
}

# A one-line account of the first tracked or ignored-evidence change, so a SKIP
# says *why* it is dirty instead of just "dirty".
dirty_detail() {
  local path="$1" evidence line
  line=$(git -C "$path" status --porcelain 2>/dev/null | head -1)
  if [ -n "$line" ]; then printf 'changed %s' "${line:3}"; return 0; fi
  for evidence in $EVIDENCE_PATHS; do
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      case "$line" in
        *__pycache__*|*.pyc*) continue ;;
      esac
      printf 'evidence %s' "${line:3}"
      return 0
    done < <(git -C "$path" status --porcelain --ignored=matching -- "$evidence" 2>/dev/null)
  done
  return 0
}

echo "repo=$REPO base=$BASE apply=$APPLY"
echo "primary=$PRIMARY self=$SELF"
echo "script=$SELF_SCRIPT"
removed=0; skipped=0; stale=0; failed=0; total=0
while IFS= read -r path; do
  total=$((total+1))
  if [ ! -d "$path" ]; then
    echo "STALE $path  (registered but the directory is gone; 'git worktree prune' clears it)"
    stale=$((stale+1)); continue
  fi
  top=$(cd "$path" && git rev-parse --show-toplevel 2>/dev/null)
  if [ "$top" = "$PRIMARY" ]; then
    echo "SKIP $path  (main checkout)"; skipped=$((skipped+1)); continue
  fi
  if [ "$top" = "$SELF" ]; then
    echo "SKIP $path  (this script is running from here)"; skipped=$((skipped+1)); continue
  fi
  if [ -z "$top" ]; then
    echo "SKIP $path  (cannot resolve this worktree's git top level; inspect by hand)"
    skipped=$((skipped+1)); continue
  fi
  head=$(git -C "$path" rev-parse HEAD 2>/dev/null)
  if [ -z "$head" ]; then
    echo "SKIP $path  (cannot resolve HEAD; broken registration?)"
    skipped=$((skipped+1)); continue
  fi
  branch=$(git -C "$path" symbolic-ref --quiet --short HEAD 2>/dev/null) || branch=""
  ahead=$(git rev-list --count "$BASE..$head" 2>/dev/null) || ahead=0
  mb=$(git merge-base "$BASE" "$head" 2>/dev/null) || mb=""
  evidence=$(merge_state "$head" "$mb" "$ahead")

  dirty=""
  dirty=$(dirty_detail "$path")
  active=0
  [ -e "$path/.ACTIVE-DO-NOT-PRUNE" ] && active=1
  locked=0
  printf '%s' "$LOCKED_PATHS" | grep -Fqx -- "$path" >/dev/null 2>&1 && locked=1
  protected=""
  if [ -n "$branch" ]; then
    # bash 3.2 mis-parses `case`/`continue` inside a piped `$(...)` assignment,
    # so this uses a plain `if`.
    protected=$(git for-each-ref --points-at "$head" --format='%(refname)' 2>/dev/null |
      while IFS= read -r ref; do
        if [ "$ref" != "refs/heads/$branch" ] && [ "${ref#refs/remotes/}" = "$ref" ]; then
          echo "$ref"; break
        fi
      done)
  fi
  unpushed=$(git rev-list --count "$head" --not --remotes 2>/dev/null) || unpushed=0
  [ -n "$(git for-each-ref --format='%(refname)' refs/remotes 2>/dev/null | head -1)" ] || unpushed=0

  old=1
  if [ -n "$OLDER_THAN" ]; then
    mtime=$(stat -f %m "$path" 2>/dev/null || stat -c %Y "$path" 2>/dev/null || echo 0)
    cutoff=$(( $(date +%s) - OLDER_THAN * 86400 ))
    [ "$mtime" -lt "$cutoff" ] || old=0
  fi

  reason=""
  if [ -z "$branch" ]; then
    reason="detached HEAD (no branch ref holds these commits)"
  fi
  case "$evidence" in
    patch) : ;;
    content:*) : ;;
    subject)
      reason="${reason:+$reason; }squash message matches but the branch content is not on $BASE"
      ;;
    *)
      if [ "$ahead" = 0 ]; then
        reason="${reason:+$reason; }branch has no commits of its own (fresh or never committed), so nothing has merged"
      else
        reason="${reason:+$reason; }branch work not found on $BASE ($ahead commit(s) ahead)"
      fi
      ;;
  esac
  if [ -n "$dirty" ]; then
    reason="${reason:+$reason; }dirty ($dirty)"
  fi
  if [ -n "$protected" ]; then
    reason="${reason:+$reason; }another ref points at this commit ($protected); kept as an archive/candidate copy"
  fi
  [ "$active" = 1 ] && reason="${reason:+$reason; }marked .ACTIVE-DO-NOT-PRUNE"
  [ "$locked" = 1 ] && reason="${reason:+$reason; }locked worktree"
  [ "$old" = 0 ] && reason="${reason:+$reason; }touched within ${OLDER_THAN}d"
  [ "$unpushed" -gt 0 ] && [ "$ahead" -gt 0 ] && [ "$evidence" != patch ] \
    && [ "${evidence%%:*}" != content ] \
    && reason="${reason:+$reason; }no remote copy of $unpushed of its commit(s)"

  if [ -z "$reason" ]; then
    case "$evidence" in
      content:*) label="merged: content at $(printf '%.12s' "${evidence#content:}")" ;;
      *) label="merged: patch-id" ;;
    esac
    if [ "$APPLY" = 1 ]; then
      if git worktree remove --force "$path" 2>/dev/null; then
        echo "REMOVED $path  ($label)"
        removed=$((removed+1))
      else
        echo "FAILED $path  (git worktree remove refused; inspect by hand)"
        failed=$((failed+1))
      fi
    else
      echo "WOULD REMOVE $path  ($label)"
      removed=$((removed+1))
    fi
  else
    echo "SKIP $path  ($reason)"
    skipped=$((skipped+1))
  fi
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
echo "---"
echo "candidates=$removed skipped=$skipped stale=$stale failed=$failed registrations=$total"
[ "$stale" -gt 0 ] && echo "(run 'git worktree prune' to clear the $stale stale registration(s))"
[ "$APPLY" = 1 ] || echo "(dry run; re-run with --apply to remove)"
