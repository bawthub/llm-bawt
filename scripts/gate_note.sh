#!/usr/bin/env bash
# TASK-2075: which tests already passed at exactly this commit, from the
# `bawthub-gate PASSED <gate id> [gate|focused]` note `gate-push` publishes.
# Prints `covered=` (either run) and `full=` (the full suite) for $GITHUB_OUTPUT;
# no note, or one that doesn't say which run passed, is neither.
#   scripts/gate_note.sh <commit>
set -uo pipefail
sha=$1 covered=false full=false
if git fetch -q --no-tags --depth=1 origin +refs/notes/bawthub-gate:refs/notes/bawthub-gate 2>/dev/null \
   && note=$(git notes --ref=bawthub-gate show "$sha" 2>/dev/null) \
   && [[ "$note" == "bawthub-gate PASSED "* ]]; then
  case "$note" in
    *" focused") covered=true; ran="only focused tests ran at this SHA (a public release needs the full suite)" ;;
    *" gate") covered=true full=true; ran="the full offline suite already passed at this exact SHA" ;;
    *) ran="the note doesn't say if that run was focused or full" ;;
  esac
  echo "::notice::$sha: $note; $ran" >&2
else
  echo "$sha has no PASSED gate note" >&2
fi
echo "covered=$covered"
echo "full=$full"
