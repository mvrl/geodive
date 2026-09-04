#!/usr/bin/env bash
# usage: run_step_retry.sh <worktree> <brief.md> ; retries a step up to 3 times when codex reports model capacity errors
SP=/private/tmp/claude-501/-Users-hamzaiqbal-grad-boundeo-dan/206c846c-d6d3-4da1-8408-37425fa9f81e/scratchpad
wt="$1"; b="$2"; label=$(basename "$b" .md)
for attempt in 1 2 3; do
  $SP/build/run_step_in.sh "$wt" "$b"
  rc=$(cat $SP/build/logs/$label.done)
  if [ "$rc" = "0" ]; then exit 0; fi
  if tail -c 4000 $SP/build/logs/$label.log | grep -q "at capacity"; then
    mv $SP/build/logs/$label.log $SP/build/logs/$label.attempt$attempt.log
    printf '\nRESUME NOTE (attempt %s): the previous attempt was interrupted by a model-capacity error; continue from the uncommitted worktree state, do not restart.\n' "$((attempt+1))" >> "$b"
    sleep 300
  else
    exit 1
  fi
done
exit 1
