#!/usr/bin/env bash
# usage: run_codex_worker.sh <worktree-or-cwd> <brief.md> <label>
# Runs one non-interactive codex worker (gpt-5.6-sol, xhigh, no sandbox) with nohup from the caller.
# Writes $OPS/logs/<label>.log and $OPS/logs/<label>.done (exit code); retries capacity errors three times.
# Set OPS to the session scratchpad; the default below is the last session's and will not exist later.
set -u
OPS="${OPS:-/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad}"
wt="$1"; brief="$2"; label="$3"
mkdir -p "$OPS/logs"
for attempt in 1 2 3; do
  codex exec --model gpt-5.6-sol -c model_reasoning_effort=xhigh \
    --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --cd "$wt" \
    "$(cat "$brief")" > "$OPS/logs/$label.log" 2>&1
  rc=$?
  if [ "$rc" = "0" ]; then echo 0 > "$OPS/logs/$label.done"; exit 0; fi
  if tail -c 6000 "$OPS/logs/$label.log" | grep -qi "at capacity\|rate limit\|overloaded\|stream disconnected"; then
    mv "$OPS/logs/$label.log" "$OPS/logs/$label.attempt$attempt.log"
    printf '\nRESUME NOTE (attempt %s): the previous attempt was interrupted by a capacity or network error; continue from the current uncommitted worktree state, do not restart.\n' "$((attempt+1))" >> "$brief"
    sleep 300
  else
    echo "$rc" > "$OPS/logs/$label.done"; exit "$rc"
  fi
done
echo 1 > "$OPS/logs/$label.done"; exit 1
