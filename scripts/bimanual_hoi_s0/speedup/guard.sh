#!/usr/bin/env bash
# Workstation with the robot: run COMMAND only while the robot platform has been quiet for QUIET seconds (default 600), and freeze it within
# half a second when anything happens there (connect, placement, start, stop all write to the platform's event log). Unfrozen after QUIET
# seconds of silence. Reads the platform's files, never writes. One job at a time (lock), so two tests never share the card.
# usage: guard.sh COMMAND ARGS...
set -uo pipefail
S=$HOME/.local/state/dex-sim2real; QUIET=${QUIET:-600}
quiet_for() { local last=0 t f; for f in "$S/events.jsonl" "$S/pose_runs" "$S/cycle"; do t=$(stat -c %Y "$f" 2>/dev/null || echo 0); [ "$t" -le "$last" ] || last=$t; done; echo $(($(date +%s) - last)); }
exec 9> "${SPEED_LOCK:-$HOME/.cache/dexgym_speedup.lock}"; flock 9
while [ "$(quiet_for)" -lt "$QUIET" ]; do sleep 5; done
setsid nice -n 10 "$@" 9>&- & job=$!
trap 'kill -CONT -- -$job 2>/dev/null; kill -- -$job 2>/dev/null' INT TERM
frozen=0
while kill -0 $job 2>/dev/null; do
  q=$(quiet_for)
  if [ $frozen = 0 ] && [ "$q" -lt "$QUIET" ]; then kill -STOP -- -$job; frozen=1; echo "guard: robot in use, frozen $(date +%T)" >&2
  elif [ $frozen = 1 ] && [ "$q" -ge "$QUIET" ]; then kill -CONT -- -$job; frozen=0; echo "guard: continued $(date +%T)" >&2; fi
  sleep .5 & wait $!
done
wait $job
