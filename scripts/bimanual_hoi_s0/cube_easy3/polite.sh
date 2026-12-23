#!/usr/bin/env bash
# Workstation only: run COMMAND at the lowest priority and freeze it whenever a real-robot session (r3_drive.py) is running.
# usage: polite.sh COMMAND ARGS...
set -uo pipefail
busy() { pgrep -f "r3_bridge/r3_driv[e].py" > /dev/null; }
while busy; do sleep 5; done
setsid nice -n 19 ionice -c 3 "$@" & job=$!
trap 'kill -CONT -- -$job; kill -- -$job' INT TERM
frozen=0
while kill -0 $job 2>/dev/null; do
  if busy; then [ $frozen = 1 ] || { kill -STOP -- -$job; frozen=1; }
  elif [ $frozen = 1 ]; then kill -CONT -- -$job; frozen=0; fi
  sleep 2 & wait $!
done
wait $job
