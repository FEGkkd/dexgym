#!/usr/bin/env bash
# Retain qualified legs only. A resource interruption restarts that same leg from r10.
set -euo pipefail
work=$1
code=$2
anchor=$3
phase_script=$4
phase=preflight
trap 'status=$?; printf "%s %s %s\n" "$(date -Is)" "$phase" "$status" >> "$work/status.log"' EXIT
mark() { phase=$1; printf '%s %s\n' "$(date -Is)" "$phase" >> "$work/status.log"; }
export DEXGYM_WM_BREAKDOWN=1
mkdir -p "$work/raw" "$work/accepted"
for name in A1 B1 A2 B2; do
    for try in 1 2; do
        trial="$name-$try"
        out="$work/raw/$trial"
        note="$work/raw/$trial.gpu.jsonl"
        mark "$trial"
        flag=--no-wm-cuda-graph
        if [[ "$name" == B* ]]; then flag=--wm-cuda-graph; fi
        rc=0
        python3 "$work/guard.py" --log "$note" --ledger "$out/training_metrics.jsonl" --wait-seconds 7200 -- \
            bash "$phase_script" "$code" "$anchor" "$out" 22300 "$flag" > "$work/raw/$trial.log" 2>&1 || rc=$?
        if [ "$rc" -eq 0 ]; then
            nice -n 12 python3 "$work/verify_leg.py" "$work" "$work/raw" "$trial" > "$work/raw/$trial.audit.json" || rc=$?
        elif ! grep -Eq 'yield_foreign_workload' "$note"; then
            mark "$trial:guard_stopped"
            exit "$rc"
        fi
        if [ "$rc" -eq 0 ]; then
            ln -s "$out" "$work/accepted/$name"
            ln -s "$note" "$work/accepted/$name.gpu.jsonl"
            mark "$trial:accepted"
            break
        fi
        mark "$trial:ineligible"
        if [ "$rc" -ne 75 ] || [ "$try" -eq 2 ]; then exit "$rc"; fi
    done
done
mark scoring
nice -n 12 python3 "$work/score_abab.py" "$work/accepted"
mark step1_all_gates_pass
