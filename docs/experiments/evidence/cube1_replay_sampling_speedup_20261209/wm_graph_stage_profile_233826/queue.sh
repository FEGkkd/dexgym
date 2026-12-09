#!/usr/bin/env bash
set -euo pipefail

study=$1
guard=$2
code=$3
anchor=$4
output="$study/profile_output"
export DEXGYM_WM_BREAKDOWN=1
for arm in baseline measured; do
    if [[ -L "$output/$arm" ]]; then
        continue
    fi
    unset DEXGYM_WM_STAGE_WRAPPER
    if [[ $arm == measured ]]; then
        export DEXGYM_WM_STAGE_WRAPPER="$study/profile_graph.py"
    fi
    for attempt in 1 2; do
        leg="$arm-$attempt"
        if [[ -e "$output/$leg.gpu.jsonl" ]]; then
            continue
        fi
        echo "$(date -Is) $leg" >> "$output/status.txt"
        rc=0
        python3 "$guard" --log "$output/$leg.gpu.jsonl" --ledger "$output/$leg/training_metrics.jsonl" \
            --wait-seconds 7200 -- bash "$study/run_phase.sh" "$code" "$anchor" "$output/$leg" \
            22120 --wm-cuda-graph > "$output/$leg.log" 2>&1 || rc=$?
        if [[ $rc -eq 0 ]]; then
            ln -s "$leg" "$output/$arm"
            ln -s "$leg.gpu.jsonl" "$output/$arm.gpu.jsonl"
            echo "$(date -Is) $leg complete" >> "$output/status.txt"
            break
        fi
        echo "$(date -Is) $leg exit=$rc" >> "$output/status.txt"
        if [[ $attempt -eq 2 || $rc -ne 75 ]] || ! grep -q '"yield_foreign_workload"' "$output/$leg.gpu.jsonl"; then
            exit "$rc"
        fi
    done
    test -L "$output/$arm"
done
