#!/usr/bin/env bash
set -euo pipefail
study=$1
candidate=$2
baseline=$3
anchor=$4
kind=$5
qualified_rewrite=${6:-false}
out="$study/$kind-abab"
mkdir -p "$out/raw" "$out/accepted"
export DEXGYM_WM_BREAKDOWN=1
export TORCHINDUCTOR_COMPILE_THREADS=2

mark() { printf '%s %s\n' "$(date -Is)" "$1" >> "$out/status.txt"; }

for group in A1 B1 A2 B2; do
    for attempt in 1 2; do
        selected="$group-$attempt"
        code="$baseline"
        flags=(--wm-cuda-graph)
        if [[ "$kind" == rewrite && "$group" == B* ]]; then
            code="$candidate"
            flags+=(--wm-small-matmul)
        fi
        if [[ "$kind" == bf16 ]]; then
            if [[ "$qualified_rewrite" == true ]]; then
                code="$candidate"
                flags+=(--wm-small-matmul)
            fi
            if [[ "$group" == B* ]]; then
                flags+=(--wm-mlp-bf16)
            else
                flags+=(--no-wm-mlp-bf16)
            fi
        fi
        mark "$selected"
        rc=0
        python3 "$study/guard.py" --log "$out/raw/$selected.gpu.jsonl" \
            --ledger "$out/raw/$selected/training_metrics.jsonl" --wait-seconds 3600 -- \
            bash "$study/run_phase.sh" "$code" "$anchor" "$out/raw/$selected" 22300 "${flags[@]}" \
            > "$out/raw/$selected.log" 2>&1 || rc=$?
        if [[ $rc -eq 0 ]]; then
            ln -s "$out/raw/$selected" "$out/accepted/$group"
            ln -s "$out/raw/$selected.gpu.jsonl" "$out/accepted/$group.gpu.jsonl"
            mark "$selected:complete"
            break
        fi
        mark "$selected:exit=$rc"
        if [[ $rc -ne 75 || $attempt -eq 2 ]] || ! grep -q '"yield_foreign_workload"' "$out/raw/$selected.gpu.jsonl"; then
            exit "$rc"
        fi
    done
done
mark scoring
python3 "$study/score_speed_abab.py" "$out/accepted" "$kind" "$study/legacy_score_abab.py" > "$out/speed_gate.log"
mark passed
