#!/usr/bin/env bash
set -euo pipefail
short=$1
study=$2
candidate=$3
baseline=$4
origin=$5
a_run=$6
out="$study/training_1000_rewrite"
mkdir -p "$out/paired_h8"
qualify="$(dirname "$(dirname "$origin")")/inputs_002030_002401/rsi_qualification.json"
mark() { printf '%s %s\n' "$(date -Is)" "$1" >> "$out/status.txt"; }

mark waiting_for_A_24000
while [[ ! -s "$short/boundary_exit.txt" ]]; do sleep 4; done
grep -qx 'boundary_exit=0' "$short/boundary_exit.txt"
python3 - "$a_run" <<'PY'
from pathlib import Path
import json
import sys
run = Path(sys.argv[1])
assert any(json.loads(line)["iteration"] == 24000
           for line in (run / "training_metrics.jsonl").open())
PY
until [[ -s "$a_run/checkpoint_24000.actor.pt" && -s "$a_run/checkpoint_24000.replay.pt.zst" ]]; do sleep 4; done
ln -s "$a_run" "$out/A"

mark train_B_23000_to_24000
for attempt in 1 2 3; do
    rc=0
    resource="$out/B.train.$attempt.gpu.jsonl"
    python3 "$study/guard.py" --log "$resource" --ledger "$out/B/training_metrics.jsonl" --wait-seconds 10800 -- \
        bash "$short/run_short_arm.sh" "$candidate" "$origin" "$out/B" \
        --wm-small-matmul --no-wm-mlp-bf16 > "$out/B.train.$attempt.log" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then break; fi
    if [[ $rc -ne 75 || $attempt -eq 3 ]] || ! grep -q '"yield_foreign_workload"' "$resource"; then exit "$rc"; fi
done
test -s "$out/B/checkpoint_24000.actor.pt"

for arm in A B; do
    code="$baseline"
    if [[ "$arm" == B ]]; then code="$candidate"; fi
    mark "native_$arm"
    python3 "$study/guard.py" --log "$out/$arm.native.resources.jsonl" --ledger "$out/unused.jsonl" \
        --wait-seconds 10800 -- env CUDA_VISIBLE_DEVICES="" nice -n 10 bash "$code/scripts/supermimic/host.sh" \
        -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_eval_watch \
        --run "$out/$arm" --qualification "$qualify" --iterations 23500 24000 \
        --robustness --robustness-workers 4 > "$out/$arm.native.log" 2>&1
done
mark native_scoring
native=0
python3 "$short/score_native_comparison.py" "$out" > "$out/native_training_gate.log" || native=$?
if [[ $native -ne 0 && $native -ne 2 ]]; then exit "$native"; fi

probe="$out/paired_h8"
for arm in capture A B; do
    code="$baseline"
    source="$out/$arm"
    tick=24000
    flags=(--no-wm-mlp-bf16)
    if [[ "$arm" == capture ]]; then
        source="$origin"
        tick=23000
    elif [[ "$arm" == B ]]; then
        code="$candidate"
        flags+=(--wm-small-matmul)
    fi
    mark "paired_h8_${arm}"
    python3 "$study/guard.py" --log "$probe/$arm.gpu.jsonl" --ledger "$probe/unused.jsonl" --wait-seconds 10800 -- \
        env DEXGYM_WM_HOLDOUT_ROOT="$probe" DEXGYM_WM_HOLDOUT_MODE="$arm" bash "$short/probe_h8_run.sh" \
        "$code" "$source" "$origin.args" "$qualify" "$probe/$arm" "$tick" "$short/h8_holdout.py" \
        "${flags[@]}" > "$probe/$arm.log" 2>&1
done
mark scored
exit "$native"
