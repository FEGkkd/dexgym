#!/usr/bin/env bash
set -euo pipefail
noise=$1
study=$2
candidate=$3
baseline=$4
anchor=$5
profiler=$6

while [[ ! -s "$noise/exit.txt" ]]; do
    sleep 4
done
grep -qx 'noise_floor_exit=0' "$noise/exit.txt"
python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["accepted"]' "$noise/noise_floor_acceptance.json"
printf '%s graph_and_micro\n' "$(date -Is)" >> "$noise/pipeline_status.txt"
rc=0
bash "$noise/rewrite_micro.sh" "$study" "$candidate" "$anchor" "$profiler" "$noise" || rc=$?
if [[ $rc -ne 0 ]]; then
    printf '%s micro_exit=%s\n' "$(date -Is)" "$rc" >> "$noise/pipeline_status.txt"
    exit "$rc"
fi
printf '%s rewrite_abab\n' "$(date -Is)" >> "$noise/pipeline_status.txt"
bash "$study/graph_abab.sh" "$study" "$candidate" "$baseline" "$anchor" rewrite
printf '%s rewrite_abab_passed\n' "$(date -Is)" >> "$noise/pipeline_status.txt"
