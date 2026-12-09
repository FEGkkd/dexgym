#!/usr/bin/env bash
set -euo pipefail
study=$1
candidate=$2
anchor=$3
prior_profiler=$4
qualification="$(dirname "$(dirname "$anchor")")/inputs_002030_002401/rsi_qualification.json"
out="$study/step1b"
target="$out/micro"
mkdir -p "$target"
mark() { echo "$(date -Is) $1" >> "$out/status.txt"; }

python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["accepted"]' "$5/noise_floor_acceptance.json"
mark existing_graph_test
python3 "$study/guard.py" --log "$out/graph_test_gpu.jsonl" --ledger "$out/unused.jsonl" --wait-seconds 1800 -- \
    env DEXGYM_WM_SMALL_MATMUL=1 CUBE1_WM_PARITY_QUALIFICATION="$qualification" \
    DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312 TORCHINDUCTOR_COMPILE_THREADS=2 \
    bash "$candidate/scripts/supermimic/host.sh" --pytest -q "$candidate/tests/bimanual_hoi_s0/test_cube1_wm_update_graph.py" \
    > "$out/existing_graph_test.log" 2>&1
grep -Eq '1 passed' "$out/existing_graph_test.log"

mark candidate_micro
python3 "$study/guard.py" --log "$target/resource.jsonl" --ledger "$target/unused.jsonl" --wait-seconds 1800 -- \
    env DEXGYM_GEMV_OUTPUT="$target" DEXGYM_GEMV_PROFILE_WRAPPER="$prior_profiler" \
    DEXGYM_WM_STAGE_WRAPPER="$study/trace_wm.py" DEXGYM_GEMV_SKIP_EAGER=1 \
    TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_COMPILE_THREADS=2 INDUCTOR_PROVENANCE=1 TORCH_TRACE="$target/torch_trace" \
    bash "$study/run_phase.sh" "$candidate" "$anchor" "$target/branch" 22001 --wm-cuda-graph --wm-small-matmul \
    > "$target/trace.log" 2>&1
mark micro_scoring
python3 "$study/check_micro.py" "$study/step1a" "$target" "$out/micro_gate.json" > "$out/micro_gate.log"
mark micro_pass
