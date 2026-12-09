#!/usr/bin/env bash
set -euo pipefail
study=$1
code=$2
anchor=$3
out="$study/step1b"
mark() { echo "$(date -Is) $1" >> "$out/status.txt"; }

mark cpu_geometry
cd "$code"
CUDA_VISIBLE_DEVICES="" DEXGYM_WM_SMALL_MATMUL=1 nice -n 10 bash scripts/supermimic/host.sh --pytest -q \
    tests/bimanual_hoi_s0/test_supermimic_geometry.py \
    tests/bimanual_hoi_s0/test_v1d_training_contract.py \
    tests/bimanual_hoi_s0/test_v1g_contract.py \
    tests/bimanual_hoi_s0/test_supermimic_codec.py > "$out/cpu_geometry.log" 2>&1

mark strict_tf32_off
python3 "$study/guard.py" --log "$out/parity_resources.jsonl" --ledger "$out/unused.jsonl" --wait-seconds 1800 -- \
    env DEXGYM_GEMV_OUTPUT="$out" DEXGYM_WM_STAGE_WRAPPER="$study/verify_rewrite.py" \
    TORCHINDUCTOR_COMPILE_THREADS=2 bash "$study/run_phase.sh" "$code" "$anchor" "$out/parity_branch" \
    22001 --wm-cuda-graph --no-tf32-matmul > "$out/numerical_parity.log" 2>&1
mark preflight_pass
