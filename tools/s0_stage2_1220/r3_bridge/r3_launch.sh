#!/bin/bash
set -euo pipefail
ulimit -c 0
unset S0_POLICY_FD S0_POLICY_SESSION
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
here="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/dexgym/tools/s0_stage2_1220"
rel="${here#"$PWD"/}"
case "$rel" in r3_bridge|r3_bridge/perf_1221) ;; *) exit 2;; esac
export R3_BACKEND="$1"
script="$2"
shift 2
case "$script" in r3_infer.py|test_r3_core.py|r3_replay.py) ;; *) exit 2;; esac
case "$R3_BACKEND" in
 cpu) exec bash cpu.sh "$rel/$script" "$@" ;;
 cuda_graph|cuda_eager) unset NVIDIA_VISIBLE_DEVICES; export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 ;;
 *) exit 2 ;;
esac
exec ../s0_fixed_1219/run.sh "../s0_stage2_1220/$rel/$script" "$@"
