#!/bin/bash
# Quick smoke: 256 envs, 20 WM-only rounds + 20 policy rounds, save, resume to 45. usage: bash smoke.sh <exp_dir> <out> <log> [accel 1|0]
set -euo pipefail
cd "$1"; source env_rel.sh
export DEXGYM_WM_ACCEL=${4:-1} DEXGYM_STAGE_TIMING=1
"$PY" -u entry/rel_train.py R1 "$2" --batch-envs 256 --warmup-iters 20 --until 40 --every 20 --seconds 3600 > "$3" 2>&1
"$PY" -u entry/rel_train.py R1 "$2" --batch-envs 256 --warmup-iters 20 --until 45 --every 20 --seconds 3600 --resume >> "$3" 2>&1
echo SMOKE_OK >> "$3"
