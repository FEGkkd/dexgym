#!/bin/bash
# usage: ./run.sh script.py [args]   (runs inside the cube1-gt worktree runtime, GT obs, friction 0.22, 10-step start hold)
set -euo pipefail
cd "$(dirname "$0")"
export S1ROOT=$PWD
cd "$HOME/dexgym/worktrees/cube1-gt"
GT=1 source scripts/bimanual_hoi_s0/cube1_gt/env.sh
export GT_SUITE_FRICTION=0.22 SIM2SIM_HAND_FRICTION=0.22 DEXGYM_START_HOLD=10
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset DEXGYM_DOMAIN_FRICTION_FACTORS DEXGYM_TEACHER_OBS DEXGYM_RESET_BANK DEXGYM_SLIP DEXGYM_RESET_RIGID
script=$1; shift
exec bash scripts/supermimic/host.sh "$S1ROOT/$script" "$@"
