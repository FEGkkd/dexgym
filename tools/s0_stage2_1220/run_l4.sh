#!/usr/bin/env bash
# Runs on the pinned Ubuntu host and in the relocatable L4 bundle.
set -euo pipefail
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
script=${1:-l4_dagger.py}
if (( $# )); then shift; fi
case "$script" in
    l4_dagger.py|l4_probe.py|check_l4.py|l4_train.py|l4_collect.py) ;;
    *) echo "unknown L4 entry point $script" >&2; exit 2;;
esac
export S1ROOT="$root/tools/s0_fixed_1219"
export DEXGYM_CUBE1_RESPONSE=r17 DEXGYM_CAMERA_OBS=1 DEXGYM_EVAL_ARM=1
export DEXGYM_ABD_LIMITS=0.31,0.2 DEXGYM_ARM_LIMITS=0.22,0.85,0.1 DEXGYM_CUBE1_TIME_STRETCH=1.5
export DEXGYM_GT_OBS=1 GT_SUITE_FRICTION=0.22 SIM2SIM_HAND_FRICTION=0.22 DEXGYM_START_HOLD=10
export S1_TRUNC_DEG=35 S1_TRUNC_MM=25
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
unset DEXGYM_DOMAIN_FRICTION_FACTORS DEXGYM_TEACHER_OBS DEXGYM_RESET_BANK DEXGYM_SLIP DEXGYM_RESET_RIGID
if [[ ! -f "$root/L4_BUNDLE" ]]; then
    exec bash "$S1ROOT/run.sh" ../s0_stage2_1220/l4_entry.py "$script" "$@"
fi
export LIBRARY="$root/library_v3abd" CLIP=3456ebf3/002030_002401 Q="$root/rsi_qualification.json"
gt="$root/worktrees/cube1-gt"
export PYTHONPATH="$here:$S1ROOT:$gt/source:$gt${PYTHONPATH:+:$PYTHONPATH}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$root/.warp_cache}"
unset DEXGYM_PHYSICS_RUNTIME_OVERLAY DEXGYM_RUNTIME_OVERLAY
cd "$here"
exec "${L4_PYTHON:-python3}" "$here/l4_entry.py" "$script" "$@"
