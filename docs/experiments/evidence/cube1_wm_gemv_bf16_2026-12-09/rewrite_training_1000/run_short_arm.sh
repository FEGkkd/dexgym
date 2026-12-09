#!/usr/bin/env bash
# Branch both precision arms from the same r11 checkpoint and record 500-step milestones.
set -euo pipefail
code=$1
origin=$2
target=$3
shift 3
qualification="$(dirname "$(dirname "$origin")")/inputs_002030_002401/rsi_qualification.json"
read -r -a design < "$origin.args"
cd "$code"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
export TORCHINDUCTOR_COMPILE_THREADS=2
unset DEXGYM_PROFILE_ITERS DEXGYM_WM_BREAKDOWN
if ! test -f "$target/latest_checkpoint.json"; then
    bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/branch_cube1_run.py "$origin" 23000 "$target"
fi
exec bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train \
    --object cube1 --qualification "$qualification" --output "$target" --iterations 25000 --stop-after 24000 \
    --evaluation-interval 500 --external-evaluation --wm-updates 10 --wm-batch 2048 \
    --resume "${design[@]}" --wm-cuda-graph "$@"
