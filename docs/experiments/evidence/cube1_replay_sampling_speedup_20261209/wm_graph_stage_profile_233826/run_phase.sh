#!/usr/bin/env bash
# An isolated continuation from the published r10 milestone.
set -euo pipefail
code=$1
source_run=$2
out=$3
iterations=$4
shift 4
qualification="$(dirname "$(dirname "$source_run")")/inputs_002030_002401/rsi_qualification.json"
read -r -a design < "$source_run.args"
cd "$code"
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
unset DEXGYM_PROFILE_ITERS
if ! test -f "$out/latest_checkpoint.json"; then
    bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/branch_cube1_run.py "$source_run" 22000 "$out"
fi
train=(-m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train)
if [[ -n "${DEXGYM_WM_STAGE_WRAPPER:-}" ]]; then
    train=("$DEXGYM_WM_STAGE_WRAPPER")
fi
exec bash scripts/supermimic/host.sh "${train[@]}" \
    --object cube1 --qualification "$qualification" --output "$out" --iterations "$iterations" \
    --evaluation-interval 1000 --external-evaluation --wm-updates 10 --wm-batch 2048 --resume "${design[@]}" "$@"
