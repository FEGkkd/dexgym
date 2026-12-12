#!/usr/bin/env bash
# Relative-object observation experiment (DEXGYM_RELATIVE_OBJECT_OBS=1): from iteration 0 to 20000 in one run.
# Stage A 0-8000: r24_deploy_struct from-scratch recipe. Stage B 8000-20000: exact resume with the r25_opening
# recipe (opening focus 0-150, object start noise 10 mm/10 deg on half the resets, strong smoothing).
# Same reference, inputs and deploy sensing as r24/r25, so r24@8000 and r25@8500.. are the baselines.
# usage: cube1_relobs.sh [NAME] [STAGE: A|B|AB]
# Optional for stage B: BRANCH_FROM="PARENT_RUN ITER" branches NAME from a milestone of another run first,
# STAGE_B="..." replaces the stage B recipe.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-relobs_scratch}; stage=${2:-AB}
root=artifacts/cube1_v3/iterations
run=$root/$name
q=artifacts/cube1_v3/inputs_v3abd_002030_002401_x1.5/rsi_qualification.json
ref=(--library /home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3abd_20261211 --clip 3456ebf3/002030_002401)
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312 MUJOCO_GL=egl
export DEXGYM_CAMERA_OBS=1 DEXGYM_RELATIVE_OBJECT_OBS=1 DEXGYM_ABD_LIMITS=0.31,0.2 DEXGYM_ARM_LIMITS=0.22,0.85,0.1
export DEXGYM_CUBE1_TIME_STRETCH=1.5 DEXGYM_EVAL_ARM=1
common=(--finger-contact-weight 0.15 --finger-contact-min 3 --finger-contact-threshold-mm 10 --rotation-recovery 0.15 60
  --action-ema-alpha 0.3 --wrist-ema-alpha 0.2 --tf32-matmul --adaptive-reset-fraction 0.5 --wm-cuda-graph
  --wm-small-matmul --robustness-ramp 2000 4000 --arm-ramp 3000 5000 --abd-penalty 1.0
  --training-rotation-termination-deg 60)
stage_a=(--smoothness-scale 10 --object-smoothness 0.15 1.0 0.03 --reset-object-noise 6 8 0.3 --reset-focus 200 370 0.3)
stage_b=(--smoothness-scale 12000 --object-smoothness 0.3 1.0 0.03 --reset-object-noise 10 10 0.5 --reset-focus 0 150 0.3)
[ -n "${STAGE_B:-}" ] && read -ra stage_b <<< "$STAGE_B"
b_start=8500
train() {  # END LOG [args...]
  local end=$1 log=$2; shift 2
  bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
    "${ref[@]}" --qualification "$q" --output "$run" --iterations "$end" --evaluation-interval 500 \
    --external-evaluation --wm-updates 10 --wm-batch 2048 "${common[@]}" "$@" > "$log" 2>&1
}
watch() {  # PID FIRST LAST
  bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_eval_watch \
    "${ref[@]}" --qualification "$q" --run "$run" --iterations $(seq "$2" 500 "$3") --robustness --deploy \
    --pid "$1" >> "$run.eval.log" 2>&1
}
mkdir -p "$root"
pids=()
if [[ $stage == *A* ]]; then
  echo "A: ${common[*]} ${stage_a[*]}" > "$run.args"
  train 8000 "$run.log" "${stage_a[@]}" & ta=$!
  watch $ta 500 8000 & wa=$!
  python3 scripts/bimanual_hoi_s0/cube1_prune_replays.py "$run" "$run.eval.log" --pid $ta $wa \
    >> "$run.prune.log" 2>&1 &
  wait $ta || { echo "stage A failed"; exit 1; }
fi
if [[ $stage == *B* ]]; then
  if [ -n "${BRANCH_FROM:-}" ]; then
    read -r parent iter <<< "$BRANCH_FROM"
    bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/branch_cube1_run.py "$parent" "$iter" "$run"
    b_start=$((iter + 500))
    echo "branched from $BRANCH_FROM" >> "$run.args"
  fi
  echo "B: ${common[*]} ${stage_b[*]}" >> "$run.args"
  train 20000 "$run.b.log" --resume "${stage_b[@]}" & tb=$!
  watch $tb $b_start 20000 & wb=$!
  python3 scripts/bimanual_hoi_s0/cube1_prune_replays.py "$run" "$run.eval.log" --pid $tb $wb \
    >> "$run.prune.log" 2>&1 &
  wait $tb || { echo "stage B failed"; exit 1; }
fi
wait
echo "relobs $name done"
