#!/usr/bin/env bash
# Re-test relative-object checkpoints on fresh suites (shifted starts, new perturbation and sensing seeds).
# usage: [RELOBS=0] cube1_relobs_retest.sh VARIANT RUN:ITER [RUN:ITER ...]   -> artifacts/cube1_v3/iterations/retest/
# RUN is a run folder under artifacts/cube1_v3/iterations or an absolute path; RELOBS=0 for absolute-pose baselines.
set -euo pipefail
cd "$(dirname "$0")/../.."
variant=$1; shift
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312 MUJOCO_GL=egl
export DEXGYM_CAMERA_OBS=1 DEXGYM_RELATIVE_OBJECT_OBS=${RELOBS:-1} DEXGYM_ABD_LIMITS=0.31,0.2 DEXGYM_ARM_LIMITS=0.22,0.85,0.1
export DEXGYM_CUBE1_TIME_STRETCH=1.5 DEXGYM_EVAL_ARM=1
root=artifacts/cube1_v3/iterations
for item in "$@"; do
  path=${item%%:*}; it=$(printf %05d "${item##*:}")
  [[ $path == /* ]] || path=$root/$path
  run=$(basename "$path")
  for mode in clean deploy; do
    out=$root/retest/v${variant}/$run/$it/$mode
    [ -f "$out/robustness.json" ] && continue
    flag=(); [ $mode = deploy ] && flag=(--deploy)
    echo "== $run $it $mode v$variant"
    bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_robustness \
      --library /home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3abd_20261211 \
      --clip 3456ebf3/002030_002401 --qualification artifacts/cube1_v3/inputs_v3abd_002030_002401_x1.5/rsi_qualification.json \
      --actor $path/checkpoint_$it.actor.pt --output "$out" --workers ${WORKERS:-16} --variant "$variant" "${flag[@]}" \
      2>&1 | grep -E "^(multi_start|perturb)"
  done
done
