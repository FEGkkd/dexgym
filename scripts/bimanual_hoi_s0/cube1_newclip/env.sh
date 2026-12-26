# New single-trajectory Cube1 teacher: the gt16 environment (camera layout, r17 response, real arm and J1 limits,
# 1.5x time stretch, ground-truth obs with GT=1) on one held-out cube_db clip.  Set NEWCLIP=take/clip before sourcing.
export DEXGYM_CUBE1_RESPONSE=r17 DEXGYM_CAMERA_OBS=1 DEXGYM_EVAL_ARM=1
export DEXGYM_ABD_LIMITS=0.31,0.2 DEXGYM_ARM_LIMITS=0.22,0.85,0.1 DEXGYM_CUBE1_TIME_STRETCH=1.5
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=${DEXGYM_PHYSICS_RUNTIME_OVERLAY:-/dev/shm/dexgym-v1f-seed49-runtime312}
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export LIBRARY=${LIBRARY:-/home/ubuntu/hoi_ws/hoi_mocap/outputs/heldout_test_20261220/cube_db}  # or an object clip library (artifacts/object_clips)
export CLIP=${NEWCLIP:?set NEWCLIP=take/clip}
export CLIP_SLUG=${CLIP//\//_}
export Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"/artifacts/cube1_newclip/qualify/$CLIP_SLUG/rsi_qualification.json
export GT16=/home/ubuntu/dexgym/worktrees/cube1-gt/artifacts/cube1_gt/runs/gt16
if [ "${GT:-0}" = 1 ]; then export DEXGYM_GT_OBS=1; else unset DEXGYM_GT_OBS; fi
