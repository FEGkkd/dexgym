# Cube1 R27 environment (camera layout, r17 response, real arm and J1 limits, 1.5x v3abd reference).
# Source with GT=1 for ground-truth observations.
S=/home/ubuntu/dexgym/worktrees/cube1-single-traj
export DEXGYM_CUBE1_RESPONSE=r17 DEXGYM_CAMERA_OBS=1 DEXGYM_EVAL_ARM=1
export DEXGYM_ABD_LIMITS=0.31,0.2 DEXGYM_ARM_LIMITS=0.22,0.85,0.1 DEXGYM_CUBE1_TIME_STRETCH=1.5
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export LIBRARY=/home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3abd_20261211
export CLIP=3456ebf3/002030_002401 Q=$S/artifacts/cube1_v3/response_v1/qualified/rsi_qualification.json
export R27=$S/artifacts/cube1_v3/iterations/r27_pose
if [ "${GT:-0}" = 1 ]; then export DEXGYM_GT_OBS=1; else unset DEXGYM_GT_OBS; fi
