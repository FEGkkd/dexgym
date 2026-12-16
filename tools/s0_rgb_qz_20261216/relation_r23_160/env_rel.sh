# Source from relation_dino_v1, local standalone virtual experiments only
export BASE="$PWD"
export DEXGYM_CUBE1_TIME_STRETCH=1 DEXGYM_CUBE1_RESPONSE=r17 DEXGYM_ABD_LIMITS=0.31,0.2 DEXGYM_ARM_LIMITS=0.22,0.85,0.1
export DEXGYM_TEACHER_OBS=1 DEXGYM_EVAL_ARM=1 MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1
unset DEXGYM_CAMERA_OBS
export PYTHONPATH="$BASE/source:$BASE/entry:$HOME/dexgym/artifacts/s0_live_20261216/mj312:$BASE/../runtimecheck:$BASE/tblibs"
export WARP_CACHE_PATH="$BASE/warp-cache"
export PY="$HOME/hoi_ws/hoi_mocap/envs/anyhand/bin/python"
ulimit -c 0
# WM_ACCEL: Cube1 world-model speedups (compiled loss, CUDA-graph update; small-matrix rewrite stays off)
# are on by default in rel_build.make(); launch with DEXGYM_WM_ACCEL=0 to turn them off.
export DEXGYM_WM_ACCEL=${DEXGYM_WM_ACCEL:-1}
