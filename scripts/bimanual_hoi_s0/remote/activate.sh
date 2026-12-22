# Source on a training machine whose files must all stay below one folder (ROOT, e.g. /DATA/dexgym).
# Layout: ROOT/{code,venv,runtime,python,cache,tmp,scratch}. Runs, logs and evaluations live in ROOT/code/artifacts.
export DEXGYM_ROOT=${DEXGYM_ROOT:-/DATA/dexgym}
export DEXGYM_PYTHON=$DEXGYM_ROOT/venv/bin/python DEXGYM_PHYSICS_RUNTIME_OVERLAY=$DEXGYM_ROOT/runtime
export DEXGYM_RUNTIME_OVERLAY=$DEXGYM_ROOT/none  # numpy and scipy come from the venv
export DEXGYM_SCRATCH_ROOT=$DEXGYM_ROOT/scratch TMPDIR=$DEXGYM_ROOT/tmp XDG_CACHE_HOME=$DEXGYM_ROOT/cache
export WARP_CACHE_PATH=$DEXGYM_ROOT/cache/warp PIP_CACHE_DIR=$DEXGYM_ROOT/cache/pip UV_CACHE_DIR=$DEXGYM_ROOT/cache/uv
export UV_PYTHON_INSTALL_DIR=$DEXGYM_ROOT/python CUDA_CACHE_PATH=$DEXGYM_ROOT/cache/cuda MPLCONFIGDIR=$DEXGYM_ROOT/cache/mpl
mkdir -p "$TMPDIR" "$DEXGYM_SCRATCH_ROOT" "$XDG_CACHE_HOME"
