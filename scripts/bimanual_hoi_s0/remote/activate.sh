# Source on a training machine whose files must all stay below one folder (ROOT, e.g. /DATA/dexgym).
# Layout: ROOT/{code,venv,runtime,python,cache,tmp,scratch}. Runs, logs and evaluations live in ROOT/code/artifacts.
export DEXGYM_ROOT=${DEXGYM_ROOT:-/DATA/dexgym}
export DEXGYM_PYTHON=$DEXGYM_ROOT/venv/bin/python DEXGYM_PHYSICS_RUNTIME_OVERLAY=$DEXGYM_ROOT/runtime
export DEXGYM_RUNTIME_OVERLAY=$DEXGYM_ROOT/none  # numpy and scipy come from the venv
export DEXGYM_SCRATCH_ROOT=$DEXGYM_ROOT/scratch TMPDIR=$DEXGYM_ROOT/tmp XDG_CACHE_HOME=$DEXGYM_ROOT/cache
export WARP_CACHE_PATH=$DEXGYM_ROOT/cache/warp PIP_CACHE_DIR=$DEXGYM_ROOT/cache/pip UV_CACHE_DIR=$DEXGYM_ROOT/cache/uv
export UV_PYTHON_INSTALL_DIR=$DEXGYM_ROOT/python CUDA_CACHE_PATH=$DEXGYM_ROOT/cache/cuda MPLCONFIGDIR=$DEXGYM_ROOT/cache/mpl
export PATH=$DEXGYM_ROOT/venv/bin:$PATH
export DEXGYM_CAPTURE_ARENA_GB=${DEXGYM_CAPTURE_ARENA_GB:-16}  # the card has no CUDA memory pools
# Python headers for torch.compile, unpacked from libpython3.12-dev (the system has none, and nothing is installed there).
export CPATH=$DEXGYM_ROOT/include/python3.12:$DEXGYM_ROOT/include
export DEXGYM_GPU_CLOCKS_MHZ="2617 14001"  # the virtual card hides them, see runtime.py
export DEXGYM_REPLAY_DEVICE=cuda  # the machine has less RAM than the replay ring needs
# The shared file system maps file owners, which git refuses by default; no global git configuration is written.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=$DEXGYM_ROOT/code
mkdir -p "$TMPDIR" "$DEXGYM_SCRATCH_ROOT" "$XDG_CACHE_HOME"
