#!/usr/bin/env bash
# Run a command inside the training machine's environment: remote.sh COMMAND ARGS...   (GPU: card 1 unless CARD is set)
# Everything of this experiment stays in /DATA/dexgym/wristobs; venv, physics runtime and headers are shared read-only.
set -euo pipefail
export WRISTOBS=/DATA/dexgym/wristobs DEXGYM_ROOT=/DATA/dexgym
mkdir -p $WRISTOBS/{tmp,scratch,cache,logs}
cd $WRISTOBS/code
source scripts/bimanual_hoi_s0/remote/activate.sh
export DEXGYM_SCRATCH_ROOT=$WRISTOBS/scratch TMPDIR=$WRISTOBS/tmp XDG_CACHE_HOME=$WRISTOBS/cache WARP_CACHE_PATH=$WRISTOBS/cache/warp \
  CUDA_CACHE_PATH=$WRISTOBS/cache/cuda TORCHINDUCTOR_CACHE_DIR=$WRISTOBS/cache/inductor TRITON_CACHE_DIR=$WRISTOBS/cache/triton TORCHINDUCTOR_COMPILE_THREADS=4 MPLCONFIGDIR=$WRISTOBS/cache/mpl GIT_CONFIG_VALUE_0=$WRISTOBS/code
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CARD-1}
source scripts/bimanual_hoi_s0/cube1_wristobs/env.sh
exec "$@"
