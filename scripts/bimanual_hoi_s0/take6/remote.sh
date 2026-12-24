#!/usr/bin/env bash
# Run a command inside the training machine's environment: [CARD=1] remote.sh COMMAND ARGS...
# Everything of this experiment stays in /DATA/dexgym/take6; venv, physics runtime and headers are shared read-only.
set -euo pipefail
export TAKE6=/DATA/dexgym/take6 DEXGYM_ROOT=/DATA/dexgym
mkdir -p $TAKE6/{tmp,scratch,cache,logs}
cd $TAKE6/code
source scripts/bimanual_hoi_s0/remote/activate.sh
export DEXGYM_SCRATCH_ROOT=$TAKE6/scratch TMPDIR=$TAKE6/tmp XDG_CACHE_HOME=$TAKE6/cache WARP_CACHE_PATH=$TAKE6/cache/warp \
  CUDA_CACHE_PATH=$TAKE6/cache/cuda MPLCONFIGDIR=$TAKE6/cache/mpl GIT_CONFIG_VALUE_0=$TAKE6/code
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CARD-1}
exec "$@"
