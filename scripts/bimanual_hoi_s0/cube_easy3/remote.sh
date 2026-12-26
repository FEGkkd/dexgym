#!/usr/bin/env bash
# Run a command inside the training machine's environment: remote.sh COMMAND ARGS...   (GPU: card 1 unless CARD is set)
set -euo pipefail
export EASY3=/DATA/dexgym/easy3 DEXGYM_ROOT=/DATA/dexgym
mkdir -p $EASY3/{tmp,scratch,cache,logs}
cd $EASY3/code
source scripts/bimanual_hoi_s0/remote/activate.sh
export DEXGYM_SCRATCH_ROOT=$EASY3/scratch TMPDIR=$EASY3/tmp XDG_CACHE_HOME=$EASY3/cache WARP_CACHE_PATH=$EASY3/cache/warp \
  CUDA_CACHE_PATH=$EASY3/cache/cuda MPLCONFIGDIR=$EASY3/cache/mpl GIT_CONFIG_VALUE_0=$EASY3/code
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CARD-1}
source scripts/bimanual_hoi_s0/cube_easy3/env.sh
exec "$@"
