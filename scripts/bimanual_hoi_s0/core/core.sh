#!/usr/bin/env bash
# core.py inside the training machine's environment; everything stays in /DATA/dexgym/core.  usage there: CARD=0 bash core.sh train NAME TASK ... > ../logs/NAME.log 2>&1
set -euo pipefail
export CORE=/DATA/dexgym/core DEXGYM_ROOT=/DATA/dexgym; mkdir -p $CORE/{tmp,scratch,cache,logs}; cd $CORE/code
source scripts/bimanual_hoi_s0/remote/activate.sh
unset DEXGYM_CAPTURE_ARENA_GB  # shared.toml decides
export DEXGYM_SCRATCH_ROOT=$CORE/scratch TMPDIR=$CORE/tmp XDG_CACHE_HOME=$CORE/cache WARP_CACHE_PATH=$CORE/cache/warp CUDA_CACHE_PATH=$CORE/cache/cuda \
  MPLCONFIGDIR=$CORE/cache/mpl GIT_CONFIG_VALUE_0=$CORE/code CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CARD:?CARD=0 or 1}
exec "$DEXGYM_PYTHON" scripts/bimanual_hoi_s0/core/core.py "$@"
