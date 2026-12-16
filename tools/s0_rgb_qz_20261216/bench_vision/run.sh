#!/bin/bash
# Inference-only vision timing next to the running R4096 training. usage: bash run.sh <out_dir> [rounds]
set -euo pipefail
cd "$(dirname "$0")"
P=$(cd ../relation_dino_v1 && pwd)
export PYTHONPATH="$PWD:$P/source:$P/entry:$HOME/dexgym/artifacts/s0_live_20261216/mj312:$P/../runtimecheck:$P/tblibs"
export WARP_CACHE_PATH=$PWD/warp-cache MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
ROUNDS=${2:-8} nice -n 5 ~/hoi_ws/hoi_mocap/envs/anyhand/bin/python -u bench.py "$1"
