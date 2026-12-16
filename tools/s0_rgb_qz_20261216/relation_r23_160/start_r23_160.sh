#!/bin/bash
# Formal R23@160 run, same settings as relation_dino_v1 R4096 apart from the encoder and image size.
# usage: bash start_r23_160.sh [run_name]   (default R4096_r23_160; add --resume by hand to continue a run)
set -euo pipefail
cd "$(dirname "$0")"; source env_rel.sh
test -f data_dual/human_crops.npz || { echo "missing data_dual/human_crops.npz (see README)"; exit 1; }
export S0_SHA=$(sha256sum entry/{mesh_render,mesh_fk,rel_build,rel_train,relation,tagged_view}.py | sha256sum | cut -c1-16)
run=${1:-R4096_r23_160}
mkdir -p logs runs
"$PY" -u entry/rel_train.py R1 runs/$run --batch-envs 4096 --warmup-iters 100 --until 1000 --every 50 --seconds 10800 2>&1 | tee -a logs/$run.log
