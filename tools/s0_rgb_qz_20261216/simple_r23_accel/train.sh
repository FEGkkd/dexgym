#!/bin/bash
# simple_r23 with the world-model speedups ON (compiled WM loss + CUDA-graph WM update; see logs/<run>.log "PERF").
# usage: bash train.sh [run_name]        (default R4096; DEXGYM_WM_ACCEL=0 bash train.sh ... for the old eager WM)
set -euo pipefail
cd "$(dirname "$0")"
source env_rel.sh
export CUDA_VISIBLE_DEVICES=0
run=${1:-R4096}
test -f data_dual/human_crops.npz
test -f data/r18.ts
test ! -e runs/$run
mkdir -p logs runs
p=source/dexgym/tasks/direct/bimanual_hoi_s0
sha256sum entry/{mesh_render,mesh_fk,rel_build,rel_train,relation,tagged_view,build}.py "$p"/{mdp,env,sim_batch}.py "$p"/supermimic/{task_adapter,online_engine,online_replay,codec,wm_update_graph}.py data/{r18.ts,traj.npz,scene.mjb} data_dual/human_crops.npz > logs/manifest_$run.sha256
export S0_SHA=$(sha256sum logs/manifest_$run.sha256 | cut -c1-16)
echo "DEXGYM_WM_ACCEL=$DEXGYM_WM_ACCEL" | tee logs/$run.log
"$PY" -u entry/rel_train.py R1 runs/$run --batch-envs 4096 --warmup-iters 100 --until 1000 --seed 179 --every 50 --seconds 10800 2>&1 | tee -a logs/$run.log
"$PY" verify_wrist.py runs/$run/ckpt_001000 | tee logs/postflight_$run.log
echo DONE > logs/train_$run.status
