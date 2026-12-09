#!/usr/bin/env bash
set -euo pipefail
code=$1
source_run=$2
design_file=$3
qualification=$4
out=$5
tick=$6
wrapper=$7
shift 7
read -r -a design < "$design_file"
cd "$code"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
if ! test -f "$out/latest_checkpoint.json"; then
    bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/branch_cube1_run.py "$source_run" "$tick" "$out"
fi
read -r budget interval < <(python3 - "$out/manifest.json" <<'PY_CONFIG'
import json,sys
d=json.load(open(sys.argv[1]))["identity"]
print(d["learner"]["max_iterations"],d["evaluation_interval"])
PY_CONFIG
)
exec bash scripts/supermimic/host.sh "$wrapper" --object cube1 --qualification "$qualification" \
    --output "$out" --iterations "$budget" --evaluation-interval "$interval" --external-evaluation --wm-updates 10 --wm-batch 2048 \
    --resume "${design[@]}" --wm-cuda-graph "$@"
