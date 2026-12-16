#!/bin/bash
# Full-scale timing: 4096 envs, 100 warm-up rounds + 20 policy rounds, no checkpoint writes. usage: bash speed4096.sh <out_dir> <log>
set -euo pipefail
cd "$(dirname "$0")"; source env_rel.sh
export S0_SHA=$(sha256sum entry/{mesh_render,mesh_fk,rel_build,rel_train,relation,tagged_view}.py | sha256sum | cut -c1-16)
"$PY" -u entry/speed_run.py R1 "$1" --batch-envs 4096 --warmup-iters 100 --until 120 --every 1000 --seconds 3600 > "$2" 2>&1
echo SPEED_OK >> "$2"
