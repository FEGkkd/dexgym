#!/bin/bash
# Smoke test: 256 envs, 20 warm-up rounds, 20 policy rounds, then resume for 5 more. usage: bash smoke.sh <code_dir> <out_dir> <log>
set -euo pipefail
cd "$1"; source env_rel.sh
export S0_SHA=$(sha256sum entry/{mesh_render,mesh_fk,rel_build,rel_train,relation,tagged_view}.py | sha256sum | cut -c1-16)
"$PY" -u entry/rel_train.py R1 "$2" --batch-envs 256 --warmup-iters 20 --until 40 --every 20 --seconds 3600 > "$3" 2>&1
"$PY" -u entry/rel_train.py R1 "$2" --batch-envs 256 --warmup-iters 20 --until 45 --every 20 --seconds 3600 --resume >> "$3" 2>&1
echo SMOKE_OK >> "$3"
