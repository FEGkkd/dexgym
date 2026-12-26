#!/usr/bin/env bash
# Fresh Cube1 run from iteration 0 with the out-of-process eval watcher.
# usage: [LIBRARY=... CLIP=... Q=...] cube1_scratch.sh NAME ITERATIONS EVAL_INTERVAL [extra v1g_train args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1; end=$2; interval=$3; shift 3
root=artifacts/cube1_v3/iterations
run=$root/$name
q=${Q:-artifacts/cube1_v3/inputs_002030_002401/rsi_qualification.json}
ref=()
[ -n "${LIBRARY:-}" ] && ref+=(--library "$LIBRARY")
[ -n "${CLIP:-}" ] && ref+=(--clip "$CLIP")
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312 MUJOCO_GL=egl
mkdir -p "$root"
echo "$*" > "$run.args"
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
  "${ref[@]}" --qualification "$q" --output "$run" --iterations "$end" --evaluation-interval "$interval" --external-evaluation \
  --wm-updates 10 --wm-batch 2048 "$@" > "$run.log" 2>&1 &
tp=$!
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_eval_watch \
  "${ref[@]}" --qualification "$q" --run "$run" --iterations $(seq "${START:-$interval}" "$interval" "$end") --robustness ${DEPLOY:+--deploy} --pid $tp > "$run.eval.log" 2>&1
set +e
wait $tp
echo "scratch $name done: train exit $?"
