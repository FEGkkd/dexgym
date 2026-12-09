#!/usr/bin/env bash
# One 2500-iteration Cube1 iteration round: branch from a parent milestone, train, evaluate out of process.
# usage: [ROUND_ITERS=2500] [EVAL_END_ONLY=0] cube1_round.sh PARENT_RUN PARENT_ITER NAME [extra v1g_train args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
parent=$1; start=$2; name=$3; shift 3
end=$((start + ${ROUND_ITERS:-2500}))
root=artifacts/cube1_v3/iterations
run=$root/$name
q=artifacts/cube1_v3/inputs_002030_002401/rsi_qualification.json
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312 MUJOCO_GL=egl
mkdir -p "$root"
bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/branch_cube1_run.py "$parent" "$start" "$run"
echo "$*" > "$run.args"
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
  --qualification "$q" --output "$run" --iterations "$end" --evaluation-interval 1000 --external-evaluation \
  --wm-updates 10 --wm-batch 2048 --resume "$@" > "$run.log" 2>&1 &
tp=$!
if [ "${EVAL_END_ONLY:-0}" = 1 ]; then milestones=$end
else milestones=$(seq $(( (start / 1000 + 1) * 1000 )) 1000 $((end - 1)); echo $end); fi
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_eval_watch \
  --qualification "$q" --run "$run" --iterations $milestones --robustness --pid $tp > "$run.eval.log" 2>&1
set +e
wait $tp
echo "round $name done: train exit $?"
