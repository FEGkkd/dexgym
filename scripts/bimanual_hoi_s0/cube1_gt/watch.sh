#!/usr/bin/env bash
# Evaluate each milestone actor of a ground-truth run on the gt suite (CPU), prune older replays.
# usage: [SIM2SIM=1] watch.sh NAME TRAIN_PID ITER...   (SIM2SIM=1 adds the aligned teleop sim2sim suite)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GT=${GT:-1} source "$here/env.sh"
cd "$here/../../.."
name=$1; pid=$2; shift 2
run=$PWD/artifacts/cube1_gt/runs/$name
export CUDA_VISIBLE_DEVICES=""
for it in "$@"; do
  tag=$(printf '%05d' "$it")
  until [ -s "$run/checkpoint_$tag.actor.pt" ] && [ -s "$run/checkpoint_$tag.pt" ]; do
    kill -0 "$pid" 2>/dev/null || { echo "trainer gone before $tag"; exit 2; }; sleep 10; done
  sleep 20
  echo "eval $tag $(date -Is)"
  GT_SUITE_FRICTION=${GT_SUITE_FRICTION:-0.7} bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/cube1_gt/gt_suite.py --actor "$run/checkpoint_$tag.actor.pt" \
    --output "$PWD/artifacts/cube1_gt/evals/${name}_$tag" --workers ${WORKERS:-20} 2>&1 | grep -v -i "warp\|cuda\|devices\|kernel cache\|\.cache\|took" | tail -n 40
  if [ "${SIM2SIM:-0}" = 1 ]; then  # aligned teleop sim2sim (SIM2SIM_HAND_FRICTION sets its nominal friction)
    bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/cube1_gt/sim2sim_suite.py --actor "$run/checkpoint_$tag.actor.pt" \
      --output "$PWD/artifacts/cube1_gt/sim2sim_evals/${name}_$tag" --workers ${WORKERS:-20} \
      --families ${SIM2SIM_FAMILIES:-nominal multi corner corner_wide stress lowfriction} > /dev/null 2>&1
    python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print('sim2sim', json.dumps(s['total']))" \
      "$PWD/artifacts/cube1_gt/sim2sim_evals/${name}_$tag/summary.json"
  fi
  if [ "${TAKEOVER:-0}" = 1 ]; then  # chris's F1 student prefixes, takeover at 645/650 (about 19-30 degrees)
    for dl in ${TAKEOVER_DELAYS:-0 4}; do  # object observation delay in controls
      if [ "$dl" = 0 ]; then sfx=""; extra=""; else sfx="_delay$dl"; extra="--object-delay $dl"; fi
      TAKEOVER_EXTRA="$extra" bash "$here/takeover651.sh" "$run/checkpoint_$tag.actor.pt" \
        "$PWD/artifacts/cube1_gt/takeover/${name}_${tag}$sfx" 645,650 | sed "s/^/takeover$sfx /"
    done
  fi
  # Keep only the newest replay (enough to resume); older milestones keep actor and learner files.
  for f in "$run"/checkpoint_*.replay.pt.zst; do
    [ -e "$f" ] || continue; n=$(basename "$f" | sed 's/checkpoint_0*\([0-9]*\)\.replay.*/\1/')
    [ "$n" -lt "$it" ] && rm -f "$f"; done
done
echo "watch done $(date -Is)"
