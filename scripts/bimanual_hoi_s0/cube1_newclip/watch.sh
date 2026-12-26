#!/usr/bin/env bash
# Evaluate each milestone actor of a new-clip run on CPU (gt_suite at hand friction 0.22, plus nominal+hold at 0.20
# and 0.26) and keep only the newest replay.   usage: NEWCLIP=take/clip watch.sh NAME TRAIN_PID ITER...
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
name=$1; pid=$2; shift 2
run=$PWD/artifacts/cube1_newclip/runs/$name; ev=$PWD/artifacts/cube1_newclip/evals; mkdir -p "$ev"
for it in "$@"; do
  tag=$(printf '%05d' "$it")
  until [ -s "$run/checkpoint_$tag.actor.pt" ]; do
    kill -0 "$pid" 2>/dev/null || { echo "trainer gone before $tag"; exit 2; }; sleep 10; done
  sleep 20
  echo "eval $tag $(date -Is) $(bash "$here/eval.sh" "$run/checkpoint_$tag.actor.pt" "$ev/${name}_$tag")"
  for f in 0.20 0.26; do
    echo "  f$f $(GT_SUITE_FRICTION=$f bash "$here/eval.sh" "$run/checkpoint_$tag.actor.pt" "$ev/${name}_${tag}_f$f" nominal hold multi)"
  done
  for f in "$run"/checkpoint_*.replay.pt.zst; do
    [ -e "$f" ] || continue; n=$(basename "$f" | sed 's/checkpoint_0*\([0-9]*\)\.replay.*/\1/')
    [ "$n" -lt "$it" ] && rm -f "$f"; done
done
echo "watch done $(date -Is)"
