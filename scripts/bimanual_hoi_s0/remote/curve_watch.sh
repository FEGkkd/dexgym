#!/bin/bash
# Learning-curve evals: for RUN with clip CLIP, evaluate every 1000-multiple actor (nominal + multi, friction 0.22).
cd "$(dirname "$(readlink -f "$0")")/../../.."
RUN=$1; export NEWCLIP=$2; END=${3:-5000}; R=artifacts/cube1_newclip/runs/$RUN; E=artifacts/cube1_newclip/evals/curves
mkdir -p $E
for it in $(seq 1000 1000 $END); do
  f=$R/checkpoint_$(printf %05d $it).actor.pt
  while [ ! -s $f ]; do sleep 30; ps -eo args | grep -q "[r]uns/$RUN " || [ -s $f ] || break 2; done
  sleep 5
  echo "$RUN $it $(WORKERS=${WORKERS:-10} bash scripts/bimanual_hoi_s0/cube1_newclip/eval.sh $f $E/${RUN}_$it nominal multi)" >> $E/curves.log
done
