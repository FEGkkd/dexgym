#!/usr/bin/env bash
# Comparison runs one after another, each graded with exam.sh and exam_two.sh (NAME/two_arm.txt) when it ends. Schedule "half": every ramp of new1_k1 in half the iterations.
# Common to all: compiled imagination and collection, averaged actor saved, 8192 envs, seed 49 unless the line says otherwise.
# usage: queue.sh LINES_FILE      a line: NAME STOP half|full [VAR=VALUE ...]      '#' lines are skipped; existing NAMEs are skipped
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$here/../../.."; speed=artifacts/cube_new1/speed
while read -r name stop schedule vars <&3; do
  case "$name" in ''|'#'*) continue ;; esac
  [ ! -e "$speed/$name" ] || { echo "skip $name: exists"; continue; }
  ramps=(); gap=2500,5500
  if [ "$schedule" = half ]; then ramps=(--robustness-ramp 250 2000 --arm-ramp 750 2000); gap=1250,2750; fi
  echo "start $name $(date +%T) commit $(git rev-parse --short HEAD) $schedule $vars"
  # shellcheck disable=SC2086
  env RUN=new1_k1 ENVS=8192 EVERY=500 LEARNER_EVERY=100000 DEXGYM_GAP_RAMP=$gap DEXGYM_FUSED_IMAGINATION=1 DEXGYM_FUSED_STEP=1 \
    DEXGYM_AVERAGED_ACTOR=0.995 $vars "$here/train_local.sh" "$name" 17000 "${ramps[@]}" --stop-after "$stop" 3>&-
  files=(); for n in $((stop - 1000)) $((stop - 500)) "$stop"; do
    for kind in "" .averaged; do f=$speed/$name/run/$(printf 'checkpoint_%05d%s.actor.pt' "$n" "$kind"); [ ! -f "$f" ] || files+=("$f"); done; done
  [ ${#files[@]} = 0 ] || EXAM_LOCK=$HOME/.cache/dexgym_speedup.lock "$here/exam.sh" "$name" "${files[@]}" 3>&- | sed "s/^/exam /"
  [ ${#files[@]} = 0 ] || (JOBS=8 "$here/exam_two.sh" "$name" "${files[@]}" > "$speed/$name/two_arm.txt" 2>&1 3>&- &)  # processor only, beside the next run
done 3< "$1"
echo "queue done $(date +%T)"
