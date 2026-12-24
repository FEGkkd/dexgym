#!/usr/bin/env bash
# Exam of every saved policy of RUN as soon as it is written, 4 processes at the lowest priority, only while enough memory is free
# (the machine has 31 GB for everybody).  Results: one line per policy in artifacts/cube_take6/exams/results.log
# usage (training machine): REF=turn ARCH=robot CARD= nice -n 19 bash remote.sh bash watch.sh RUN ITER...
set -uo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."
run=$1; shift; source "$here/env.sh"; export CUDA_VISIBLE_DEVICES=""
data=artifacts/cube_take6; mkdir -p $data/exams
for it in "$@"; do for kind in checkpoint ${AVERAGE:+average}; do
  f=$data/runs/$run/${kind}_$(printf %05d "$it").actor.pt
  until [ -s "$f" ]; do pgrep -f "[o]utput $PWD/$data/runs/$run " > /dev/null || [ -s "$f" ] || { echo "$(date +%H:%M) $run stopped before $it" >> $data/exams/results.log; exit 2; }; sleep 20; done
  until [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge ${NEED_GB:-9} ]; do sleep 20; done
  line=$(bash scripts/supermimic/host.sh "$here/exam.py" --actor "$f" --output "$data/exams/${run}_${kind}_$it.json" --workers ${WORKERS:-4} 2>&1 | grep "^EXAM")
  echo "$(date +%H:%M) $run ${line:-$kind $it failed}" >> $data/exams/results.log
done; done
