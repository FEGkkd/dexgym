#!/usr/bin/env bash
# Workstation, through ../polite.sh: fetch the Student of each round of RUN and test it on CPU.
# Default seed 77 is for choosing a round; the final test uses SUITE_SEED=20261223, the cases of the Teacher's table.
# usage: watch.sh RUN ROUND...
set -uo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../../.."
source "$here/../env.sh"
run=$1; shift; host=root@172.16.130.162; far=/DATA/dexgym/easy3/code/$ART/stage1/$run; near=$ART/stage1/$run
export CUDA_VISIBLE_DEVICES="" DEXGYM_START_HOLD=10 DEXGYM_GT_OBS=1 SUITE_SEED=${SUITE_SEED:-77}
mkdir -p $near
for r in "$@"; do
  f=r$(printf %02d "$r").student.pt
  until rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$host:$far/$f" $near/ 2>/dev/null; do
    ssh -o BatchMode=yes -o ConnectTimeout=20 $host "pgrep -f '[o]ut $far ' > /dev/null || test -s $far/$f"; code=$?
    [ $code != 1 ] || { echo "$(date +%H:%M) $run stopped before round $r"; exit 2; }
    sleep 45
  done
  bash scripts/supermimic/host.sh "$here/../robust_suite.py" --actor $near/$f --bank $ART/banks/test.npz \
    --output $near/r${r}_s$SUITE_SEED.json --workers ${WORKERS:-8} --per ${PER:-4} 2>&1 | grep "^complete\|Error" | sed "s/^/$(date +%H:%M) $run round $r: /" | tee -a $near/tests.log
done
