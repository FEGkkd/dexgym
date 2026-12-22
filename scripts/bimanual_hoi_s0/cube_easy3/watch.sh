#!/usr/bin/env bash
# On the workstation: fetch each milestone actor of RUN from the training machine and test it on CPU at low priority.
# usage: watch.sh RUN ITER...      results: artifacts/cube_easy3/evals/RUN_ITER.json and one line per milestone in RUN.log
set -uo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."
run=$1; shift; host=root@172.16.130.162; far=/DATA/dexgym/easy3/code/artifacts/cube_easy3/runs/$run
source "$here/env.sh"; export CUDA_VISIBLE_DEVICES="" DEXGYM_START_HOLD=10 DEXGYM_GT_OBS=1
mkdir -p artifacts/cube_easy3/{evals,runs/$run}
for it in "$@"; do
  f=checkpoint_$(printf %05d "$it").actor.pt
  until rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$host:$far/$f" "artifacts/cube_easy3/runs/$run/" 2>/dev/null; do
    ssh -o BatchMode=yes -o ConnectTimeout=20 $host "pgrep -f '[o]utput $far ' > /dev/null || test -s $far/$f"; code=$?
    [ $code != 1 ] || { echo "$(date +%H:%M) trainer of $run is gone before $it" | tee -a artifacts/cube_easy3/evals/$run.log; exit 2; }
    sleep 45
  done
  line=$(nice -n 19 ionice -c 3 bash scripts/supermimic/host.sh "$here/robust_suite.py" --actor "artifacts/cube_easy3/runs/$run/$f" \
    --bank artifacts/cube_easy3/banks/test.npz --output "artifacts/cube_easy3/evals/${run}_$it.json" --workers ${WORKERS:-10} --per ${PER:-4} 2>&1 | grep "^complete")
  echo "$(date +%H:%M) $run $it ${line:-evaluation failed}" | tee -a artifacts/cube_easy3/evals/$run.log
done
