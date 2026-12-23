#!/usr/bin/env bash
# Test each milestone actor of RUN on CPU as soon as it is written.  On the training machine: CARD= nice -n 19 remote.sh bash watch.sh ...
# On the workstation it fetches the actors first; start it there through ../cube_easy3/polite.sh, which freezes it while a
# real-robot session is running.
# usage: watch.sh RUN ITER...   (RUN=gt16 tests the old 817-column teacher at checkpoints under artifacts/cube1_wristobs/runs/gt16)
# results: artifacts/cube1_wristobs/evals/RUN_ITER*.json and one line per test in evals/RUN.log
set -uo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."
run=$1; shift; host=root@172.16.130.162; far=/DATA/dexgym/wristobs/code/artifacts/cube1_wristobs/runs/$run
source "$here/env.sh"; export CUDA_VISIBLE_DEVICES=""
data=artifacts/cube1_wristobs; mkdir -p $data/{evals,runs/$run}
[ "$run" != gt16 ] || { unset DEXGYM_WRIST_OBS; export DEXGYM_GT_OBS=1; }
for it in "$@"; do
  f=checkpoint_$(printf %05d "$it").actor.pt
  until [ -s "$data/runs/$run/$f" ] || { [ ! -d /DATA/dexgym ] && rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$host:$far/$f" "$data/runs/$run/" 2>/dev/null; }; do
    check="pgrep -f '[o]utput $far ' > /dev/null || test -s $far/$f"
    if [ -d /DATA/dexgym ]; then bash -c "$check"; else ssh -o BatchMode=yes -o ConnectTimeout=20 $host "$check"; fi; code=$?
    [ $code != 1 ] || { echo "$(date +%H:%M) trainer of $run is gone before $it" | tee -a $data/evals/$run.log; exit 2; }
    sleep 45
  done
  # std: exact sensing; x2: pushes, twists and hits twice as strong; real: sensing noise and a late cube, late commands and
  # a miscalibrated right arm, as in training (the old layout has no noise model here, only the late cube).
  test_() { local tag=$1; shift; local line
    line=$(bash scripts/supermimic/host.sh "$here/../cube_easy3/robust_suite.py" --actor "$data/runs/$run/$f" \
      --output "$data/evals/${run}_$it$tag.json" --workers ${WORKERS:-8} --per ${PER:-4} "$@" 2>&1 | grep "^complete")
    echo "$(date +%H:%M) $run $it${tag:-_std} ${line:-evaluation failed}" | tee -a $data/evals/$run.log; }
  test_ ""
  PER=8 SUITE_SCALE=2 test_ _x2 --families force torque hit mixed
  EVAL_PERCEPTION_SCALE=1 DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=.45 DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 \
    DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 PER=8 test_ _real --families nominal force torque hit mixed
done
