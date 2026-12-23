#!/usr/bin/env bash
# On the workstation: fetch each milestone actor of RUN from the training machine and test it on CPU at low priority.
# usage: [EASY=new1] watch.sh RUN ITER...      results: $ART/evals/RUN_ITER.json and one line per milestone in RUN.log
set -uo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."
source "$here/env.sh"
run=$1; shift; host=root@172.16.130.162; far=/DATA/dexgym/easy3/code/$ART/runs/$run
export CUDA_VISIBLE_DEVICES="" DEXGYM_START_HOLD=10 DEXGYM_GT_OBS=1
mkdir -p $ART/{evals,runs/$run}
for it in "$@"; do
  f=checkpoint_$(printf %05d "$it").actor.pt
  until rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$host:$far/$f" "$ART/runs/$run/" 2>/dev/null; do
    ssh -o BatchMode=yes -o ConnectTimeout=20 $host "pgrep -f '[o]utput $far ' > /dev/null || test -s $far/$f"; code=$?
    [ $code != 1 ] || { echo "$(date +%H:%M) trainer of $run is gone before $it" | tee -a $ART/evals/$run.log; exit 2; }
    sleep 45
  done
  # std: the whole suite; x2, x3: pushes, twists and hits 2 and 3 times the basic size (1 N, 20 mN m); err: late cube pose, late commands
  # and a miscalibrated right arm on top.
  test_() { local tag=$1 workers=$2; shift 2; local line
    line=$(nice -n 19 ionice -c 3 bash scripts/supermimic/host.sh "$here/robust_suite.py" --actor "$ART/runs/$run/$f" \
      --bank $ART/banks/test.npz --output "$ART/evals/${run}_$it$tag.json" --workers $workers --per ${PER:-4} "$@" 2>&1 | grep "^complete")
    echo "$(date +%H:%M) $run $it${tag:-_std} ${line:-evaluation failed}" | tee -a $ART/evals/$run.log; }
  n=${WORKERS:-8}  # the workstation also drives the real robot: start this through polite.sh
  test_ "" $n
  PER=8 SUITE_SCALE=2 test_ _x2 $n --families force torque hit mixed
  DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=.45 DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 \
    DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 PER=8 test_ _err $n --families nominal place force torque mixed
  # Runs trained with NOISE=1: the same errors plus a noisy cube pose and noisy finger angles.
  [ "${NOISE:-0}" = 0 ] || DEXGYM_GT_OBS_NOISE=1 EVAL_PERCEPTION_SCALE=1 DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=.45 \
    DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 PER=8 \
    test_ _noise $n --families nominal place force torque mixed
  SUITE_SCALE=3 test_ _x3 $n --families force torque hit mixed
done
