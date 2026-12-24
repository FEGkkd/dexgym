#!/usr/bin/env bash
# Test each milestone actor of RUN on CPU as soon as it is written.  On the training machine: CARD= nice -n 19 remote.sh bash watch.sh ...
# On the workstation it fetches the actors first; start it there through ../cube_easy3/polite.sh, which freezes it while a
# real-robot session is running.
# usage: watch.sh RUN ITER...   (RUN=gt16 tests the old 817-column teacher at checkpoints under artifacts/cube1_wristobs/runs/gt16)
# results: artifacts/cube1_wristobs/evals/RUN_ITER*.json and one line per test in evals/RUN.log
set -uo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."
run=$1; shift; host=root@172.16.130.162; source "$here/env.sh"; export CUDA_VISIBLE_DEVICES=""; far=/DATA/dexgym/wristobs/code/$ART/runs/$run
data=$ART; bank=(); [ ! -s $data/banks/test.npz ] || bank=(--bank $data/banks/test.npz); mkdir -p $data/{evals,runs/$run}
[ "$run" != gt16 ] || { unset DEXGYM_WRIST_OBS; export DEXGYM_GT_OBS=1; }
for it in "$@"; do
  f=checkpoint_$(printf %05d "$it").actor.pt
  until [ -s "$data/runs/$run/$f" ] || { [ ! -d /DATA/dexgym ] && rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$host:$far/$f" "$data/runs/$run/" 2>/dev/null; }; do
    check="pgrep -f '[o]utput $far ' > /dev/null || test -s $far/$f"
    if [ -d /DATA/dexgym ]; then bash -c "$check"; else ssh -o BatchMode=yes -o ConnectTimeout=20 $host "$check"; fi; code=$?
    [ $code != 1 ] || { echo "$(date +%H:%M) trainer of $run is gone before $it" | tee -a $data/evals/$run.log; exit 2; }
    sleep 45
  done
  # std: exact sensing; mid: the noise, late cube, late commands and arm error of DISTURB=mid training, in every episode
  # (the old layout has no noise model here, only the late cube).
  test_() { local tag=$1; shift; local line
    line=$(bash scripts/supermimic/host.sh "$here/../cube_easy3/robust_suite.py" --actor "$data/runs/$run/$f" \
      "${bank[@]}" --output "$data/evals/${run}_$it$tag.json" --workers ${WORKERS:-8} --per ${PER:-4} "$@" 2>&1 | grep "^complete")
    echo "$(date +%H:%M) $run $it${tag:-_std} ${line:-evaluation failed}" | tee -a $data/evals/$run.log; }
  test_ ""
  # new1, real: what the robot will see (tracker errors at full size, always late) with pushes, twists and hits of the training size.
  if [ $TRAJ = new1 ]; then  # chris, 2026-12-23: SUITE_FRICTION=0.5 sets one friction for all cases, DEXGYM_BLOCK_EDGES=-0.05,-0.05,-0.13,-0.13 the real block
    SUITE_SCALE=.6 EVAL_PERCEPTION_SCALE=1 DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=.25 DEXGYM_COMMAND_DELAY_MAX=2 \
      DEXGYM_ARM_CALIBRATION=2,0.75 DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 test_ _real
    continue; fi
  EVAL_PERCEPTION_SCALE=1 DEXGYM_SENSING_NOISE=0.5 DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=.25 DEXGYM_COMMAND_DELAY_MAX=2 \
    DEXGYM_ARM_CALIBRATION=2,0.75 DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 test_ _mid
done
