# take6 with the hand, localisation and disturbances of the policy that runs on the robot (robot_hand.sh), on from a policy trained without them.
# The gaps to the real hand grow over GROW iterations.  Runs on card 1 only (chris, 2026-12-25).
# usage on the training machine: ARCH=one|hands [REF=turn|held|paced|heldpaced|heldhold|heldspin|heldcalm] FROM=run/checkpoint_05000 bash start_robot.sh NAME END [extra v1g_train options]
cd /DATA/dexgym/take6/code; s=scripts/bimanual_hoi_s0; runs=$PWD/artifacts/cube_take6/runs
name=$1; end=$2; shift 2
source $s/take6/robot_hand.sh
case ${REF:-turn} in turn) export TRAJ=take6 ;; held) export TRAJ=take6held ;; paced) export TRAJ=take6paced ;; heldpaced) export TRAJ=take6heldpaced ;; heldhold) export TRAJ=take6heldhold ;; heldspin) export TRAJ=take6heldspin ;; heldcalm) export TRAJ=take6heldcalm ;; *) echo "REF?"; exit 1 ;; esac
unset REF
case $ARCH in one) unset DEXGYM_HAND_BRANCHES DEXGYM_ROLE_CREDIT DEXGYM_HAND_ENGAGEMENT ;; hands) export DEXGYM_HAND_BRANCHES=1 DEXGYM_ROLE_CREDIT=1 DEXGYM_HAND_ENGAGEMENT=1 ;; *) echo "ARCH?"; exit 1 ;; esac
export CARD=1 DEXGYM_ACTOR_AVERAGE=0.998 DEXGYM_FRESH_RESETS=1 ROT_LIMIT=${ROT_LIMIT:-45}
# Speed (chris, 2026-12-26: on in every task's own settings): the control step and the policy update compiled, 0.86 instead of 1.86 s per iteration, and the running average
# of the policy above saved beside every checkpoint (average_N.actor.pt).  The first start on a new clip compiles for 5 to 10 min: never stop it during that time.
export DEXGYM_FUSED_STEP=${DEXGYM_FUSED_STEP:-1} DEXGYM_FUSED_IMAGINATION=${DEXGYM_FUSED_IMAGINATION:-1}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/DATA/dexgym/take6/cache/inductor} TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/DATA/dexgym/take6/cache/triton}
jitter="--cube1-start-jitter 8 10 0.8"
if [ -n "${FROM:-}" ]; then
  export WARM=$runs/$FROM.pt; test -s $WARM || exit 2
  first=$((10#${FROM##*_})); export WM_ONLY_UNTIL=$((first + ${WM_FIRST:-250})) GAP_RAMP=${GAP_RAMP:-$((first + 250)),$((first + 250 + ${GROW:-1500}))}
fi
[ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt ${BUSY_MB:-500} ] || { echo "card 1 is busy"; exit 4; }
exec bash $s/take6/remote.sh bash $s/cube1_wristobs/train.sh $name $end \
  --adaptive-reset-fraction 0.6 --adaptive-reset-first-fraction 0.15 --adaptive-reset-bounds 0.2 0.3 $jitter "$@"
