# Version 1 (chris, 2026-12-24): the training task of the block-turning policy that runs on the robot, unchanged, on take6 from scratch.
# Friction 0.30 to 0.50 (chris: the real one).  The averaged weights are only saved, they do not change the training.
# usage on the training machine: [CARD=1] bash start_v1.sh NAME END
cd /DATA/dexgym/take6/code; s=scripts/bimanual_hoi_s0
export TRAJ=take6 FRICTION=0.4286,0.7143 DEXGYM_ACTOR_AVERAGE=0.998 CARD=${CARD:-1}
[ "$(nvidia-smi -i $CARD --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $CARD is busy"; exit 4; }
exec bash $s/take6/remote.sh bash $s/cube1_wristobs/train.sh ${1:-take6_v1} ${2:-10000} \
  --adaptive-reset-fraction 0.6 --adaptive-reset-first-fraction 0.15 --adaptive-reset-bounds 0.2 0.3 ${EXTRA_ARGS:-}
