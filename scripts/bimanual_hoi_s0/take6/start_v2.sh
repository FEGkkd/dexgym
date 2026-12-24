# Version 2: version 1 (start_v1.sh) with one change.
#   CHANGE=hands      per-hand design: one actor branch per hand with its role in the observation, the block's result teaches only the hands that
#                     work on it, the rewards count a free hand less and do not ask it to touch the block
#   CHANGE=reference  the working hands of the reference as a policy really held the block (TRAJ=take6held)
# usage on the training machine: CHANGE=hands [CARD=1] bash start_v2.sh NAME END
cd /DATA/dexgym/take6/code; s=scripts/bimanual_hoi_s0
export TRAJ=take6 FRICTION=0.4286,0.7143 DEXGYM_ACTOR_AVERAGE=0.998 CARD=${CARD:-1}
case $CHANGE in
  hands) export DEXGYM_HAND_BRANCHES=1 DEXGYM_ROLE_CREDIT=1 DEXGYM_HAND_ENGAGEMENT=1 ;;
  reference) export TRAJ=take6held ;;
  both) export TRAJ=take6held DEXGYM_HAND_BRANCHES=1 DEXGYM_ROLE_CREDIT=1 DEXGYM_HAND_ENGAGEMENT=1 ;;
  *) echo "CHANGE?"; exit 1 ;;
esac
[ "$(nvidia-smi -i $CARD --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $CARD is busy"; exit 4; }
exec bash $s/take6/remote.sh bash $s/cube1_wristobs/train.sh $1 $2 \
  --adaptive-reset-fraction 0.6 --adaptive-reset-first-fraction 0.15 --adaptive-reset-bounds 0.2 0.3 ${EXTRA_ARGS:-}
