# new1_v: new1_u started again with what makes the block's left end sink in the simulation as on the robot (2026-12-24, 116 simulated runs: 16 sink like it, with the same left wrist and the
# same fingers still holding on; three things together do it, none alone): sticky hands (already in: FINGER_GRIP), hands a few mm off where the arms believe them (new: HAND_OFFSET 4 mm, 1 deg per axis),
# finger drives that follow quickly but stick (new: FINGER_KV per joint, with FINGER_LAG 0.01-0.11 -> 0.005-0.06 because the drives themselves are no longer slow). Starts focus on 6.6 to 10.5 s.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; W=${1:?RUN}; F=${2:?ITERATION}; C=$R/$W/checkpoint_$F.pt; [ -s $C ] || exit 2; [ ! -e $R/new1_v ] || { echo "new1_v exists"; exit 3; }
G=${3:-1}  # card 1: chris 2026-12-24 14:23, "both cards are yours, start from 39000 with all three at once, do not wait"
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $G is busy"; exit 4; }
KV=$(cat code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/finger_kv.txt)
CARD=$G EXTRA_ARGS="--actor-lr-scale 0.25 --reset-focus 320 515 0.35" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.005,0.06 FINGER_KV=$KV HAND_OFFSET=4,1 FINGER_GRIP=1,2.36,0.6 FINGER_STOP=20,12,0.1 FINGER_SKIN=0.1,3 LITTLE_SPRING=0.06,15 OBJECT_PUSH=0.01,0.8,0.025,5,25 HAND_CONTEXT=1 NAME=new1_v WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=$((F+10000)) exec bash start_gap.sh > logs/new1_v.log 2>&1
