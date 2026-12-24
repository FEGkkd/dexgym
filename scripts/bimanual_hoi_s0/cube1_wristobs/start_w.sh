# new1_w: new1_v@40000 continued on card 0 with sticky hands drawn still more often (POWER 0.6 -> 0.3), the same friction range (0.25 to 1.3) and everything else as in new1_v: sticky hands are what makes the
# block's left end sink, and at 3 x friction new1_v@40000 still succeeds only 11 of 32 times. Takes the place of new1_u, which lacks the hand offset and the quick fingers and was no better than new1_s@39000 in the new exam.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; W=${1:?RUN}; F=${2:?ITERATION}; C=$R/$W/checkpoint_$F.pt; [ -s $C ] || exit 2; [ ! -e $R/new1_w ] || { echo "new1_w exists"; exit 3; }
G=${3:-0}
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $G is busy"; exit 4; }
KV=$(cat code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/finger_kv.txt)
CARD=$G EXTRA_ARGS="--actor-lr-scale 0.25 --reset-focus 320 515 0.35" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.005,0.06 FINGER_KV=$KV HAND_OFFSET=4,1 FINGER_GRIP=1,2.36,${POWER:-0.3} FINGER_STOP=20,12,0.1 FINGER_SKIN=0.1,3 LITTLE_SPRING=0.06,15 OBJECT_PUSH=0.01,0.8,0.025,5,25 HAND_CONTEXT=1 NAME=new1_w WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=$((F+9000)) exec bash start_gap.sh > logs/new1_w.log 2>&1
