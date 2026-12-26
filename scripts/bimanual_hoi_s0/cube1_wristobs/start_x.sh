# new1_x: new1_v@40000 continued on card 0 with the finger friction up to 1.6 instead of 1.3 (common factor 1 to 2.91 on 0.25-0.55; chris 2026-12-24 15:05 "可以", card 0 only), everything else as in new1_v on
# card 1, for comparison. The exam at 3 x friction goes to about 1.6, and the robot's block falls as in the simulation at 2 to 3 x. Replaces new1_w (1.3 with sticky hands drawn more often), started a few minutes earlier.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; W=${1:?RUN}; F=${2:?ITERATION}; C=$R/$W/checkpoint_$F.pt; [ -s $C ] || exit 2; [ ! -e $R/new1_x ] || { echo "new1_x exists"; exit 3; }
G=${3:-0}
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $G is busy"; exit 4; }
KV=$(cat code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/finger_kv.txt)
CARD=$G EXTRA_ARGS="--actor-lr-scale 0.25 --reset-focus 320 515 0.35" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.005,0.06 FINGER_KV=$KV HAND_OFFSET=4,1 FINGER_GRIP=1,2.91,0.6 FINGER_STOP=20,12,0.1 FINGER_SKIN=0.1,3 LITTLE_SPRING=0.06,15 OBJECT_PUSH=0.01,0.8,0.025,5,25 HAND_CONTEXT=1 NAME=new1_x WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=$((F+9000)) exec bash start_gap.sh > logs/new1_x.log 2>&1
