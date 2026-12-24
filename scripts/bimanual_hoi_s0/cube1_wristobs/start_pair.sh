# start_pair.sh now|narrow [CARD]: two comparison runs from new1_v@42000 with more weight on 5.8 to 13 s (reference frames 281 to 640). They differ only in the ranges:
# "now" = those of new1_z, "narrow" = NARROW=1 of gaps.sh. 2000 iterations after 300 for the world model, about 50 min on one card. Only with chris's yes (trainings are paused since 2026-12-24 16:49).
# Compare at 43300 and 44300 with checkpoint_42000: exam_robot.sh at 0.7 and 1 x friction (64 runs each) and the weak-finger set of study_20261224/m2/c.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; case $1 in now) N=new1_pa; X=0;; narrow) N=new1_pb; X=1;; *) exit 1;; esac
F=42000; C=$R/new1_v/checkpoint_$F.pt; [ -s $C ] || exit 2; [ ! -e $R/$N ] || { echo "$N exists"; exit 3; }
G=${2:-0}; [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $G is busy"; exit 4; }
B=/DATA/dexgym/wristobs/tmp/hard_a.npz; [ -s $B ] || exit 5; grep -q NARROW code/scripts/bimanual_hoi_s0/cube1_wristobs/gaps.sh || { echo "run sync.sh first"; exit 6; }
KV=$(cat code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/finger_kv.txt)
NARROW=$X BANK=$B BANK_PROB=0.2 CARD=$G EXTRA_ARGS="--actor-lr-scale 0.5 --reset-focus 281 640 0.6" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.005,0.06 FINGER_KV=$KV HAND_OFFSET=4,1 FINGER_GRIP=0.8,1.2,1 FINGER_STOP=20,12,0.1 FINGER_SKIN=0.1,3 LITTLE_SPRING=0.06,15 OBJECT_PUSH=0.01,0.8,0.025,5,25 HAND_CONTEXT=1 NAME=$N WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=$((F+2300)) exec bash start_gap.sh > logs/$N.log 2>&1
