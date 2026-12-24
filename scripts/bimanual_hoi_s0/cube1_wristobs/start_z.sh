# start_z.sh RUN ITER [CARD] [NAME]: back to the measured finger friction (chris 2026-12-24 16:20: the real friction is only 0.3 to 0.5): 0.25-0.55 per finger times a common factor 0.8 to 1.2 (0.2 to 0.66).
# new1_x@41000, trained up to 1.6, stuck in the robot's first turn twice (16:09, 16:11) and does the same in the simulation at 0.7 x friction (17 of 32; new1_s@39000, which passes on the robot, 28 of 32).
# Late starts that already went wrong and actor rate 0.5 as in start_y.sh, everything else as new1_v.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; N=${4:-new1_z}; W=${1:?RUN}; F=${2:?ITERATION}; C=$R/$W/checkpoint_$F.pt; [ -s $C ] || exit 2; [ ! -e $R/${N} ] || { echo "${N} exists"; exit 3; }
G=${3:-0}; GRIP=${GRIP:-0.8,1.2,1}
B=/DATA/dexgym/wristobs/tmp/hard_a.npz; [ -s $B ] || { echo "no $B: run hard_bank.py"; exit 5; }; grep -q BANK_PROB code/scripts/bimanual_hoi_s0/cube1_wristobs/train.sh || { echo "train.sh does not know BANK yet: run sync.sh first"; exit 6; }
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $G is busy"; exit 4; }
KV=$(cat code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/finger_kv.txt)
BANK=$B BANK_PROB=0.4 CARD=$G EXTRA_ARGS="--actor-lr-scale ${LR:-0.5} --reset-focus 270 515 0.35" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.005,0.06 FINGER_KV=$KV HAND_OFFSET=4,1 FINGER_GRIP=$GRIP FINGER_STOP=20,12,0.1 FINGER_SKIN=0.1,3 LITTLE_SPRING=0.06,15 OBJECT_PUSH=0.01,0.8,0.025,5,25 HAND_CONTEXT=1 NAME=${N} WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=$((F+9000)) exec bash start_gap.sh > logs/${N}.log 2>&1
