# new1_r: from new1_q@29000 (fixed 26, real 17, grip 19 of 32) with a quarter of the policy's learning rate, everything else as new1_q.
# Why: at the full rate the tests go up and down from checkpoint to checkpoint without getting better (new1_q fixed 26, 25, 19; real 17, 15, 18; grip 19, 14, 12), while the mean of the weights of 28000, 29000
# and 30000 did as well as the best of them everywhere (26, 21, 20): the steps are too large. Earlier fine tuning (gt13, gt14) used 0.25 and 0.2.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=29000; C=$R/new1_q/checkpoint_$F.pt; [ -s $C ] && [ ! -e $R/new1_r ] || { echo "no $C or new1_r exists"; exit 3; }
P=$(pgrep -f "runs/new1_[q] --iterations"); [ -z "$P" ] || { echo "stopping new1_q: $P"; kill $P; for i in $(seq 40); do kill -0 $P 2>/dev/null || break; sleep 2; done; }
while [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 500 ]; do sleep 2; done; sleep 3
EXTRA_ARGS="--actor-lr-scale 0.25" MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.01,0.11 FINGER_STOP=20,12,0.1 HAND_CONTEXT=1 NAME=new1_r WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_r.log 2>&1
