# new1_q: from new1_m@28000 (best over all groups so far: fixed 25, real 21, grip 15 of 32) with the wide ranges of new1_p plus the robot's finger stop as a training rule.
# Why: 16 of 32 runs of new1_p@31000 ended at 3.9 s because the block pushes the right ring finger sideways more than 20 deg off its command; the robot stops there too
# (runs 21:02 and 22:18 of 2026-12-23) but the training never did. FINGER_STOP=20,12,0.1: attempt fails at 20 deg, small cost from 12 deg on.
# Finger friction 0.25-0.55, masking and no finger thickness as chris set them.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=28000; C=$R/new1_m/checkpoint_$F.pt; [ -s $C ] && [ ! -e $R/new1_q ] || { echo "no $C or new1_q exists"; exit 3; }
P=$(pgrep -f "runs/new1_[p] --iterations"); [ -z "$P" ] || { echo "stopping new1_p: $P"; kill $P; for i in $(seq 40); do kill -0 $P 2>/dev/null || break; sleep 2; done; }
while [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 500 ]; do sleep 2; done; sleep 3
MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.01,0.11 FINGER_STOP=20,12,0.1 HAND_CONTEXT=1 NAME=new1_q WARM=/DATA/dexgym/wristobs/$C WMO=$((F+400)) GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_q.log 2>&1
