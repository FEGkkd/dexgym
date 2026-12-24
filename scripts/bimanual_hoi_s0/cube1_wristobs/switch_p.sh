# new1_p: new1_n from 30000 on with wider ranges. Decided before the test of 30000: below 18 of 32 in the group real (wide, partly unexplained errors) the ranges are widened again; it was 16 (new1_m@28000: 21,
# with the narrow measured ranges 13 and 16), and the robot is still harder than the measured simulation. Zero +-3 instead of +-2 deg, strength 0.3-1.1 instead of 0.4-1.1, joint friction 0.15-1.8 instead of
# 0.15-1.2 deg, lag 10-110 instead of 10-70 ms. Glove spring stays. Finger friction 0.25-0.55, masking and no finger thickness as chris set them.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=30000; C=$R/new1_n/checkpoint_$F.pt; [ -s $C ] && [ ! -e $R/new1_p ] || { echo "no $C or new1_p exists"; exit 3; }
P=$(pgrep -f "runs/new1_[n] --iterations"); [ -z "$P" ] || { echo "stopping new1_n: $P"; kill $P; for i in $(seq 40); do kill -0 $P 2>/dev/null || break; sleep 2; done; }
while [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 500 ]; do sleep 2; done; sleep 3
MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.01,0.11 HAND_CONTEXT=1 NAME=new1_p WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_p.log 2>&1
