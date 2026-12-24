# new1_s: comparison branch, new1_r from 32000 on with one change: FINGER_GRIP=1,2.36, one factor per episode on the friction of all fingers, i.e. 0.25-0.55 becomes 0.25-1.3.
# Why: the replays of the six robot runs fit best with 2 to 3 times the friction chris measured by tilting (mean difference of the turn 34 -> 22 deg). The high friction stands in for the glove holding on to the block;
# the measurement is not wrong. Agreed with the coordinator 2026-12-24 08:05 as an experiment only: the main line stays at new1_r@32000 and can go on from there; not to be installed; chris decides.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=32000; C=$R/new1_r/checkpoint_$F.pt; [ ! -e $R/new1_s ] || { echo "new1_s exists"; exit 3; }
while [ ! -s $C ]; do pgrep -f "runs/new1_[r] --iterations" > /dev/null || { echo "new1_r is gone before $F"; exit 4; }; sleep 5; done
a=0; while b=$(stat -c %s $C); [ "$a" != "$b" ]; do a=$b; sleep 6; done   # written completely
P=$(pgrep -f "runs/new1_[r] --iterations"); [ -z "$P" ] || { echo "stopping new1_r at $F: $P"; kill $P; for i in $(seq 40); do kill -0 $P 2>/dev/null || break; sleep 2; done; }
while [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 500 ]; do sleep 2; done; sleep 3
EXTRA_ARGS="--actor-lr-scale 0.25" MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.01,0.11 FINGER_GRIP=1,2.36 FINGER_STOP=20,12,0.1 HAND_CONTEXT=1 NAME=new1_s WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_s.log 2>&1
