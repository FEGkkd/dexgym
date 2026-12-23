# new1_n: new1_m from its best checkpoint on, with the gaps as measured on the robot on 2026-12-24 (gaps.sh MEASURED=1): finger zero what is left after the correction in
# pose_core.py (+-2 deg instead of -1.5..4), joint friction 0.15-1.2 instead of 0.3-1.8 deg, finger lag 10-70 instead of 10-120 ms, strength 0.4-1.1 instead of 0.3-0.8,
# new: glove and cables pull the finger roots towards 15 deg. Unchanged: friction 0.25-0.55, masking, soft skin, motor limit, disturbances. usage: FROM=29000 switch_n.sh
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=${FROM:?}; C=$R/new1_m/checkpoint_$F.pt; [ -s $C ] && [ ! -e $R/new1_n ] || { echo "no $C or new1_n exists"; exit 3; }
P=$(pgrep -f "runs/new1_[m] --iterations"); [ -z "$P" ] || { echo "stopping new1_m: $P"; kill $P; for i in $(seq 40); do kill -0 $P 2>/dev/null || break; sleep 2; done; }
while [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 500 ]; do sleep 2; done; sleep 3
MEASURED=1 HAND_CONTEXT=1 NAME=new1_n WARM=/DATA/dexgym/wristobs/$C WMO=$((F+400)) GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_n.log 2>&1
