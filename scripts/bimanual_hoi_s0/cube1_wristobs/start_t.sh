# new1_t: new1_s from 39000 on, aimed at the part where the block stalled in both robot runs of 2026-12-24 (13:06 and 13:09; it stops turning at about 11.5 s). In the simulation the same policy
# leaves the block a face behind in 4, 11 and 33 of 64 runs at 1, 2 and 3 x the finger friction, and falls behind from about 7 s on. Three changes, nothing else:
# --reset-focus 330 640 0.3: 30 % of the starts between 6.8 and 13 s; ROT_LIMIT 30 -> 45: an attempt goes on until the block is 45 deg off, so the policy also learns to come back from the 20 to 40 deg
# seen on the robot; FINGER_GRIP=1,2.36,0.6: the same friction range as before (0.25 to 1.3), sticky hands drawn more often.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=39000; C=$R/new1_s/checkpoint_$F.pt; [ ! -e $R/new1_t ] || { echo "new1_t exists"; exit 3; }
[ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card 0 is busy"; exit 4; }
EXTRA_ARGS="--actor-lr-scale 0.25 --reset-focus 330 640 0.3" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.01,0.11 FINGER_GRIP=1,2.36,0.6 FINGER_STOP=20,12,0.1 HAND_CONTEXT=1 NAME=new1_t WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=45000 exec bash start_gap.sh > logs/new1_t.log 2>&1
