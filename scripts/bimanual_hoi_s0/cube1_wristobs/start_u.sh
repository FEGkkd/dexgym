# new1_u: new1_t started again from new1_s@39000 with what the two robot runs of 2026-12-24 showed on top (chris 13:18: 3 mm soft layer, and what else is missing):
# (new1_t: the same policy leaves the block a face behind in 4, 11 and 33 of 64 runs at 1, 2 and 3 x the finger friction, and falls behind from about 7 s on. Three changes, nothing else:
# --reset-focus 330 640 0.3: 30 % of the starts between 6.8 and 13 s; ROT_LIMIT 30 -> 45: an attempt goes on until the block is 45 deg off, so the policy also learns to come back from the 20 to 40 deg
# seen on the robot; FINGER_GRIP=1,2.36,0.6: the same friction range as before (0.25 to 1.3), sticky hands drawn more often.
# FINGER_SKIN 2 -> 3 mm. LITTLE_SPRING: the glove holds both little fingers back sideways (robot 3.1 deg rms off the command, simulation 1.5). OBJECT_PUSH torque 0.010 -> 0.025 Nm, force 0.6 -> 0.8 N:
# at 8.2-8.6 s, when only the right hand holds the block, its free end sinks by 2 cm in both robot runs and in 0 of 95 simulated ones; no single property of the hand or the block brings that about
# (mass to 210 g, strength x 0.35, friction x 0.6, soft layer), only 3 x friction in 14 of 55. 0.027 Nm is the block's weight on a lever of 4 cm.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=39000; C=$R/new1_s/checkpoint_$F.pt; [ ! -e $R/new1_u ] || { echo "new1_u exists"; exit 3; }
[ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card 0 is busy"; exit 4; }
EXTRA_ARGS="--actor-lr-scale 0.25 --reset-focus 330 640 0.3" ROT_LIMIT=45 MEASURED=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=0.3,1.1 JOINT_FRICTION=0.15,1.8 FINGER_LAG=0.01,0.11 FINGER_GRIP=1,2.36,0.6 FINGER_STOP=20,12,0.1 FINGER_SKIN=0.1,3 LITTLE_SPRING=0.06,15 OBJECT_PUSH=0.01,0.8,0.025,5,25 HAND_CONTEXT=1 NAME=new1_u WARM=/DATA/dexgym/wristobs/$C WMO=$((F+300)) GAP_RAMP=0,1 END=49000 exec bash start_gap.sh > logs/new1_u.log 2>&1
