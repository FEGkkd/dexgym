# start_base.sh NAME [CARD]: THE RECIPE from zero, one run, no later repairs (2026-12-25). Everything the robot runs of 2026-12-23 and -24 showed is in from the start or grows in once:
# iterations 500-4000 pushes and start errors, 1500-4000 the arm (dead time 60 to 120 ms, then lag), 2500-5500 the hand (zero, strength, joint friction, friction, lag, masking).
# Ranges: SIM2REAL_SETTINGS.md; the fitted hand (study_20261225, all runs of three policies) lies inside every one of them. Nothing here belongs to one clip: no reset focus, no warm start.
# For another clip: TRAJ (env.sh), its bank of start states and END. Without BANK=... train.sh takes the clip's hand-placed starts.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; N=${1:?name}; G=${2:-0}; [ ! -e $R/$N ] || { echo "$N exists"; exit 3; }
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { echo "card $G is busy"; exit 4; }
KV=$(cat code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/finger_kv.txt); s=scripts/bimanual_hoi_s0/cube1_wristobs
export TRAJ=${TRAJ:-new1} CARD=$G REAL=1 GAPS=1 MEASURED=1 HAND_CONTEXT=1 ROT_LIMIT=45 RAMP="500 4000" ARM_RAMP="1500 4000" GAP_RAMP=${GAP_RAMP:-2500,5500}
export ARM_DEAD=3,6 FINGER_STIFFNESS=${FINGER_STIFFNESS:-0.5,2.2} JOINT_FRICTION=${JOINT_FRICTION:-0.1,1.4} FINGER_ZERO=-2.5,2.5 FINGER_LAG=${FINGER_LAG:-0.005,0.06} FINGER_KV=$KV HAND_OFFSET=4,1 FINGER_GRIP=0.8,1.2,1 FINGER_STOP=20,12,0.1,11.46 \
 FINGER_SKIN=0.1,3 SKIN_RANGE=0.1,3,0.9,1 GLOVE_MM=0,3.5 SPRING_SPREAD=0.3,4 LITTLE_SPRING=0.06,15 BLOCK_EDGES=-0.5,0,-0.5,0 VISION_RANGES=${VISION_RANGES:-0.84,1.2,0,2,2} OBJECT_PUSH=0.01,0.8,0.025,5,25
cd code; exec bash $s/remote.sh bash $s/train.sh $N ${END:-17000} --adaptive-reset-fraction 0.6 --adaptive-reset-first-fraction 0.15 --adaptive-reset-bounds 0.2 0.3 --cube1-start-jitter 8 10 0.8 ${EXTRA_ARGS:-} > ../logs/$N.log 2>&1
