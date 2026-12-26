# source robot_hand.sh: the hand, localisation and disturbance settings of the block-turning policy that runs on the robot, part 1 of
# cube1_wristobs/SIM2REAL_SETTINGS.md on branch claude/project-thread-vqa7qm (the only source; look at its git log now and then).  Finger strength is still being
# measured there; until then the range of the installed policy.  The block is the same one as in that task.
# Read by ../cube1_wristobs/train.sh (REAL=1 GAPS=1) and gaps.sh.  SYNCED: last look.
SYNCED="2026-12-26 02:47 13f25b73"   # finger delay and joint friction as measured by the simulation-alignment thread (until then 0.005,0.06 and 0.15,1.8)
export REAL=1 GAPS=1 MEASURED=1 HAND_CONTEXT=1 FINGER_ZERO=-3,3 FINGER_STIFFNESS=${FINGER_STIFFNESS:-0.3,1.5} JOINT_FRICTION=${JOINT_FRICTION:-0.15,2.2} FINGER_LAG=${FINGER_LAG:-0,0.025} \
  FINGER_KV=$(cat "$(dirname "${BASH_SOURCE[0]}")/../cube1_wristobs/deploy/finger_kv.txt") HAND_OFFSET=${HAND_OFFSET:-4,1} FINGER_GRIP=0.8,1.2,1 FINGER_STOP=20,12,0.1,11.46 ARM_DEAD=3,5 \
  FINGER_SKIN=0.1,3 SKIN_RANGE=0.1,3,0.9,1 GLOVE_MM=${GLOVE_MM:-0,3} SPRING_SPREAD=0.3,4 LITTLE_SPRING=0.06,15 BLOCK_EDGES=-0.5,0,-0.5,0 \
  VISION_RANGES=0.84,1.2,0,2,2 OBJECT_PUSH=0.01,0.8,0.025,5,25
