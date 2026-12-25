# mass.sh OUTNAME ACTOR... [-- options]: mass_exam.py on card 1 beside the training.  REF and ARCH as in env.sh, must fit the policies.
# Runs in remote.sh: REF=turn ARCH=robot bash remote.sh bash mass.sh ...
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."
source "$here/robot_hand.sh"; source "$here/env.sh"
export DEXGYM_COMMAND_DELAY_PROB=0 DEXGYM_ARM_SPREAD=0.4 DEXGYM_SENSING_NOISE=1 DEXGYM_DOMAIN_MASS=0.2 DEXGYM_DOMAIN_DAMPING=0.3 DEXGYM_BLOCK_EDGES=$BLOCK_EDGES
if [ "${PLAIN:-0}" = 1 ]; then unset DEXGYM_BLOCK_EDGES; export DEXGYM_DOMAIN_STIFFNESS=0 DEXGYM_DOMAIN_FRICTION_FACTORS=0.4286,0.7143
else source "$here/../cube1_wristobs/gaps.sh"; fi
unset DEXGYM_WM_HAND_CONTEXT DEXGYM_OBJECT_PUSH DEXGYM_WHOLE_HAND_STRENGTH
room=$(sed -n 's/^DEXGYM_FINGER_ROOM=//p' "$(dirname "$2").args" 2> /dev/null); [ -z "$room" ] || export DEXGYM_FINGER_ROOM=$room   # how far the policy's fingers may leave the reference, as its training had it
out=$1; shift; export DEXGYM_CAPTURE_ARENA_GB=${ARENA:-5}; echo 1000 > /proc/self/oom_score_adj
exec 8> $TAKE6/tmp/mass.lock; flock 8
exec bash scripts/supermimic/host.sh "$here/mass_exam.py" artifacts/cube_take6/exams/mass_$out.json "$@"
