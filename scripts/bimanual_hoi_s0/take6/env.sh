# take6 (chris 2026-12-24): left hand alone, both hands, right hand alone, on the observation that runs on the real robot
# (1199 wrist-frame columns, live camera tracking of the block).  source env.sh after setting
# REF=turn   the retargeted recording with a simulated left hand in its opening turn, slowed 1.5x (1276 frames)
# REF=held   the same block path and clock; working hands as a policy really held the block (build_reference.py)
# REF=paced  the retargeted recording, slower only where a wrist is faster than the arms can follow (pace_reference.py)
# REF=heldpaced  held, slowed the same way
# REF=heldhold  heldpaced, and the last pose kept for 1.5 s
# REF=heldspin  heldpaced, and slower too where the fingers turn the block faster than 0.6 rad/s
# REF=heldcalm  heldspin without its shaking: wrists, block and fingers smoothed together over 0.1 s
# ARCH=B     one actor branch per hand, its role in the observation, the block's result teaches only working hands
# ARCH=old   one network for both hands
# ARCH=robot version 1 (chris, 2026-12-24): exactly the training task of the block-turning policy that runs on the robot, trained with
#            ../cube1_wristobs/train.sh TRAJ=take6: one network, no per-hand engagement in the rewards
here_t="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo_t="$(cd "$here_t/../../.." && pwd)"
export REF=${REF:-held} ARCH=${ARCH:-B} GT=0 LIBRARY=$repo_t/artifacts/station_db
case $REF in turn) export NEWCLIP=9cf0f33a/take6_turn; stretch=1.5 ;; held) export NEWCLIP=9cf0f33a/take6_held; stretch=1 ;; paced) export NEWCLIP=9cf0f33a/take6_paced; stretch=1 ;; heldpaced) export NEWCLIP=9cf0f33a/take6_heldpaced; stretch=1 ;; heldhold) export NEWCLIP=9cf0f33a/take6_heldhold; stretch=1 ;; heldspin) export NEWCLIP=9cf0f33a/take6_heldspin; stretch=1 ;; heldcalm) export NEWCLIP=9cf0f33a/take6_heldcalm; stretch=1 ;; *) echo "REF?" >&2; exit 2 ;; esac
source "$here_t/../cube1_newclip/env.sh"
export DEXGYM_CUBE1_TIME_STRETCH=$stretch Q=$repo_t/artifacts/cube_take6/qualify_$REF/rsi_qualification.json
export DEXGYM_WRIST_OBS=1 DEXGYM_START_HOLD=10 DEXGYM_HAND_ENGAGEMENT=1
case $ARCH in B) export DEXGYM_HAND_BRANCHES=1 DEXGYM_ROLE_CREDIT=1 ;; old) unset DEXGYM_HAND_BRANCHES DEXGYM_ROLE_CREDIT ;;
  robot) unset DEXGYM_HAND_BRANCHES DEXGYM_ROLE_CREDIT DEXGYM_HAND_ENGAGEMENT ;; *) echo "ARCH?" >&2; exit 2 ;; esac
# Camera tracking as measured on the robot (cube1_wristobs/gaps.sh, NARROW=1): 30 to 60 pictures a second, 20 to 60 ms late, no losses.
export DEXGYM_VISION_CUBE=1 DEXGYM_VISION_RANGES=0.84,1.67,0,0.7,1 DEXGYM_BAD_FRAMES=0 DEXGYM_SPIN_ERROR=0,0,5 DEXGYM_GT_OBJECT_DELAY=1,3,1
