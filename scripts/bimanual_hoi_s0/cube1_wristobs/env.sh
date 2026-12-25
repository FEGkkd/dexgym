# Teacher with the 1199-column wrist-frame observation (DEXGYM_WRIST_OBS=1).
# TRAJ=no32: the gt16 trajectory, clip 3456ebf3/002030_002401 at 1.5x duration (934 controls).
# TRAJ=new1: easy-start clip "new 1" (chris, 2026-12-23), already 1.5x slowed, 705 frames; prepared by ../cube_easy3 (EASY=new1).
# TRAJ=take6: left hand alone, both hands, right hand alone (chris, 2026-12-24), clip 9cf0f33a/take6_turn at 1.5x duration (1275 controls).
# TRAJ=take6held: the same block path and clock, working hands as a policy really held the block (../take6/build_reference.py).
# TRAJ=take6paced: take6, slower only where a wrist is faster than the arms can follow (../take6/pace_reference.py), 1547 controls.
# TRAJ=take6heldpaced: take6held slowed the same way, 1630 controls.
# TRAJ=take6heldspin: take6held slower where the wrists or the turn of the block in the fingers are fast.
# TRAJ=take6heldhold: take6heldpaced with the last pose kept for 1.5 s, 1705 controls.
# TRAJ=new1s: new1 with the parts slowed that need more than 90 % of the arm speed cap (slow_clip.py, 2026-12-25).
# TRAJ=new1m: new1 with its own timing and only the wrist path smoothed as in the robot package (slow_clip.py 99 m smooth, 2026-12-25).
# Response, arm and joint limits as in ../cube1_newclip/env.sh.
here_w="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo_w="$(cd "$here_w/../../.." && pwd)"
export TRAJ=${TRAJ:-no32} GT=0
case $TRAJ in
  no32) export ART=artifacts/cube1_wristobs NEWCLIP=3456ebf3/002030_002401; stretch=1.5 ;;
  new1) export ART=artifacts/cube_new1 NEWCLIP=0fa188a9/000605_000995_easy EASY_APPROACH=0.354,0.354,0.866; stretch=1 ;;
  take6) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_turn; stretch=1.5 ;;
  take6held) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_held; stretch=1 ;;
  take6paced) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_paced; stretch=1 ;;
  take6heldpaced) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_heldpaced; stretch=1 ;;
  take6heldhold) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_heldhold; stretch=1 ;;
  take6heldspin) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_heldspin; stretch=1 ;;
  take6heldcalm) export ART=artifacts/cube_take6 NEWCLIP=9cf0f33a/take6_heldcalm; stretch=1 ;;
  new1s) export ART=artifacts/cube_new1s NEWCLIP=0fa188a9/000605_000995_slow EASY_APPROACH=0.354,0.354,0.866; stretch=1 ;;
  new1m) export ART=artifacts/cube_new1m NEWCLIP=0fa188a9/000605_000995_smooth EASY_APPROACH=0.354,0.354,0.866; stretch=1 ;;
  *) echo "unknown TRAJ=$TRAJ" >&2; exit 2 ;;
esac
export LIBRARY=$repo_w/$ART/library
[[ $TRAJ != take6* ]] || export LIBRARY=$repo_w/artifacts/station_db
source "$here_w/../cube1_newclip/env.sh"
export DEXGYM_CUBE1_TIME_STRETCH=$stretch Q=$repo_w/$ART/qualify$(case $TRAJ in take6held) echo _held ;; take6paced) echo _paced ;; take6heldpaced) echo _heldpaced ;; take6heldhold) echo _heldhold ;; take6heldspin) echo _heldspin ;; take6heldcalm) echo _heldcalm ;; esac)/rsi_qualification.json
export DEXGYM_WRIST_OBS=1 DEXGYM_START_HOLD=10
[[ $TRAJ != new1* ]] || export DEXGYM_VISION_CUBE=${DEXGYM_VISION_CUBE-1}  # live camera tracking: rate, drift, bad frames, losses
# take6 starts with the ranges measured on the robot (gaps.sh, NARROW=1): 30 to 60 pictures a second, 20 to 60 ms late, no losses.
[[ $TRAJ != take6* ]] || export DEXGYM_VISION_CUBE=1 DEXGYM_VISION_RANGES=0.84,1.67,0,0.7,1 DEXGYM_BAD_FRAMES=0 DEXGYM_SPIN_ERROR=0,0,5 DEXGYM_GT_OBJECT_DELAY=1,3,1
