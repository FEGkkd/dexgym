# Teacher with the 1199-column wrist-frame observation (DEXGYM_WRIST_OBS=1).
# TRAJ=no32: the gt16 trajectory, clip 3456ebf3/002030_002401 at 1.5x duration (934 controls).
# TRAJ=new1: easy-start clip "new 1" (chris, 2026-12-23), already 1.5x slowed, 705 frames; prepared by ../cube_easy3 (EASY=new1).
# TRAJ=new1s: new1 with the parts slowed that need more than 90 % of the arm speed cap (slow_clip.py, 2026-12-25).
# TRAJ=new1m: new1 with its own timing and only the wrist path smoothed as in the robot package (slow_clip.py 99 m smooth, 2026-12-25).
# Response, arm and joint limits as in ../cube1_newclip/env.sh.
here_w="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo_w="$(cd "$here_w/../../.." && pwd)"
export TRAJ=${TRAJ:-no32} GT=0
case $TRAJ in
  no32) export ART=artifacts/cube1_wristobs NEWCLIP=3456ebf3/002030_002401; stretch=1.5 ;;
  new1) export ART=artifacts/cube_new1 NEWCLIP=0fa188a9/000605_000995_easy EASY_APPROACH=0.354,0.354,0.866; stretch=1 ;;
  new1s) export ART=artifacts/cube_new1s NEWCLIP=0fa188a9/000605_000995_slow EASY_APPROACH=0.354,0.354,0.866; stretch=1 ;;
  new1m) export ART=artifacts/cube_new1m NEWCLIP=0fa188a9/000605_000995_smooth EASY_APPROACH=0.354,0.354,0.866; stretch=1 ;;
  *) echo "unknown TRAJ=$TRAJ" >&2; exit 2 ;;
esac
export LIBRARY=$repo_w/$ART/library
source "$here_w/../cube1_newclip/env.sh"
export DEXGYM_CUBE1_TIME_STRETCH=$stretch Q=$repo_w/$ART/qualify/rsi_qualification.json
export DEXGYM_WRIST_OBS=1 DEXGYM_START_HOLD=10
[[ $TRAJ != new1* ]] || export DEXGYM_VISION_CUBE=${DEXGYM_VISION_CUBE-1}  # live camera tracking: rate, drift, bad frames, losses
