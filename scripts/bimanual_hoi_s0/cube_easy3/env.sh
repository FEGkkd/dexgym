# Easy-start teachers: the new-clip teacher environment on one easy-start clip.
# EASY=easy3: candidate 3, adjusted start.  EASY=new1: station clip 0fa188a9/001722_002318 from frame 605 (chris 2026-12-23).
# EASY_APPROACH: direction from which a person brings the cube in (reference frame, default straight above).
# EASY_EXTRA_HOLD: extra repeats of frame 0 in front of the clip (build_reference.py).
# The clips are already 1.5x slowed, so no further time stretch.
here3="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo3="$(cd "$here3/../../.." && pwd)"
export EASY=${EASY:-easy3}
case $EASY in
  easy3) export NEWCLIP=b0e54379/000688_001144_easy ;;
  new1) export NEWCLIP=0fa188a9/000605_000995_easy EASY_APPROACH=0.354,0.354,0.866 EASY_EXTRA_HOLD=10 ;;  # cube comes in 30 deg off the vertical
  *) echo "unknown EASY=$EASY" >&2; exit 2 ;;
esac
export ART=artifacts/cube_$EASY; export LIBRARY=$repo3/$ART/library
source "$here3/../cube1_newclip/env.sh"
export DEXGYM_CUBE1_TIME_STRETCH=1
export Q=$repo3/$ART/qualify/rsi_qualification.json
