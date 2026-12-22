# Candidate 3 (adjusted start) teacher: the new-clip teacher environment on the easy-start library.
# The clip is already 1.5x slowed, so no further time stretch.
here3="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo3="$(cd "$here3/../../.." && pwd)"
export NEWCLIP=b0e54379/000688_001144_easy LIBRARY=$repo3/artifacts/cube_easy3/library
source "$here3/../cube1_newclip/env.sh"
export DEXGYM_CUBE1_TIME_STRETCH=1
export Q=$repo3/artifacts/cube_easy3/qualify/rsi_qualification.json
