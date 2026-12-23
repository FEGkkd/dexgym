# Teacher with the 1199-column wrist-frame observation (DEXGYM_WRIST_OBS=1) on the gt16 trajectory: clip 3456ebf3/002030_002401
# at 1.5x duration (934 controls).  Response, arm and joint limits as in ../cube1_newclip/env.sh.
here_w="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo_w="$(cd "$here_w/../../.." && pwd)"
export NEWCLIP=3456ebf3/002030_002401 LIBRARY=$repo_w/artifacts/cube1_wristobs/library GT=0
source "$here_w/../cube1_newclip/env.sh"
export Q=$repo_w/artifacts/cube1_wristobs/qualify/rsi_qualification.json
export DEXGYM_WRIST_OBS=1 DEXGYM_START_HOLD=10
