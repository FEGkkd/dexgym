# check_bank.sh RUN BANK.npz ACTOR.actor.pt [KIND]: check_bank.py with the settings of RUN (its .args), on card 1 beside a training.  Training machine, through remote.sh: REF=heldcalm ARCH=B bash remote.sh bash check_bank.sh ...
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../.."; run=$1; shift
source "$here/env.sh"
while IFS= read -r l; do case "$l" in *RAMP=*|*FUSED*|*WM_*|*RESET_BANK*|*ARENA*|*SCRATCH*|*ROOT=*|*OVERLAY*|*PYTHON*|*CLOCKS*|*LIGHT*|*REPLAY*) ;; DEXGYM_*=*) export "$l" ;; esac; done < artifacts/cube_take6/runs/$run.args
export ROT_LIMIT=$(grep -o "training-rotation-termination-deg [0-9.]*" artifacts/cube_take6/runs/$run.args | tail -1 | cut -d" " -f2) DEXGYM_CAPTURE_ARENA_GB=${ARENA:-5}; echo 1000 > /proc/self/oom_score_adj
exec 8> $TAKE6/tmp/mass.lock; flock 8
exec bash scripts/supermimic/host.sh "$here/check_bank.py" "$@"
