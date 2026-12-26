# [RUN=new1_k1] source env.sh: the environment of a training run (default new1_k1, the from-zero run of start_base.sh) for offline work on this 5090 machine.
# Reads RUN.args; leaves out what only the training machine or the physics needs. Nothing here writes to a run directory.
here_s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$here_s/../../.."
export TRAJ=${TRAJ:-new1} CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
source scripts/bimanual_hoi_s0/cube1_wristobs/env.sh
export RUN=${RUN:-new1_k1}
while IFS= read -r line; do
  case "$line" in
    *REPLAY*|*SCRATCH*|*_ROOT=*|*OVERLAY*|*PYTHON*|*CLOCKS*|*CAPTURE_ARENA*|*LIGHT*|*RESET_BANK=*) continue ;;
    DEXGYM_*) export "$line" ;;
  esac
done < "$ART/runs/$RUN.args"
export DEXGYM_RESET_BANK=$PWD/$ART/banks/train_a.npz
export CPATH=/usr/include/python3.12:/usr/include:/usr/include/x86_64-linux-gnu
export SPEED_CACHE=${SPEED_CACHE:-$HOME/.cache/dexgym_speedup}
export TORCHINDUCTOR_CACHE_DIR=$SPEED_CACHE/inductor TRITON_CACHE_DIR=$SPEED_CACHE/triton WARP_CACHE_PATH=$SPEED_CACHE/warp TORCHINDUCTOR_COMPILE_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$WARP_CACHE_PATH"
py() { nice -n 10 bash scripts/supermimic/host.sh "$@"; }
