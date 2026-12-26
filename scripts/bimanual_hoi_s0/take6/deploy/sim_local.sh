#!/usr/bin/env bash
# See sim_local.py.  Workstation, CPU only, low priority, frozen while the robot platform is in use.   sim_local.sh BUNDLE.npz OUT_DIR WORKERS CASES.json
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; T=$HOME/dexgym/worktrees; export LAB_CAND_DIR=${LAB_CAND_DIR:-$T/sim-align/artifacts/sim_align/lab/r3} LAB_HOME=$T/cube1-speedup/artifacts/cube_new1/exam/lab/home
export TRAJ=take6 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=$LAB_HOME/teleop_ws/src/whole_body_teleop/vendor/marvin/lib SPEED_LOCK=$HOME/.cache/dexgym_take6_robot_${LOCK:-0}.lock
exec "$T/cube1-speedup/scripts/bimanual_hoi_s0/speedup/guard.sh" taskset -c "${CPUS:-16-31}" nice -n 19 "$HOME/miniconda3/envs/manus_wuji_real/bin/python" "$here/sim_local.py" "$@"
