#!/usr/bin/env bash
# The two-arm exam (MuJoCo on the CPU, the robot's inference code and arm controller) for a hands file, on the workstation.
# usage: [JOBS=14] [GROUP=main] [N=43] [SET='{"key": value}'] exam.sh TAG HANDS.npz POLICY...     POLICY = name of artifacts/sim_align/bundles/new1_POLICY_low.npz
# The programs are copies of the training machine's (artifacts/sim_align/two, not committed); the lab, the overlay and an actor file are read from the cube1-speedup clone.
# Frozen while the robot platform is in use (guard.sh of the speed-up study).
set -euo pipefail
tag=$1 hands=$(realpath "$2"); shift 2; me="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$(cd "$me/../../.." && pwd)/artifacts/sim_align"; mkdir -p "$A/out"; P=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
$P "$me/exam_cases.py" "$hands" "$A/out/$tag.json" "$@" "GROUP=${GROUP:-main}" "N=${N:-999}" "SET=${SET:-}"
cd /home/ubuntu/dexgym/worktrees/cube1-speedup; RUN=new1_z source scripts/bimanual_hoi_s0/speedup/env.sh; X=$PWD/$ART/exam
export TRAJ=new1 LAB_CAND_DIR=$X/lab/r3 LAB_HOME=$X/lab/home PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=0 LD_LIBRARY_PATH=$X/lab/home/teleop_ws/src/whole_body_teleop/vendor/marvin/lib DEXGYM_PHYSICS_RUNTIME_OVERLAY=${OVERLAY:-/dev/shm/dexgym-v1f-seed49-runtime312}
SPEED_LOCK=$HOME/.cache/dexgym_simalign.lock PART=stick scripts/bimanual_hoi_s0/speedup/guard.sh taskset -c "${CPUS:-16-31}" nice -n 19 bash scripts/supermimic/host.sh "$A/two/wrap.py" "$A/two/check_sim_hold.py" "$PWD/$ART/runs/new1_k1/checkpoint_10000.actor.pt" "$ART/deploy/new1_v_42000_low.npz" "$A/out/$tag" "${JOBS:-14}" "$A/out/$tag.json" > "$A/out/$tag.log" 2>&1 || { tail -n 5 "$A/out/$tag.log"; exit 1; }
tail -n 1 "$A/out/$tag.log"
