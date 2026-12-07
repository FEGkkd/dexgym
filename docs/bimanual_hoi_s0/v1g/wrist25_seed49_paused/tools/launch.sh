#!/usr/bin/env bash
set -euo pipefail
work=$1
run=$2
lock=$3
cd "$work"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
stage() {
    printf '%s %s\n' "$1" "$(date -Iseconds)" > "$run/status.tmp"
    mv "$run/status.tmp" "$run/status"
}
trap 'rc=$?; if ((rc)); then printf "failed %s %s\n" "$rc" "$(date -Iseconds)" > "$run/failure"; fi' EXIT
stage checking
CUDA_VISIBLE_DEVICES= bash scripts/supermimic/host.sh -m pytest -q \
    tests/bimanual_hoi_s0/test_v1g_contract.py tests/bimanual_hoi_s0/test_v1g_evaluate.py \
    tests/bimanual_hoi_s0/test_v1g_online_actor.py tests/bimanual_hoi_s0/test_v1f_online_engine.py \
    tests/bimanual_hoi_s0/test_online_evaluation.py >> "$run/tests.log" 2>&1
stage waiting_gpu
exec 9>>"$lock"
flock -w 120 9
stage training
resume=()
if test -f "$run/learner/latest_checkpoint.json"; then resume=(--resume latest); fi
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train \
    --campaign --seed 49 --iterations 60000 --evaluation-interval 3000 \
    --reference "$run/input/reference.npz" --qualification "$run/input/rsi_qualification.json" \
    --output "$run/learner" "${resume[@]}" >> "$run/training.log" 2>&1
if python - "$run/learner/final_1g/evaluation.json" <<'VG_DONE'
import json,sys
from pathlib import Path
file = Path(sys.argv[1])
sys.exit(0 if file.is_file() and json.loads(file.read_text())["status"] == "COMPLETE" else 1)
VG_DONE
then
    stage evaluated
else
    stage paused
fi
