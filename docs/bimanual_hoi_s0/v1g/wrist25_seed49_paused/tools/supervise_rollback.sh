#!/usr/bin/env bash
set -euo pipefail
work=$1
run=$2
lock=$3
cd "$work"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
pkg=dexgym.tasks.direct.bimanual_hoi_s0.supermimic
stage() {
    printf '%s %s\n' "$1" "$(date -Iseconds)" > "$run/status.tmp"
    mv "$run/status.tmp" "$run/status"
}
trap 'rc=$?; if ((rc)); then printf "failed %s %s\n" "$rc" "$(date -Iseconds)" > "$run/failure"; fi' EXIT
stage waiting_gpu
exec 9>>"$lock"
flock -w 120 9
while :; do
    if test -f "$run/learner/rollback_pending.json"; then
        stage rollback
        bash scripts/supermimic/host.sh -m "$pkg.v1g_campaign" --rollback "$run/learner" >> "$run/training.log" 2>&1
    fi
    stage training
    if bash scripts/supermimic/host.sh -m "$pkg.v1g_train" --resume latest --campaign \
        --seed 49 --iterations 60000 --evaluation-interval 3000 --reference "$run/input/reference.npz" \
        --qualification "$run/input/rsi_qualification.json" --output "$run/learner" >> "$run/training.log" 2>&1
    then
        break
    else
        rc=$?
        if [ "$rc" -ne 75 ] || ! test -f "$run/learner/rollback_pending.json"; then
            exit "$rc"
        fi
    fi
done
if python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(0 if p.is_file() and json.loads(p.read_text())["status"] == "COMPLETE" else 1)' "$run/learner/final_1g/evaluation.json"; then
    stage evaluated
else
    stage paused
fi
