#!/usr/bin/env bash
set -euo pipefail
work=$1
run=$2
lock=$3
cd "$work"
mkdir -p "$run/paused_review"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/paused_review/exit_code"' EXIT
for i in $(seq 1 180); do
    if grep -q '^paused ' "$run/status"; then break; fi
    if test -s "$run/failure"; then exit 2; fi
    sleep 1
done
grep -q '^paused ' "$run/status"
exec 9>>"$lock"
flock -w 120 9
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=/dev/shm/dexgym-v1f-seed49-runtime312
bash scripts/supermimic/host.sh "$run/tools/evaluate_paused.py" "$run" > "$run/paused_review/evaluation.log" 2>&1
bash scripts/supermimic/host.sh "$run/tools/render_paused.py" "$run" > "$run/paused_review/render.log" 2>&1
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames:format=duration \
    -of json "$run/paused_review/media/v1g_wrist25_best_1g.mp4" > "$run/paused_review/media/ffprobe.json"
