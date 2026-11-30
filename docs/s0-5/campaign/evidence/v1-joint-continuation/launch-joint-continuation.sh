#!/usr/bin/env bash
set -euo pipefail
R=${1:?Pass the original S0-5 experiment directory}
RESUME=${2:-"$R/train-v1/wm_1101_review.pt"}
HORIZON=${3:-8}
Q="$R/../TASK-REDESIGN-DCR012-01"
C="$R/contact-depth-3mm"
SOURCE="$R/dexgym-joint-3mm"
if [[ "$HORIZON" == 16 ]]; then SOURCE="$R/dexgym-joint-16"; fi
OUT="$R/train-v1-joint-3mm"
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
exec 9>"$R/joint-training.lock"
flock -n 9
cd "$SOURCE"
export PYTHONPATH="$SOURCE/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MODEL=source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml
LOG="$R/joint-training.log"
printf '\nLaunch %s from %s using %s\n' "$(date -Is)" "$RESUME" "$(git rev-parse HEAD)" >> "$LOG"
"$PY" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_train \
  --model "$MODEL" --catalog "$R/frame-catalog/train" --validation "$R/frame-catalog/validation" \
  --library "$C/s05-geometry-bounded.so" --preflight-receipt "$C/preflight-3mm/receipt.json" \
  --envs 4096 --workers 8 --output "$OUT" --dashboard "$R/dashboard" --resume "$RESUME" \
  --joint-continuation --wm-only-through 1101 --max-penetration-mm 3 --imagination-horizon "$HORIZON" \
  --wm-velocity-weight 1.5 --fixed-target-fraction .4 >> "$LOG" 2>&1 &
PID=$!
printf '%s\n' "$PID" > "$R/joint-training.pid"
"$PY" -u scripts/s0_5_campaign_dashboard/observe_v1.py \
  --root "$R" --pid "$PID" --log "$LOG" --run-dir "$OUT" --envs 4096 --training \
  >> "$R/joint-observer.log" 2>&1 9>&- &
STATUS=0
wait "$PID" || STATUS=$?
printf '{"pid":%s,"exit_code":%s,"ended_at":"%s"}\n' "$PID" "$STATUS" "$(date -Is)" \
  >> "$R/joint-training-exits.jsonl"
exit "$STATUS"
