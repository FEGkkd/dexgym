#!/usr/bin/env bash
# Produce separate blind-support, independent review, and measured visualization artifacts.
set -euo pipefail
root=$(realpath "$1")
manifest=$(realpath "$2")
review=$(realpath "$3")
cd "$(dirname "$0")/../.."
pkg=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics
run() { bash scripts/supermimic/host.sh -m "$pkg.$1" "${@:2}"; }
cpu() { CUDA_VISIBLE_DEVICES='' run "$@"; }

if [[ -f $root/paired_qualification_extension/paired_response_report.json && ! -f $root/independent_extension/qualification.json ]]; then
    read -r primary checkpoint < <(python3 - "$root/independent_lock.json" <<'PY'
import json
from pathlib import Path
import sys
data = json.loads(Path(sys.argv[1]).read_text())
name = data["primary"]
print(name, data["candidates"][name]["checkpoint"]["path"])
PY
)
    run qualification freeze --registration "$root/extension_lock.json" --manifest "$manifest" \
        --replay "$root/qualification" --contact-data "$root/paired_qualification_extension" \
        --primary "$primary" --candidate "$primary=$checkpoint" --split qualification --count 512 --seed 58204 \
        --no-default-historical > "$root/extension_freeze.log" 2>&1
    run qualification evaluate --registration "$root/extension_lock.json" --output "$root/independent_extension" \
        --batch-size 160 > "$root/extension_evaluate.log" 2>&1
fi

cpu targeted_evaluation --cohort "unseen_stage=$root/independent" \
    --cohort "same_stage=$root/independent_same_stage" --cohort "historical=$root/historical_regression" \
    --output "$root/targeted_metrics" > "$root/targeted_metrics.log" 2>&1
charts=()
for arm in A B C D; do
    charts+=(--training "E4-$arm=$root/E4-$arm/train.jsonl" --coverage "E4-$arm=$root/E4-$arm/sampling_05000.json")
done
cpu targeted_figures figures --evaluation "$root/targeted_metrics/targeted_evaluation.json" \
    "${charts[@]}" --output "$root/figures" > "$root/figures.log" 2>&1
MUJOCO_GL=egl cpu targeted_figures video --qualification "$root/independent" \
    --output "$root/video" > "$root/video.log" 2>&1

initial=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidates"]["d0_14k"]["checkpoint"]["path"])' "$root/independent_lock.json")
review_args=(--split-manifest "$manifest" --initial "$initial"
             --pairs "$root/paired_pilot2" --pairs "$root/paired_train"
             --pairs "$root/paired_development" --pairs "$root/paired_qualification"
             --evaluation "$root/independent" --model A=e4a --model B=e4b --model C=e4c --model D=e4d
             --state-sufficiency "$root/state_warp" --r0 "$root/independent/usefulness")
for arm in A B C D; do
    review_args+=(--arm "$arm=$root/E4-$arm")
done
if [[ -f $root/independent_extension/qualification.json ]]; then
    review_args+=(--pool-gradients "$root/independent" --pool-gradients "$root/independent_extension")
fi
CUDA_VISIBLE_DEVICES='' bash scripts/supermimic/host.sh "$review" "${review_args[@]}" \
    --out "$root/independent_e4_review.json" > "$root/independent_e4_review.log" 2>&1
