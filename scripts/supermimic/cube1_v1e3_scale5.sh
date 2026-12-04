#!/usr/bin/env bash
# Match the 10k scaling comparison with a third, approximately composition-matched, data release.
set -euo pipefail
output=$(realpath "$1")
manifest=$(realpath "$2")
cd "$(dirname "$0")/../.."
module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics
read -r variant short_every < <(python3 - "$output/scaling_registration.json" <<'PY'
import json, sys
protocol = json.load(open(sys.argv[1]))
print(protocol["selected_variant"], protocol["short_every"])
PY
)
bash scripts/supermimic/host.sh -m "$module.collection" --split-manifest "$manifest" --split train \
    --run-id 2 --num-envs 2048 --controls 1024 --shard-steps 64 --fractions 0.20,0.173,0.305,0.073,0.132,0.117 \
    --output "$output/d2_extra" > "$output/d2_extra.log" 2>&1

/usr/bin/time -v bash scripts/supermimic/host.sh -m "$module.train" \
    --train "$output/d0_train" "$output/d1_extra" "$output/d2_extra" \
    --development "$output/development" --output "$output/scale_5m_10k" --variant "$variant" \
    --batch 1024 --lr 0.0002 --updates 10000 --eval-interval 500 --eval-windows 1024 \
    --short-every "$short_every" --plateau-patience 4 --continue-with-more-data \
    --resume "$output/matched_$variant/wm_05000.pt" > "$output/scale_5m_10k.log" 2>&1
