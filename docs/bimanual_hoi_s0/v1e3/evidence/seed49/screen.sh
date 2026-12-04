#!/usr/bin/env bash
set -euo pipefail
work=$1
output=$2
cd "$work"
module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.train
for config in 512:0.0002 1024:0.0001 1024:0.0002 1024:0.0004 2048:0.0002; do
    batch=${config%:*}
    lr=${config#*:}
    name="screen_${batch}_${lr}"
    set +e
    bash scripts/supermimic/host.sh -m "$module" --train "$output/d0_train" --development "$output/development" \
       --output "$output/$name" --variant d0 --batch "$batch" --lr "$lr" --updates 250 \
       --warmup-steps 50 --eval-interval 125 --checkpoints 250 --norm-samples 98304 --eval-windows 768 \
       > "$output/$name.log" 2>&1
    status=$?
    set -e
    echo "$status" > "$output/$name.exit"
done
echo 0 > "$output/train_screen.exit"
