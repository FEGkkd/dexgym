#!/usr/bin/env bash
set -euo pipefail
work=$1
output=$2
prior=$3
snapshot=$4
cd "$work"
train=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.train
qual=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.qualification
fit () {
    local run_name=$1 variant=$2
    shift 2
    printf '%s start %s\n' "$(date -Is)" "$run_name" >> "$output/matched_timeline.log"
    /usr/bin/time -v bash scripts/supermimic/host.sh -m "$train" --train "$output/d0_train" --development "$output/development" \
      --output "$output/$run_name" --variant "$variant" --batch 1024 --lr 0.0002 --eval-windows 1024 "$@" \
      > "$output/$run_name.log" 2>&1
    printf '%s finish %s\n' "$(date -Is)" "$run_name" >> "$output/matched_timeline.log"
}
fit matched_d0 d0 --updates 5000
fit matched_d1 d1 --updates 5000
fit matched_baseline baseline --updates 5000
fit ablation_d0_object d0 --updates 1000 --window 8 --warmup-steps 0 --checkpoints 1000
fit ablation_d0_palm d0 --updates 1000 --window 8 --warmup-steps 0 --feature-mode palm --checkpoints 1000
fit ablation_d0_no_error d0 --updates 1000 --window 8 --warmup-steps 0 --no-control-error --checkpoints 1000
fit ablation_d0_fixed4 d0 --updates 1000 --window 4 --warmup-steps 0 --checkpoints 1000
echo 0 > "$output/matched.exit"
bash scripts/supermimic/host.sh -m "$qual" collect-contact --manifest "$prior/split.json" --output "$output/contact_development" \
   --snapshot-receipt "$snapshot" --episode-offset 20000000 --split development --num-envs 48 --budget 32000 \
   > "$output/contact_development.log" 2>&1
echo 0 > "$output/contact_development.exit"
