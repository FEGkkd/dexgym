#!/usr/bin/env bash
# Acquire independently restored physical pairs and compare all scratch models on the development split.
set -euo pipefail
output=$(realpath "$1")
manifest=$(realpath "$2")
snapshot=$(realpath "$3")
cd "$(dirname "$0")/../.."
module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.qualification
qual () { bash scripts/supermimic/host.sh -m "$module" "$@"; }

qual collect-contact --manifest "$manifest" --output "$output/contact_development_v2" \
    --snapshot-receipt "$snapshot" --episode-offset 2048 --split development --num-envs 80 \
    --budget 100000 --seed 7301 > "$output/contact_development_v2.log" 2>&1
qual collect-contact --manifest "$manifest" --output "$output/contact_qualification" \
    --snapshot-receipt "$snapshot" --episode-offset 2048 --split qualification --num-envs 80 \
    --budget 100000 --seed 8301 > "$output/contact_qualification.log" 2>&1

qual freeze --registration "$output/contact_dev_registration.json" --manifest "$manifest" \
    --replay "$output/development" --split development --candidate "d0=$output/matched_d0/wm_05000.pt" \
    --candidate "baseline=$output/matched_baseline/wm_05000.pt" --candidate "d1=$output/matched_d1/wm_05000.pt" \
    --candidate "fixed4=$output/ablation_d0_fixed4/wm_01000.pt" \
    --candidate "fixed8=$output/ablation_d0_object/wm_01000.pt" \
    --candidate "palm=$output/ablation_d0_palm/wm_01000.pt" \
    --candidate "no_error=$output/ablation_d0_no_error/wm_01000.pt" \
    --candidate "scale_1m=$output/scale_1m_10k/wm_10000.pt" \
    --candidate "scale_3m=$output/scale_3m_10k/wm_10000.pt" \
    --primary scale_3m --contact-data "$output/contact_development_v2" --count 1024 \
    --no-default-historical > "$output/contact_dev_evaluate.log" 2>&1
qual evaluate --registration "$output/contact_dev_registration.json" --output "$output/contact_dev_compare" \
    --all-gradients --batch-size 256 >> "$output/contact_dev_evaluate.log" 2>&1
