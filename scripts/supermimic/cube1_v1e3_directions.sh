#!/usr/bin/env bash
# Report single and coupled directional coverage while preserving the original qualification.
set -euo pipefail
output=$(realpath "$1")
manifest=$(realpath "$2")
snapshot=$(realpath "$3")
cd "$(dirname "$0")/../.."
module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.qualification
qual () { bash scripts/supermimic/host.sh -m "$module" "$@"; }
locked="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidates"]["locked"]["checkpoint"]["path"])' "$output/independent_lock.json")"
qual collect-contact --manifest "$manifest" --output "$output/contact_all_axes" --snapshot-receipt "$snapshot" \
    --split qualification --episode-offset 3000 --num-envs 80 --budget 48000 --seed 9301 \
    --all-directions-diagnostic > "$output/contact_all_axes.log" 2>&1
qual freeze --registration "$output/all_axes_diagnostic_lock.json" --manifest "$manifest" \
    --replay "$output/qualification" --split qualification --primary locked --candidate "locked=$locked" \
    --contact-data "$output/contact_all_axes" --count 256 --seed 9302 --no-default-historical \
    > "$output/all_axes_diagnostic.log" 2>&1
qual evaluate --registration "$output/all_axes_diagnostic_lock.json" --output "$output/all_axes_diagnostic" \
    --batch-size 256 >> "$output/all_axes_diagnostic.log" 2>&1
