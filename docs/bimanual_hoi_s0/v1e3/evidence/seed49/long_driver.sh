#!/usr/bin/env bash
set -euo pipefail
work=$1
output=$2
manifest=$3
while tmux has-session -t v1e3_contact 2>/dev/null; do sleep 3; done
test "$(cat "$output/contact_driver.exit")" = 0
cd "$work"
module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics
set +e
bash scripts/supermimic/host.sh -m "$module.collection" --split-manifest "$manifest" --split qualification \
    --run-id 1 --num-envs 256 --controls 192 --shard-steps 64 --seed 51549 \
    --fractions 0,0,0,0,0.5,0.5 --output "$output/qualification_cold" > "$output/qualification_cold.log" 2>&1
status=$?
set -e
echo "$status" > "$output/qualification_cold.exit"
bash scripts/supermimic/cube1_v1e3_long.sh "$output"
