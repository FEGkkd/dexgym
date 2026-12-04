#!/usr/bin/env bash
set -euo pipefail
work=$1
output=$2
manifest=$3
cd "$work"
bash -n scripts/supermimic/cube1_v1e3_scale5.sh scripts/supermimic/cube1_v1e3_qualify.sh
while tmux has-session -t v1e3_long 2>/dev/null; do sleep 3; done
test "$(cat "$output/long_driver.exit")" = 0
set +e
bash scripts/supermimic/cube1_v1e3_scale5.sh "$output" "$manifest" > "$output/scale5_driver.log" 2>&1
status=$?
echo "$status" > "$output/scale5_driver.exit"
bash scripts/supermimic/host.sh -m pytest -q tests/bimanual_hoi_s0 tests/s0_5/v1_learning > "$output/tests_gpu.log" 2>&1
echo "$?" > "$output/tests_gpu.exit"
set -e
bash scripts/supermimic/cube1_v1e3_qualify.sh "$output" "$manifest"
