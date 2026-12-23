#!/bin/bash
# Read-only look at the live inputs through a second copy of the policy sidecar.  shadow.sh [SECONDS] [--steps]
here="$(cd "$(dirname "$0")" && pwd)"; T=$(mktemp -d); export POSE_DRIVE_SOCK=$T/drive.sock POSE_DRIVE_RUNS=$T/runs; unset POSE_TEST_DOMAIN
bash ~/dexgym/tools/pose_policy/run_pose.sh drive > $T/log 2>&1 & P=$!; for i in $(seq 40); do [ -S $POSE_DRIVE_SOCK ] && break; sleep .1; done
timeout 60 /usr/bin/python3 -B "$here/shadow.py" "${1:-6}" $2; kill $P; wait $P 2>/dev/null; cat $T/log
