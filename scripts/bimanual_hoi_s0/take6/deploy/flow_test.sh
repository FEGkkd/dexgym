#!/bin/bash
# flow_test.sh SIM2REAL_DIR POLICY_DIR [ok|gap|lost]: see flow_test.py. Starts its own policy process, with fake_ros.py instead of ROS and with its own sockets in a temporary folder.
here="$(cd "$(dirname "$0")" && pwd)"; T=$(mktemp -d /tmp/take6flow.XXXX); export FAKE_ROS=$T/ros.sock POSE_DRIVE_SOCK=$T/drive.sock POSE_DRIVE_RUNS=$T/runs OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B "$here/fake_ros.py" "$2/pose_drive.py" > $T/log 2>&1 & P=$!; for i in $(seq 100); do [ -S $POSE_DRIVE_SOCK ] && break; sleep .1; done
PYTHONPATH=$HOME/miniconda3/envs/teleop/lib/python3.12/site-packages timeout 150 ~/hoi_ws/hoi_mocap/envs/foundationpose-cu128/bin/python -B "$here/flow_test.py" "$1" "$2" "${3:-ok}"; R=$?; kill $P; wait $P 2>/dev/null; tail -3 $T/log; echo $T; exit $R
