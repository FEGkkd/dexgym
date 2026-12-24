#!/bin/bash
# The sidecar against synthetic publishers in a private ROS domain (localhost only).  test_drive.sh DOMAIN SCRIPT...
here="$(cd "$(dirname "$0")" && pwd)"; D=$1; shift; T=$(mktemp -d); export POSE_TEST_DOMAIN=$D POSE_DRIVE_SOCK=$T/drive.sock POSE_DRIVE_RUNS=$T/runs
[ "$D" -gt 0 ] || exit 2
source /opt/ros/jazzy/setup.bash; source ~/teleop_ws/install/local_setup.bash; export ROS_DOMAIN_ID=$D ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_fastrtps_cpp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
for S in "$@"; do
 echo "== $S"; bash ${POSE_POLICY_DIR:-$HOME/dexgym/tools/pose_policy}/run_pose.sh drive > $T/log 2>&1 & P=$!; for i in $(seq 40); do [ -S $POSE_DRIVE_SOCK ] && break; sleep .1; done
 timeout 50 /usr/bin/python3 -B $here/fake_robot.py $S; kill $P; wait $P 2>/dev/null; cat $T/log; ls -la $T/runs/* 2>/dev/null | head -20
done; echo "$T"
