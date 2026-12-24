#!/bin/bash
# e2e.sh DOMAIN [SIM2REAL_DIR]: see e2e.py. Starts its own sidecar in the private domain.
here="$(cd "$(dirname "$0")" && pwd)"; D=$1; S=${2:-$HOME/teleop_ws/tools/sim2real}; [ "$D" -gt 0 ] || exit 2; T=$(mktemp -d); export POSE_TEST_DOMAIN=$D POSE_DRIVE_SOCK=$T/drive.sock POSE_DRIVE_RUNS=$T/runs
source /opt/ros/jazzy/setup.bash; source ~/teleop_ws/install/local_setup.bash; export ROS_DOMAIN_ID=$D ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_fastrtps_cpp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
bash ${POSE_POLICY_DIR:-$HOME/dexgym/tools/pose_policy}/run_pose.sh drive > $T/log 2>&1 & P=$!; for i in $(seq 40); do [ -S $POSE_DRIVE_SOCK ] && break; sleep .1; done
timeout 80 ~/hoi_ws/hoi_mocap/envs/foundationpose-cu128/bin/python -B $here/e2e.py $S; R=$?; kill $P; wait $P 2>/dev/null; tail -3 $T/log; echo $T; exit $R
