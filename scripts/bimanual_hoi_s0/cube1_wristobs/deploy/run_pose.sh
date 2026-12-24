#!/usr/bin/env bash
# Pose policy sidecar (reads topics, no actuator transport).  run_pose.sh drive [--parent PID]
# POSE_TEST_DOMAIN=n: tests with synthetic publishers in a private ROS domain on this machine only.
set -eo pipefail
umask 077
unset S0_POLICY_FD S0_POLICY_SESSION
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
here="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$HOME/teleop_ws/install/local_setup.bash"
export ROS_DOMAIN_ID=${POSE_TEST_DOMAIN:-0} ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET RMW_IMPLEMENTATION=rmw_fastrtps_cpp
[ -z "$POSE_TEST_DOMAIN" ] || export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
[ "$1" = drive ] || { echo "usage: run_pose.sh drive [--parent PID]" >&2; exit 2; }
shift; exec /usr/bin/python3 -B "$here/pose_drive.py" "$@"
