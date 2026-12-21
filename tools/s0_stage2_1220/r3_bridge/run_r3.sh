#!/usr/bin/env bash
# Read-only sidecar. No actuator transport.
set -eo pipefail
umask 077
unset S0_POLICY_FD S0_POLICY_SESSION
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export R3_BACKEND="${R3_BACKEND:-cuda_graph}"
here="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/dexgym/tools/s0_stage2_1220"
bridge="$PWD/r3_bridge"
if [[ "$here" == "$bridge/perf_1221" ]]; then bridge="$bridge/perf_1221"; fi
case "${1:-}" in
  replay) shift; exec bash "$bridge/r3_launch.sh" "$R3_BACKEND" r3_replay.py "$@" ;;
  verify) shift; exec bash "$bridge/r3_launch.sh" cpu test_r3_core.py "$@" ;;
  verify-gpu) shift; exec bash "$bridge/r3_launch.sh" cuda_graph test_r3_core.py --diagnose "$@" ;;
  fixture|monitor|shadow|bench) ;;
  *) echo "usage: run_r3.sh {monitor [--seconds N]|shadow [--seconds N]|fixture|replay|verify|verify-gpu|bench [raw|logged]}" >&2;exit 2 ;;
esac
source /opt/ros/jazzy/setup.bash
source "$HOME/teleop_ws/install/local_setup.bash"
export ROS_DOMAIN_ID=0 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
case "$1" in
  bench) shift; exec /usr/bin/python3 -B "$bridge/r3_timing.py" "$@" ;;
  fixture) exec /usr/bin/python3 -B "$bridge/r3_fixture.py" ;;
  monitor) exec nice -n 10 ionice -c 3 /usr/bin/python3 -B "$bridge/r3_monitor.py" "$@" ;;
  shadow) exec /usr/bin/python3 -B "$bridge/r3_monitor.py" "$@" ;;
esac
