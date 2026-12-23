#!/bin/bash
# What the policy process of the running platform sees now: cube pose link, joints, blockers.  shadow.sh [SECONDS]
# It only asks the running process through its local socket. It must never start a ROS node of its own: on 2026-12-23 19:22 a second
# sidecar joined the live ROS domain and 2 s later both hands, holding Home, dropped out with "Hand Home control scheduling gap".
here="$(cd "$(dirname "$0")" && pwd)"; export POSE_DRIVE_SOCK=$HOME/.local/state/dex-sim2real/pose-drive.sock
[ -S "$POSE_DRIVE_SOCK" ] || { echo "位姿策略模式的平台没有在运行"; exit 1; }
exec timeout 60 /usr/bin/python3 -B "$here/shadow.py" "${1:-6}"
