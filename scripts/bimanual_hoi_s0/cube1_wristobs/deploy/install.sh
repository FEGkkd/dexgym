#!/bin/bash
# Copy the robot-side files to ~/dexgym/tools/pose_policy (what the platform runs).  install.sh [BUNDLE.npz]
set -e; here="$(cd "$(dirname "$0")" && pwd)"; D=$HOME/dexgym/tools/pose_policy; mkdir -p "$D/policies"
for f in pose_core.py pose_drive.py run_pose.sh shadow.py shadow.sh; do [ ! -f "$D/$f" ] || cmp -s "$here/$f" "$D/$f" || cp "$D/$f" "$D/${f%.*}_bak_$(date +%Y%m%d_%H%M).${f##*.}.txt"; cp "$here/$f" "$D/$f"; done
[ -f "$D/pose_input.json" ] || cp "$here/pose_input.json" "$D/"
[ -z "$1" ] || cp -n "$1" "$D/policies/"
chmod +x "$D"/*.sh; ls -la "$D" "$D/policies"
