#!/bin/bash
# Put take6 on the robot platform.  ONLY after chris said yes, with the platform closed.   install.sh check | install | undo
# New: ~/dexgym/tools/pose_policy_take6 (own inference code, settings, policy), take6_frame0.py and take6_local.py in the platform folder.
# Changed: session.py (2 lines) and worker.py (10 lines) of the platform, the page's texts (Sim2RealPage.tsx, then a new build).  The block task's folder ~/dexgym/tools/pose_policy is not touched.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; D=$HOME/dexgym/tools/pose_policy_take6; S=$HOME/teleop_ws/tools/sim2real; F=$HOME/MANUS_STEAMVR_ws/dex_data_platform-cpp-collection/apps/frontend; P=$(sed -n 's/^ "policy": "\(.*\)",$/\1/p' "$here/pose_input.json"); B=${BUNDLE:-$here/../../../../artifacts/cube_take6/deploy/$P}; what=${1:-check}
closed() { ! pgrep -f 'sim2real/worker.py|sim2real_pose/whole_body_teleop_node|pose_drive.py' > /dev/null || { echo '平台还开着，先关掉再装'; exit 1; }; }
try() { patch --dry-run -s -d "$S/../.." -p0 "$@" < "$here/platform/sim2real_take6.patch" && patch --dry-run -s -d "$F" -p0 "$@" < "$here/platform/frontend_take6.patch"; }
[ -f "$B" ] || { echo "没有策略包 $B"; exit 1; }
case $what in
  check) try && echo "补丁都能打上；策略包 $(sha256sum "$B" | cut -c1-12)；磁盘剩 $(df -h --output=avail "$HOME" | tail -1)" ;;
  install) closed; try; t=$(date +%Y%m%d_%H%M); for f in "$S/session.py" "$S/worker.py" "$F/src/pages/Sim2RealPage.tsx" "$F/src/pages/Sim2RealPage.test.tsx"; do cp "$f" "${f%.*}_bak_$t.${f##*.}.txt"; done; cp -r "$F/dist" "$F/dist_bak_$t"
    mkdir -p "$D/policies"; for f in pose_core.py pose_drive.py read_run.py run_pose.sh pose_input.json; do cp "$here/$f" "$D/$f"; done; chmod +x "$D/run_pose.sh"; cp "$B" "$D/policies/"; cp "$here"/platform/{take6_frame0,take6_local,test_take6_frame0}.py "$S/"
    patch -s -d "$S/../.." -p0 < "$here/platform/sim2real_take6.patch"; patch -s -d "$F" -p0 < "$here/platform/frontend_take6.patch"; (cd "$F" && npm run build); echo "装好了。先运行 python3 $S/take6_local.py（只检查，不动）" ;;
  undo) closed; try -R; patch -s -R -d "$S/../.." -p0 < "$here/platform/sim2real_take6.patch"; patch -s -R -d "$F" -p0 < "$here/platform/frontend_take6.patch"; rm "$S/take6_frame0.py" "$S/take6_local.py" "$S/test_take6_frame0.py"; (cd "$F" && npm run build); echo "平台已恢复，$D 还留着" ;;
  *) echo 'check | install | undo'; exit 2 ;;
esac
