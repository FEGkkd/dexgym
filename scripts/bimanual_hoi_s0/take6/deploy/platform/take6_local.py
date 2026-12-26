"""Launcher of the take6 mode (one hand, two hands, the other hand). Default: offline check only, nothing moves.
  python3 take6_local.py            offline geometry check + platform pre-check
  python3 take6_local.py --console  start the paired platform; every motion is still confirmed on the page
The block task keeps its own launcher (pose_local.py). Only one of the two platforms can be open at a time."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import r3_local

PROBE = """
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import worker, numpy as np
from take6_frame0 import Take6FrameZero
from session import HandGeometry
import pose_station
p=Take6FrameZero()
p.placement.assert_current()
target=p.target(0,p.real)
g=HandGeometry()
for q in (p.open_hand(target['q']), target['q']):
    gap=g.gap_mm(target['wrist'],q)
    if not np.isfinite(gap) or gap<=0: raise ValueError('起始帧双手几何检查失败')
print(p.label,flush=True)
print('位姿话题 '+p.input['topic']+'，共 %d 拍 %.1f 秒' % (p.total,p.total/50),flush=True)
print('仅完成离线几何核对，未验证实机路径和实时定位。',flush=True)
"""


def main():
    parser = argparse.ArgumentParser(description='take6：单手、双手、单手，默认只预检')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='离线核对并执行平台预检')
    group.add_argument('--console', action='store_true', help='现场启动配对平台，运动另行在网页确认')
    args = parser.parse_args()
    if args.console and (not sys.stdin.isatty() or any(k in os.environ for k in ('SSH_CLIENT', 'SSH_TTY', 'SSH_CONNECTION'))):
        parser.error('启动实物平台需使用 Ubuntu 本机终端')
    if any(k.startswith(('S0_POLICY_', 'S0_COMMISSION_')) or k in ('S0_WORKER_LOCK_FD', 'S0_OPERATION_LOCK_FD', 'DEX_RUNTIME_INVENTORY') for k in os.environ):
        parser.error('请在未继承旧控制端或自定义清单的终端启动')
    home = Path.home()
    here = home/'teleop_ws/tools/sim2real'
    if Path(__file__).resolve().parent != here:
        parser.error('请使用正式部署目录')
    env = dict(os.environ, DEX_POSE_POLICY='1', DEX_POSE_TASK='take6', PYTHONDONTWRITEBYTECODE='1')
    env.pop('DEX_R3_FRAME0', None)
    offline = dict(env, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([str(home/'hoi_ws/hoi_mocap/envs/foundationpose-cu128/bin/python'), '-B', '-I', '-c', PROBE], cwd=here, env=offline, check=True)
    cmd = [str(home/'.local/bin/dexstart'), '--no-head', '-simtoreal']
    subprocess.run(cmd+['--check'], env=env, check=True)
    if args.console:
        r3_local.user_units(here)
        if subprocess.run(['systemctl', '--user', 'is-active', '--quiet', 'hoi-take-m6d-robot']).returncode:
            subprocess.run(['/bin/bash', str(home/'teleop_ws/tools/m6d_pose/run_localizer.sh'), '--no-show'], check=False)
        print('定位程序要在「准备」之前就开着；双臂双手使能后不要再启动定位程序或 ros2 命令。', flush=True)
        print('网页显示「位姿策略 · take6」后再操作。顺序：准备，把方块放进左手并扶住，合拢，松手离开，开始策略。', flush=True)
        os.execve(cmd[0], cmd, env)


if __name__ == '__main__':
    main()
