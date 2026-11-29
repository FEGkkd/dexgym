import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from build_native_rmb_root05 import NativeArmsAndStart
from dexgym.tasks.direct.wholebody_s05.p02.model import RobotModel
from dexgym.tasks.direct.wholebody_s05.v1.rmb.teleop_native import TeleopNative
from replay_home_anchored_pilot import read_frames

run, out = map(Path, sys.argv[1:])
r = json.loads((run / 'receipt.json').read_bytes())
rows = [json.loads(s) for s in (run / 'reference-and-intent.jsonl').open()]
frames = read_frames(run.parent.parent / 'HOME-ANCHORED-DIAGNOSTIC-DCR009-01/plan/diagnostic_runtime_frames.txt')
frames[0] = r['T_robot_from_openvr']
robot = RobotModel('/home/ubuntu/teleop_ws/src/whole_body_mujoco_driver/model/dual_arm_marvin.xml')
tele = Path('/home/ubuntu/dexgym_worktrees/teleop-sim0-study')
bridge = Path('/dev/shm/s05-resume-490770e/teleop-native-02/obj/libs05_teleop.so')
p = robot.home.copy()
peak = []
worst_joint_delta = 0.

def error(x, y):
    return [1e3 * float(np.linalg.norm(x[:3, 3] - y[:3, 3])),
            float(np.rad2deg(Rotation.from_matrix(x[:3,:3].T @ y[:3,:3]).magnitude()))]

with TeleopNative(bridge, tele/'third_party/marvin_kinematics/config/ccs_m6_40.MvKDCfg', tele) as kernel:
    adapter = NativeArmsAndStart(robot, kernel, frames)
    branch = adapter.reset(robot.home)
    enable = np.zeros(40, dtype=bool)
    def step(x):
        global branch
        a = adapter.propose(np.array(x) if x is not None else None, p, p, branch, hand_axes=enable)
        p[:14] = a.q_requested[:14]
        branch = a.q_branch
        return a
    for _ in range(round(r['warmup']['nominal_elapsed_s']/.004)):
        step(rows[40]['registered'])
    for row in rows[40:]:
        for _ in range(5):
            a = step(row['registered'])
        worst_joint_delta = max(worst_joint_delta, float(np.max(np.abs(p[:14] - np.array(row['q_nominal'][:14])))))
        if row['row'] not in (1089, 4745, 4754, 4755, 4756, 4757, 4758, 4759, 4762, 4774):
            continue
        if len(a.native_arms)!=2:
            continue
        s = a.native_arms[1]
        fk = kernel.fk(1,p[7:14])
        peak.append({'row': row['row'], 'status': int(a.status[1]), 'raw_to_step_mm_deg': error(a.native_tcp_target[1],s.step_target),
                     'step_to_workspace_mm_deg': error(s.step_target,s.workspace_target),
                     'workspace_to_attempt_mm_deg':error(s.workspace_target,s.attempt_target),
                     'attempt_to_fk_mm_deg': error(s.attempt_target,fk), 'raw_to_fk_mm_deg':error(a.native_tcp_target[1],fk),
                     'rate_limited': s.rate_limited, 'workspace_projected': s.workspace_projected, 'reason':s.safety_reason,
                     'axis_projection':s.projected_axis,'backoff_scale':s.backoff_scale})
assert worst_joint_delta < 1e-10, worst_joint_delta
(out/'wrist-spike-attribution.json').write_text(json.dumps({'max_replay_arm_delta_rad':worst_joint_delta,'rows':peak},indent=2)+'\n')
print(next(x for x in peak if x['row']==4757))
