"""The same motion with its own clock: slower only where a wrist turns or moves faster than the arms can (robot: 48.6 deg/s per joint, trained as
0.85 rad/s and 0.22 m/s).  take6 at 1.5x asks for up to 2.9 times that, first in the left hand's turn at 2.9 to 4.8 s, where most runs are lost.
The result is on the slowed 50 Hz clock (DEXGYM_CUBE1_TIME_STRETCH=1).  LIBRARY/../cube_take6/pace_NAME.npy: new control of every old control.
usage (host.sh, env.sh sourced): pace_reference.py LIBRARY CLIP NEW_CLIP [--turn 0.72 --move 0.19 --spin 0.6 --end-hold 75 --smooth 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).parent))
from build_reference import write_clip
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import time_stretch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference

p = argparse.ArgumentParser()
p.add_argument("library", type=Path); p.add_argument("clip"); p.add_argument("new")
p.add_argument("--turn", type=float, default=.72); p.add_argument("--move", type=float, default=.19)
p.add_argument("--spin", type=float, default=0., help="also slower where the block turns faster than this inside both hands (rad/s, against the wrist it turns least against)")
p.add_argument("--end-hold", type=int, default=0, help="controls the last pose is kept, so that the training also sees what happens to the block after the last turn")
p.add_argument("--smooth", type=float, default=0., help="wrists, block and fingers together smoothed over this many controls (sigma): a reference taken from a policy's run shakes with it")
a = p.parse_args()
library = a.library.resolve()
_, model, ref, _ = open_reference(library, a.clip)
q, wrist, obj, human = (np.array(x, np.float64) for x in (ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref, ref.hand_points_human))
turning = lambda x: np.linalg.norm((R.from_quat(x[1:]) * R.from_quat(x[:-1]).inv()).as_rotvec(), axis=-1) * 50
moving = lambda x: np.linalg.norm(np.diff(x, axis=0), axis=-1) * 50
speeds = lambda w: ([gaussian_filter1d(turning(w[:, h, 3:]), 3) for h in (0, 1)], [gaussian_filter1d(moving(w[:, h, :3]), 3) for h in (0, 1)])
turn, move = speeds(wrist)
need = np.maximum.reduce([*(x / a.turn for x in turn), *(x / a.move for x in move), np.ones(len(q) - 1)])
if a.spin:
    inside = [np.concatenate((obj[:, :3], (R.from_quat(wrist[:, h, 3:]).inv() * R.from_quat(obj[:, 3:])).as_quat()), -1) for h in (0, 1)]
    need = np.maximum(need, np.minimum(*(gaussian_filter1d(turning(x[:, 3:]), 3) for x in inside)) / a.spin)
slow = gaussian_filter1d(maximum_filter1d(need, 15), 8)
new_time = np.r_[0., np.cumsum(slow)]
at = np.interp(np.arange(int(np.floor(new_time[-1])) + 1), new_time, np.arange(len(q)))
at = np.r_[at, np.full(a.end_hold, len(q) - 1.)]
line = lambda x: np.stack([np.interp(at, np.arange(len(x)), c) for c in x.reshape(len(x), -1).T], -1).reshape(len(at), *x.shape[1:])
pose = lambda x: np.concatenate((line(x[:, :3]), Slerp(np.arange(len(x)), R.from_quat(x[:, 3:]))(at).as_quat()), -1)
squeeze = None if ref.finger_squeeze is None else line(np.array(ref.finger_squeeze, np.float64))
q, obj, human, wrist = line(q), pose(obj), line(human), np.stack([pose(wrist[:, h]) for h in (0, 1)], 1)
if a.smooth:
    def calm(x):   # odd reflection keeps the first and the last frame where they are
        n = int(np.ceil(4 * a.smooth)); y = np.concatenate((2 * x[:1] - x[n:0:-1], x, 2 * x[-1:] - x[-2:-n - 2:-1]))
        return gaussian_filter1d(y, a.smooth, axis=0)[n:-n]
    def calm_pose(x):
        turn = np.where(np.cumprod(np.r_[1., np.where((x[1:, 3:] * x[:-1, 3:]).sum(-1) < 0, -1., 1.)]) < 0, -1., 1.)[:, None]
        y = calm(np.concatenate((x[:, :3], x[:, 3:] * turn), -1)); return np.concatenate((y[:, :3], y[:, 3:] / np.linalg.norm(y[:, 3:], axis=-1, keepdims=True)), -1)
    q, obj, human, wrist = calm(q), calm_pose(obj), calm(human), np.stack([calm_pose(wrist[:, h]) for h in (0, 1)], 1)
    squeeze = None if squeeze is None else calm(squeeze)
layout = Layout(model)
points, depth = write_clip(library, a.clip, a.new, layout, q, wrist, obj, human, np.arange(len(at)) / 50 if a.end_hold else at / time_stretch(), f"{a.clip} x{time_stretch():g}, slower where the wrists exceed {a.turn} rad/s, {a.move} m/s", squeeze)
np.save(library.parent / "cube_take6" / f"pace_{a.new.split('/')[1]}.npy", new_time)
turn, move = speeds(wrist)
print("PACED", a.new, dict(frames=len(q), seconds=round(len(q) / 50, 1), wrist_turn_max=[round(float(x.max()), 2) for x in turn], wrist_move_max=[round(float(x.max()), 2) for x in move],
      depth_max_mm=(1e3 * depth.max(0)).round(2).tolist()))
