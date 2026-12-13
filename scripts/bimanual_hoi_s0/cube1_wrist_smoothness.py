"""Frame-0 evaluation smoothness: share of controls with issued wrist rotation above 0.85 rad/s per hand,
issued finger second difference, and held controls. usage: cube1_wrist_smoothness.py RUN_DIR ITER [ITER ...]"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

run = Path(sys.argv[1])
for iteration in map(int, sys.argv[2:]):
    d = np.load(next(p for p in (run / "evaluations" / str(iteration) / "native_full_actor.npz", run / "evaluations" / f"{iteration:05d}" / "native_full_actor.npz") if p.exists()))
    held = int((~d["dropped"].astype(bool) & ~d["failure"].astype(bool)).sum())
    q = d["issued_wrist_pose"][..., 3:]
    speed = [np.linalg.norm((Rotation.from_quat(q[1:, h]) * Rotation.from_quat(q[:-1, h]).inv()).as_rotvec(), axis=-1)
             / .02 for h in range(2)]
    over = [float((s > .85).mean()) for s in speed]
    d2 = np.abs(np.diff(d["issued_finger_q"], 2, axis=0)).mean() * 1e3
    print(f"{run.name} {iteration}: controls {len(q)} wrist rot >0.85 rad/s L {over[0]:.0%} R {over[1]:.0%}, "
          f"p95 {np.percentile(speed[0], 95):.2f}/{np.percentile(speed[1], 95):.2f} rad/s, finger d2 {d2:.2f} mrad")
