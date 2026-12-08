"""Render a Cube1 evaluation trace (actual solved state) next to the kinematic reference."""

import sys
from pathlib import Path

import mujoco
import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import xyzw_to_wxyz
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.reference.video import ReplayVideo

library, clip, trace_path, output, title = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
model = load_object_asset("cube1").load_model()
reference, _ = load_cube1_reference(library, model, clip)
layout = Layout(model)
trace = np.load(trace_path)
with ReplayVideo(model, reference, output, title) as video:
    data = video.readback
    for row, frame in enumerate(trace["frame_index"]):
        data.qpos[layout.finger_qpos] = trace["actual_finger_q"][row]
        data.qpos[layout.wrist_qpos] = xyzw_to_wxyz(trace["actual_wrist_pose"][row])
        data.qpos[layout.object_qpos] = xyzw_to_wxyz(trace["actual_object_pose"][row])
        mujoco.mj_forward(model, data)
        video.frame(data, int(frame), float(trace["physical_time_s"][row]))
