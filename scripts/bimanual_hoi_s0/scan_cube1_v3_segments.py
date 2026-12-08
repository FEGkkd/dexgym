"""Screen v3 Cube1 clips: native RSI qualification and open-loop zero-residual survival per 4 s window."""

import json
import sys
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import V3_CLIPS, load_cube1_reference
from scipy.spatial.transform import Rotation
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import qualify_rsi

library, output = Path(sys.argv[1]), Path(sys.argv[2])
clips = sys.argv[3:] or list(V3_CLIPS)
output.mkdir(parents=True, exist_ok=True)
asset = load_object_asset("cube1")
WINDOW, STRIDE = 200, 50


def replay(physics, reference, start, horizon):
    """Open-loop reference commands from one RSI reset; returns per-tick object errors and contact depth."""
    physics.reset(initial_state=reference.initial_state(start))
    pos, rot, pen = [], [], []
    for frame in range(start + 1, start + horizon + 1):
        physics.set_finger_targets(reference.q_ref[frame])
        physics.set_wrist_targets(reference.wrist_pose_ref[frame])
        state = physics.step_control()
        actual, goal = state.object_pose[0], reference.object_pose_ref[frame]
        pos.append(float(np.linalg.norm(actual[:3] - goal[:3])))
        rot.append(float((Rotation.from_quat(actual[3:]) * Rotation.from_quat(goal[3:]).inv()).magnitude()) * 180 / np.pi)
        pen.append(float(physics.read_contacts().peak_penetration[0]))
    return dict(object_position_error_m=np.asarray(pos), object_rotation_error_deg=np.asarray(rot),
                max_penetration_m=np.asarray(pen))


def survival(trace, position=.02, rotation=30.):
    bad = (trace["object_position_error_m"] > position) | (trace["object_rotation_error_deg"] > rotation)
    hits = np.flatnonzero(bad)
    return int(hits[0]) if len(hits) else len(bad)


summary = {}
for clip in clips:
    model = asset.load_model()
    reference, audit = load_cube1_reference(library, model, clip)
    physics = NativePhysics(model)
    rsi = qualify_rsi(reference, physics)
    windows = []
    for start in range(0, reference.control_intervals - WINDOW + 1, STRIDE):
        t = replay(physics, reference, start, WINDOW)
        windows.append(dict(
            start=start, rsi_ok=bool(rsi.mask[start]),
            survive_2cm_30deg=survival(t), survive_5cm_60deg=survival(t, .05, 60.),
            pos_err_p50_mm=float(np.median(t["object_position_error_m"]) * 1000),
            rot_err_p50_deg=float(np.median(t["object_rotation_error_deg"])),
            max_pen_mm=float(t["max_penetration_m"].max() * 1000)))
        print(clip, windows[-1], flush=True)
    summary[clip] = dict(frames=reference.num_states, rsi_qualified=int(rsi.mask.sum()),
                         rsi_frame0=bool(rsi.mask[0]), audit=audit, windows=windows)
    (output / "scan.json").write_text(json.dumps(summary, indent=1, default=float))
