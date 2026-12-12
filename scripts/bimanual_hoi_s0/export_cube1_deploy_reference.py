"""Export the per-control reference table a deployed Cube1 policy plays back, plus its input contract.

The deployed controller must not re-interpolate the clip: it reads row t of this table at control step t
(50 Hz, starting at 0 when the operator releases the cube at the first pose) and builds the reference
columns of the actor input from it. Row t holds the goal of the interval about to execute, i.e. reference
frame min(t + 1, N - 1), exactly as the training environment does. The time stretch comes from
DEXGYM_CUBE1_TIME_STRETCH, the same variable the trainer reads.

Usage: export_cube1_deploy_reference.py LIBRARY CLIP OUTPUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import CAMERA_HISTORY, CAMERA_OBS, CONTROL_DT, OBSERVATION_GROUPS
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import (
    BOX_HALF_SIZE, MOUNT_TO_WRIST_M, MOUNT_TO_WRIST_WXYZ, load_cube1_reference, time_stretch,
)

library, clip, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
output.mkdir(parents=True, exist_ok=True)
reference, audit = load_cube1_reference(library, load_object_asset("cube1").load_model(), clip)
n = reference.num_states
goal = np.minimum(np.arange(n) + 1, n - 1)
table = dict(
    goal_frame=goal,
    goal_finger_q=reference.q_ref[goal], goal_wrist_pose_xyzw=reference.wrist_pose_ref[goal],
    goal_object_pose_xyzw=reference.object_pose_ref[goal], goal_object_twist=reference.object_twist_ref[goal],
    goal_hand_points=reference.hand_points_ref[goal],
    start_finger_q=reference.q_ref[0], start_wrist_pose_xyzw=reference.wrist_pose_ref[0],
    start_object_pose_xyzw=reference.object_pose_ref[0],
)
np.savez_compressed(output / "deploy_reference.npz", **{k: np.asarray(v, dtype=np.float64) for k, v in table.items()})

groups = [dict(name=name, width=width) for name, width in OBSERVATION_GROUPS if name != "surface_geometry"]
contract = dict(
    clip=clip, reference_sha256=reference.sha256, time_stretch=time_stretch(), control_dt_s=CONTROL_DT,
    control_steps=int(n), camera_observation=bool(CAMERA_OBS), object_history=CAMERA_HISTORY,
    quaternion_order="xyzw", rotation6="R e_x followed by R e_y (first two columns of the rotation matrix)",
    world_frame=("reference frame of the clip (object centre at frame 0 is start_object_pose). Training applies "
                 "gravity along -z of this frame, so its z axis must be vertical on the robot"),
    frame_chain=dict(
        decision="all measurements are brought into the primary (left) arm base, then into the reference frame "
                 "(chris, 2026-12-12). Training has only the reference frame; nothing below changes training",
        robot_world=("world of whole_body_mujoco_driver/model/dual_arm_marvin_pedestal_100mm.xml (z up); left base "
                     "pose taken from it: Base_L at (0.0475, 0, 1.25)"),
        right_base=("NOT the model (95 mm apart): world_from_Rbase = world_from_Lbase @ Lbase_from_Rbase, with "
                    "Lbase_from_Rbase = inv(T_world_base[left]) @ T_world_base[right] of the AprilCube wrist "
                    "calibration (profile 20261211T162021.152253Z-2b7efa45): 100.5 mm apart, 9.4 mm lower, 1.9 deg"),
        reference_in_world=dict(
            rotation="180 deg about +z (gravity kept: reference -z = robot down)",
            translation_m=[-0.0079, -0.4003, 1.1794],
            how=("frame-0 wrist midpoint of this table on the Home wrist midpoint (0, -0.4615, 0.9447), then "
                 "+(0, 0.10, 0.20) m: the placement of teleop_ws tools/policy_action_replay (100% IK reachable for "
                 "this clip on 2026-12-11). Frame-0 cube centre lands at (-0.008, -0.400, 1.223). Fix it once")),
        wrist=("TCP_Link from FK in its own base (live6d also applies T_fktcp_tagtcp) -> palm root: "
               "+6 mm adapter along TCP z, 180 deg about y, then (0.003, -/+0.0003, -0.0285); net "
               "(-0.003, -/+0.0003, 0.0345) m in TCP_Link, as real_full.yaml tcp_to_wuji_wrist. The library's hand "
               "model has no adapter: use 34.5 mm, not 28.5 mm"),
        object="camera pose -> table_world (live6d) -> inv(T_world_base[left]) -> left base -> robot world -> reference",
        wrist_spacing=("reference palm-root spacing 236-283 mm, relative rotation 47-69 deg; the real arms produced "
                       "249-290 mm / 66-72 deg replaying this clip (2026-12-11). With the chain above the real hands "
                       "reproduce the reference spacing, so training needs no spacing model"),
        cube_placement="place the cube near start_object_pose; training covers up to 10 mm / 10 deg",
    ),
    wrist_frame=dict(
        meaning="DexGym wrist (palm root) of each floating hand, left then right",
        from_library_mount_m=MOUNT_TO_WRIST_M.tolist(), from_library_mount_wxyz=MOUNT_TO_WRIST_WXYZ.tolist(),
        deploy="arm FK of TCP_Link -> hand mount used by the library IK -> this offset; per-arm calibrated base"),
    object_frame=dict(meaning="Cube1 box centre, axes of the 50x50x100 mm box", half_size_m=list(BOX_HALF_SIZE),
                      deploy="tracker pose must use this origin and axes, with the AprilTag face branch"),
    actor_input_groups=groups,
    actor_input_width=sum(g["width"] for g in groups),
    input_construction={
        "finger_q": "measured joint angles, 20 per hand",
        "finger_qd": "(finger_q(t) - finger_q(t-1)) / control_dt; zero at the first step",
        "wrist_pose / wrist_twist": "arm FK in the world frame; twist = world linear and world angular velocity",
        "object_pose": "latest raw camera measurement, held until the next one (not filter-extrapolated)",
        "object_twist": "zeros (camera mode)",
        "object_history": f"last {CAMERA_HISTORY} raw measurements, newest first, each relative to the current wrist",
        "hand landmarks": "FK of measured finger angles from the measured wrist (21 per hand)",
        "reference columns": "row t of deploy_reference.npz",
        "previous_control": "the decoded command of the previous step (after EMA, rate limits and J1 projection), "
                            "the bounded action and its change; reset to the measured state and zero actions",
    },
)
(output / "deploy_contract.json").write_text(json.dumps(contract, indent=1, ensure_ascii=False) + "\n")
print(f"{n} rows at {CONTROL_DT * 1000:.0f} ms, stretch {time_stretch()}, actor input {contract['actor_input_width']}")
