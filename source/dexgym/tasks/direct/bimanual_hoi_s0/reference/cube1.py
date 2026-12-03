"""Load the selected Cube1 library clip in the DexGym world/XYZW contract."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..physics.contract import Layout
from ..sim_batch import landmark_indices
from .loader import CONTROL_DT, Reference, _immutable, _read, _rotation_checks, world_twist
from .rsi import contact_depths, layout_joint_names


CLIP_ID = "1085186d/000165_000543"
LIBRARY_ASSET = "block_50x50x100mm"
ROBOT_SHA = "c0987110aa97649ecdc5a59dc4d67eb006f15b095dacfdf31fa470f2f022ebf8"
HUMAN_SHA = "edd28057a7fac75c881a49147c481859a2fabf152c12cca6a1433f0a8b9618e9"
BOX_HALF_SIZE = (.025, .025, .05)
CAMERA_TO_WORLD = np.array(((1., 0., 0.), (0., 0., 1.), (0., -1., 0.)))
# Exact palm body offsets in the source portable_scene/wuji2_bimanual_test3.xml.
MOUNT_TO_WRIST_M = np.array(((.00300066, 0., -.0285015), (.00300045, 0., -.0284983)))
MOUNT_TO_WRIST_WXYZ = np.array(((1., 0., 0., -8.16918e-6), (1., 0., 0., 8.16918e-6)))
POINT_NAMES = ("wrist", *(f"{digit}_{part}" for digit in ("thumb", "index", "middle", "ring", "pinky")
                          for part in ("base", "middle", "distal", "tip")))


def _archive(root, relative_name, digest):
    path = (root / relative_name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("A trajectory path leaves the library")
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != digest:
        raise ValueError(f"Unexpected source SHA-256 for {path.name}")
    return np.load(BytesIO(contents), allow_pickle=False)


def _pose(positions, xyzw):
    result = np.concatenate((positions, xyzw), axis=-1)
    for frame in range(1, len(result)):
        q, previous = result[frame, ..., 3:], result[frame - 1, ..., 3:]
        q[...] = np.where(np.sum(q * previous, axis=-1, keepdims=True) < 0, -q, q)
    return result


def _fk(layout, q, wrists, objects):
    data = mujoco.MjData(layout.model)
    anchors, tip_ids = landmark_indices(layout)
    points, depths = [], []
    for joints, wrist, obj in zip(q, wrists, objects, strict=True):
        data.qpos[layout.finger_qpos] = joints
        data.qpos[layout.wrist_qpos] = wrist[:, [0, 1, 2, 6, 3, 4, 5]]
        data.qpos[layout.object_qpos] = obj[[0, 1, 2, 6, 3, 4, 5]]
        mujoco.mj_fwdPosition(layout.model, data)
        digits = np.concatenate((data.xanchor[anchors], data.site_xpos[tip_ids][..., None, :]), axis=2)
        points.append(np.concatenate((data.xpos[layout.wrist_ids][:, None, :], digits.reshape(2, 20, 3)), axis=1))
        depths.append(contact_depths(layout.contact(c.geom, c.pos, c.frame, c.dist, c.friction, None)
                                    for c in data.contact))
    return np.stack(points), np.stack(depths)


def load_cube1_reference(library_root, model):
    root = Path(library_root).resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    matches = [entry for entry in manifest["clips"] if entry["id"] == CLIP_ID]
    if len(matches) != 1 or manifest["fps"] != 50 or manifest["time_step_ns"] != 20_000_000:
        raise ValueError("Expected one selected clip in the 50 Hz library")
    clip = matches[0]
    block = manifest["object_asset"]
    if (clip["frames"] != 641 or clip["robot_sha256"] != ROBOT_SHA or clip["human_sha256"] != HUMAN_SHA
            or block["asset_id"] != LIBRARY_ASSET
            or not np.array_equal(block["dimensions_m"], np.asarray(BOX_HALF_SIZE) * 2)):
        raise ValueError("Selected library entry no longer identifies the verified clip and block")
    layout = Layout(model)
    geom = layout.object_geom_id
    mass = float(model.body_mass[layout.object_body_id])
    if (len(layout.object_geom_ids) != 1 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX
            or not np.array_equal(model.geom_size[geom], BOX_HALF_SIZE) or not np.isclose(mass, block["mass_kg"])):
        raise ValueError("The simulated Cube1 differs from the library block")

    n = clip["frames"]
    frame_ids = np.arange(n)
    timestamps = frame_ids * CONTROL_DT
    path = (root / clip["robot_npz"]).resolve()
    with _archive(root, clip["robot_npz"], ROBOT_SHA) as robot, _archive(root, clip["human_npz"], HUMAN_SHA) as human:
        clock = _read(robot, "timestamps_ns", (n,), "i")
        nearest = _read(robot, "source_frame_ids", (n,), "i")
        if not (np.array_equal(clock, clip["first_time_ns"] + frame_ids * 20_000_000)
                and clock[-1] == clip["last_time_ns"] and np.array_equal(clock, human["timestamps"])
                and np.array_equal(robot["frame_ids"], frame_ids) and np.array_equal(human["frame_ids"], frame_ids)
                and np.array_equal(nearest, human["nearest_source_frame_id"])
                and np.allclose(robot["timestamps"], timestamps, rtol=0., atol=1e-12)
                and float(robot["fps"]) == float(human["fps"]) == 50.):
            raise ValueError("Robot and human archives disagree on the 50 Hz clock or source frames")
        if (tuple(robot["hand_order"]) != ("left", "right") or tuple(human["hand_order"]) != ("left", "right")
                or str(robot["object_asset"]) != LIBRARY_ASSET or str(robot["hand_pose_quaternion_order"]) != "wxyz"):
            raise ValueError("Unexpected Cube1 pose format or hand order")
        names = tuple(_read(robot, "robot_joint_names", (2, 20), "U").ravel().tolist())
        joint_names = layout_joint_names(layout)
        if len(set(names)) != 40 or set(names) != set(joint_names):
            raise ValueError("Cube1 requires a named 40/40 hinge mapping")
        q = _read(robot, "q_ref", (n, 40), "f")[:, [names.index(name) for name in joint_names]]
        mount = _read(robot, "wrist_pose_ref", (n, 2, 7), "f")
        box_pose = _read(robot, "object_pose_ref", (n, 7), "f")
        tips = _read(robot, "robot_tip_positions_w", (n, 2, 5, 3), "f")
        human_points = _read(robot, "human_keypoints_w", (n, 2, 21, 3), "f")
        human_box = _read(human, "object_pose", (n, 4, 4), "f")
        human_quality_count = int(_read(human, "quality_verified", (n,), "b").sum())

    basis = Rotation.from_quat(mount[..., 3:].reshape(-1, 4), scalar_first=True)
    offset = Rotation.from_quat(np.tile(MOUNT_TO_WRIST_WXYZ, (n, 1)), scalar_first=True)
    p = mount[..., :3] + basis.apply(np.tile(MOUNT_TO_WRIST_M, (n, 1))).reshape(n, 2, 3)
    wrist = _pose(p, (basis * offset).as_quat().reshape(n, 2, 4))
    obj = _pose(box_pose[:, :3], box_pose[:, [4, 5, 6, 3]])
    _rotation_checks(wrist, "Cube1 wrists")
    _rotation_checks(obj, "Cube1 object")
    origin = obj[0, :3] - CAMERA_TO_WORLD @ human_box[0, :3, 3]
    position_error = float(np.abs(obj[:, :3] - (human_box[:, :3, 3] @ CAMERA_TO_WORLD.T + origin)).max())
    orientation_error = float(np.abs(Rotation.from_quat(obj[:, 3:]).as_matrix()
                                     - CAMERA_TO_WORLD @ human_box[:, :3, :3]).max())
    if max(position_error, orientation_error) > 2e-6:
        raise ValueError("The archived block pose disagrees with the synchronized human object motion")
    points, depth = _fk(layout, q, wrist, obj)
    tip_error = float(np.linalg.norm(points[:, :, 4::4] - tips, axis=-1).max())
    if tip_error > 2e-5:
        raise ValueError(f"Cube1 wrist conversion disagrees with source fingertip FK: {tip_error:.6f} m")

    reference = Reference(
        path=path, sha256=ROBOT_SHA, object_asset_id="cube1", reference_stage="toporetarget_library_50hz",
        joint_names=joint_names, source_joint_names=names, hand_order=("left", "right"),
        hand_point_names=POINT_NAMES, q_ref=_immutable(q), qd_ref=_immutable(np.gradient(q, timestamps, axis=0)),
        wrist_pose_ref=_immutable(wrist), wrist_twist_ref=_immutable(world_twist(wrist, timestamps)),
        object_pose_ref=_immutable(obj), object_twist_ref=_immutable(world_twist(obj, timestamps)),
        hand_points_ref=_immutable(points), hand_points_human=_immutable(human_points), contact_mask=None,
        contact_valid=None, native_geometry_peak_depth_m=_immutable(depth), timestamps=_immutable(timestamps),
        frame_ids=_immutable(frame_ids), actual_mesh_peak_depth_m=None, object_to_hand_peak_depth_m=None,
        geometry_valid_mask=_immutable((depth <= .002).all(axis=-1)), archived_twist_max_error=None,
        archived_qd_max_error=None, fps=50., recording=CLIP_ID,
    )
    return reference, dict(
        clip=CLIP_ID, library_manifest_sha256=sha256(manifest_bytes).hexdigest(), robot_sha256=ROBOT_SHA,
        human_sha256=HUMAN_SHA, frame_count=n, duration_s=reference.duration_s,
        source_frame_range=[int(nearest[0]), int(nearest[-1])], human_quality_verified_frames=human_quality_count,
        source_mount_to_dexgym_wrist_m=MOUNT_TO_WRIST_M.tolist(),
        source_mount_to_dexgym_wrist_wxyz=MOUNT_TO_WRIST_WXYZ.tolist(),
        object_position_alignment_max_m=position_error, object_rotation_matrix_alignment_max=orientation_error,
        max_source_tip_fk_error_m=tip_error, source_gravity_calibrated=False, object_half_size_m=list(BOX_HALF_SIZE),
        object_mass_kg=mass, max_native_penetration_m=depth.max(axis=0).tolist(),
        reference_transform="source world preserved; palm frame conversion and WXYZ to XYZW",
    )
