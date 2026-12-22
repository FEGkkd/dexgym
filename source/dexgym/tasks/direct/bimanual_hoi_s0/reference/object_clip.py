"""Load one recorded clip of any registered rigid object (mesh, convex parts, table) in the DexGym contract.

A library folder holds ``manifest.json`` (schema ``object_clip_library_v1``), one folder per clip and
``assets/<asset_id>/`` with asset.json, collision.json, the visual mesh and its convex parts. It is written by
scripts/data/build_object_clip_library.py from the outputs of the single RGB-D capture chain.
"""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..assets.object_assets import library_asset_digest, register_library_asset
from ..physics.contract import Layout
from .cube1 import MOUNT_TO_WRIST_M, MOUNT_TO_WRIST_WXYZ, _archive, _pose, assemble_reference
from .loader import _read, _rotation_checks
from .rsi import layout_joint_names


SCHEMA = "object_clip_library_v1"


def is_object_library(root):
    path = Path(root) / "manifest.json"
    return path.is_file() and json.loads(path.read_text()).get("schema_version") == SCHEMA


def _entry(root, clip_id):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA or manifest["fps"] != 50:
        raise ValueError(f"Expected a 50 Hz {SCHEMA} library")
    matches = [entry for entry in manifest["clips"] if entry["id"] == clip_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one clip {clip_id} in {root}")
    return matches[0]


def clip_asset(library_root, clip_id):
    """Register the clip's object and return its asset; the scene has a table when the clip was recorded on one."""
    root = Path(library_root).resolve()
    entry = _entry(root, clip_id)
    asset = register_library_asset(root / "assets" / entry["object_asset"], table=entry["table"])
    if library_asset_digest(asset) != entry["asset_digest"]:
        raise ValueError(f"The files of {asset.asset_id} differ from the library manifest")
    return asset


def load_object_reference(library_root, model, clip_id, window=None):
    root = Path(library_root).resolve()
    entry = _entry(root, clip_id)
    asset = clip_asset(root, clip_id)
    layout = Layout(model, object_asset=asset)
    mass = float(model.body_mass[layout.object_body_id])
    if not np.isclose(mass, asset.metadata["mass_kg"]):
        raise ValueError("The simulated object differs from the library asset")
    n = entry["frames"]
    path = (root / entry["robot_npz"]).resolve()
    with _archive(root, entry["robot_npz"], entry["robot_sha256"]) as robot, \
            _archive(root, entry["human_npz"], entry["human_sha256"]) as human:
        clock = _read(robot, "timestamps_ns", (n,), "i")
        if not (np.array_equal(np.diff(clock), np.full(n - 1, 20_000_000)) and np.array_equal(clock, human["timestamps"])
                and float(robot["fps"]) == float(human["fps"]) == 50.):
            raise ValueError("Robot and human archives disagree on the 50 Hz clock")
        if (tuple(robot["hand_order"]) != ("left", "right") or tuple(human["hand_order"]) != ("left", "right")
                or str(robot["object_asset"]) != asset.asset_id or str(robot["hand_pose_quaternion_order"]) != "wxyz"):
            raise ValueError("Unexpected pose format, hand order or object")
        names = tuple(_read(robot, "robot_joint_names", (2, 20), "U").ravel().tolist())
        joint_names = layout_joint_names(layout)
        if len(set(names)) != 40 or set(names) != set(joint_names):
            raise ValueError("Expected a named 40/40 hinge mapping")
        order = [names.index(name) for name in joint_names]
        q = _read(robot, "q_ref", (n, 40), "f")[:, order]
        squeeze = _read(robot, "finger_squeeze", (n, 40), "f")[:, order] if "finger_squeeze" in robot else None
        mount = _read(robot, "wrist_pose_ref", (n, 2, 7), "f")
        object_pose = _read(robot, "object_pose_ref", (n, 7), "f")
        tips = _read(robot, "robot_tip_positions_w", (n, 2, 5, 3), "f")
        human_points = _read(robot, "human_keypoints_w", (n, 2, 21, 3), "f")
        nearest = _read(robot, "source_frame_ids", (n,), "i")
        human_object = _read(human, "object_pose", (n, 4, 4), "f")
        human_quality = _read(human, "quality_verified", (n,), "b")
    # The robot reference must be the recorded object motion under one rigid camera-to-world transform.
    rotation = np.asarray(entry["camera_to_world_rotation"])
    # A repaired clip rests its object exactly on the table; the manifest bounds that edit.
    offset = object_pose[:, :3] - human_object[:, :3, 3] @ rotation.T
    position_error = float(np.abs(offset - np.median(offset, axis=0)).max())
    turned = Rotation.from_matrix(rotation @ human_object[:, :3, :3])
    rotation_error = float((turned * Rotation.from_quat(object_pose[:, 3:], scalar_first=True).inv()).magnitude().max())
    if (position_error > 1e-5 + 2 * entry.get("object_edit_max_m", 0.)
            or rotation_error > 1e-4 + entry.get("object_edit_max_rad", 0.)):
        raise ValueError(f"Object pose disagrees with the recording ({position_error:.2e} m, {rotation_error:.2e} rad)")

    if squeeze is not None and os.environ.get("DEXGYM_GRIP_SQUEEZE", "1") == "0":
        squeeze = None
    first, last = (0, n - 1) if window is None else (int(value) for value in window)
    if not 0 <= first < last < n:
        raise ValueError(f"Window {window} leaves the {n}-frame clip")
    keep = slice(first, last + 1)
    q, mount, object_pose, tips, human_points, nearest = (
        a[keep] for a in (q, mount, object_pose, tips, human_points, nearest))
    digest = library_asset_digest(asset)
    sha = sha256(f"{entry['robot_sha256']}:{digest}:{asset.table}:{first}:{last}"
                 f"{'' if squeeze is None else ':squeeze'}".encode()).hexdigest()
    frames = len(q)
    basis = Rotation.from_quat(mount[..., 3:].reshape(-1, 4), scalar_first=True)
    offset = Rotation.from_quat(np.tile(MOUNT_TO_WRIST_WXYZ, (frames, 1)), scalar_first=True)
    position = mount[..., :3] + basis.apply(np.tile(MOUNT_TO_WRIST_M, (frames, 1))).reshape(frames, 2, 3)
    wrist = _pose(position, (basis * offset).as_quat().reshape(frames, 2, 4))
    obj = _pose(object_pose[:, :3], object_pose[:, [4, 5, 6, 3]])
    _rotation_checks(wrist, "wrists")
    _rotation_checks(obj, "object")
    reference, facts = assemble_reference(
        layout, q=q, wrist=wrist, obj=obj, tips=tips, human_points=human_points, nearest=nearest,
        source_joint_names=names, joint_names=joint_names, path=path, sha=sha,
        recording=clip_id if window is None else f"{clip_id}@{first}-{last}", asset_id=asset.asset_id,
        stage="single_rgbd_object_50hz", finger_squeeze=None if squeeze is None else squeeze[keep])
    depth = reference.native_geometry_peak_depth_m
    return reference, dict(
        clip=clip_id, library_schema=SCHEMA, robot_sha256=entry["robot_sha256"], human_sha256=entry["human_sha256"],
        object_asset=asset.asset_id, object_digest=digest, object_mass_kg=mass,
        object_mass_source=asset.metadata["mass_source"], table=asset.table, clip_frame_count=n,
        window=None if window is None else [first, last], reference_sha256=reference.sha256,
        frame_count=reference.num_states, time_stretch=facts["stretch"], duration_s=reference.duration_s,
        human_quality_verified_frames=int(human_quality.sum()), source_gravity_calibrated=True,
        object_position_alignment_max_m=position_error, object_rotation_alignment_max_rad=rotation_error,
        max_source_tip_fk_error_m=facts["tip_error_m"], max_native_penetration_m=depth.max(axis=0).tolist())
