"""Load the selected Cube1 library clip in the DexGym world/XYZW contract."""

from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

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
# Reprocessed v3 library (reference_trajectory_library_v3_20261208): pinned robot and human archive SHA-256s.
V3_SCHEMA = "v3_20261208"
# Cube trajectory database (2026-12-09): in-hand trimmed v3 segments, 5-20 s chunks.
# Built by scripts/data/build_cube_trajectory_db.py, which also writes these pins.
DB_SCHEMA = "cube_db_20261209"
DB_PINS = Path(__file__).with_name("cube_db_20261209_pins.json")
# Held-out cube database (2026-12-20): same layout, takes never used for the 2026-12-09 database.
HELDOUT_DB_SCHEMA = "cube_db_heldout_20261220"
HELDOUT_DB_PINS = Path(__file__).with_name("cube_db_heldout_20261220_pins.json")
# Recorded cube takes with one-hand phases (2026-12-22), copied by scripts/data/build_station_library.py. Their world is the
# measured table frame, and only the robot archive is delivered: the manifest pins it, there is no human archive to compare.
STATION_SCHEMA = "station_20261222"
# One clip whose start pose lets a person lay the cube into the closed hands (scripts/bimanual_hoi_s0/cube_easy3).
EASY_SCHEMA = "cube_easy_start_20261223"
EASY_PINS = Path(__file__).with_name("cube_easy_start_20261223_pins.json")


def _pinned_clips(manifest):
    schema = manifest.get("schema_version")
    if schema == STATION_SCHEMA:
        return {c["id"]: (c["robot_sha256"], None, c["frames"]) for c in manifest["clips"]}
    if schema == V3_SCHEMA:
        return V3_CLIPS
    if schema == V3ABD_SCHEMA:
        return V3ABD_CLIPS
    files = {DB_SCHEMA: DB_PINS, HELDOUT_DB_SCHEMA: HELDOUT_DB_PINS, EASY_SCHEMA: EASY_PINS}
    if schema in files:
        pins = json.loads(files[schema].read_text())
        if pins["schema_version"] != schema:
            raise ValueError("The cube database pin file belongs to another schema")
        return {clip: tuple(values) for clip, values in pins["clips"].items()}
    return None
V3_CLIPS = {
    "1085186d/000165_000543": ("56285df39733d006f8f34e892d4b45c121eb3d7470b44ea0e73efae35abf152e",
                               "15018d50842f826f8f99f0ffc84db717e76245fc39ff219837c299671f39aad2", 641),
    "3456ebf3/000159_000553": ("0730ec7b9f294c98c68fbe8c3d35514fb2f11f6166a06b2dafd31864a3399f8b",
                               "77e6d2980c90e72e3fd2cca84237e43e4248a0ed63769470c5c205f5acaaa448", 666),
    "3456ebf3/000577_002017": ("6b022bd2390f1570b268c0bbdee900bda1197185091df6b48cb74d80190624f7",
                               "52073bddd65ee3ac8b79f855a48864b134d6a1f2609d0fb52a3f61823618e3cd", 2417),
    "3456ebf3/002030_002401": ("5e1e3f79ced9c13276116222106eb5f85a80144193f9800a23ca387b0096f8b0",
                               "92b5b0ac766dc7a10c35df63e1ddc166105910bb42ac29ef209f10769bc6e4d3", 624),
    "3456ebf3/002408_002971": ("b5d1d886578b7c7f8f59eaed4eb30dc91a4ca97432e9076249b80cf03f399354",
                               "990ff3512fdbad0a112455c1aee5d1f55cd77b39ee985837d691c1e263a200c8", 941),
}
# v3 re-optimized under the Wuji hand's abduction limits (|J1| <= 0.30 rad, adjacent difference <= 0.19 rad).
V3ABD_SCHEMA = "v3_abd_20261211"
V3ABD_CLIPS = {
    "3456ebf3/002030_002401": ("41ddc471585fbfee887ba36113bac9de05624a33411fd4ba9ea987c7ad775d01",
                               "92b5b0ac766dc7a10c35df63e1ddc166105910bb42ac29ef209f10769bc6e4d3", 624),
}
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


def time_stretch():
    """Slow-motion factor for the Cube1 reference (DEXGYM_CUBE1_TIME_STRETCH, default 1 = original speed)."""
    value = float(os.environ.get("DEXGYM_CUBE1_TIME_STRETCH", "1"))
    if not 1. <= value <= 4.:
        raise ValueError("The Cube1 time stretch must lie in [1, 4]")
    return value


def _resample(values, source, target):
    flat = values.reshape(len(values), -1)
    return np.stack([np.interp(target, source, column) for column in flat.T], axis=-1).reshape(
        len(target), *values.shape[1:])


def _resample_pose(poses, source, target):
    """Linear positions and slerped XYZW orientations, with continuous quaternion signs."""
    position = _resample(poses[..., :3], source, target)
    shape = poses.shape[1:-1]
    flat = poses[..., 3:].reshape(len(poses), -1, 4)
    rotations = [Slerp(source, Rotation.from_quat(flat[:, index]))(target).as_quat() for index in range(flat.shape[1])]
    return _pose(position, np.stack(rotations, axis=1).reshape(len(target), *shape, 4))


def assemble_reference(layout, *, q, wrist, obj, tips, human_points, nearest, source_joint_names, joint_names, path, sha,
                       recording, asset_id, stage, finger_squeeze=None):
    """Check the wrist conversion by fingertip FK, apply the time stretch and build the 50 Hz reference."""
    n, reference_sha = len(q), sha
    frame_ids = np.arange(n)
    timestamps = frame_ids * CONTROL_DT
    points, depth = _fk(layout, q, wrist, obj)
    tip_error = float(np.linalg.norm(points[:, :, 4::4] - tips, axis=-1).max())
    if tip_error > 2e-5:
        raise ValueError(f"Wrist conversion disagrees with source fingertip FK: {tip_error:.6f} m")
    stretch = time_stretch()
    if stretch != 1.:
        # Slow motion: the same path over stretch times the duration, sampled at the same 50 Hz control clock.
        source = np.arange(n, dtype=np.float64)
        n = int(round((n - 1) * stretch)) + 1
        target = np.minimum(np.arange(n) / stretch, n and source[-1])
        q = _resample(q, source, target).astype(q.dtype)
        if finger_squeeze is not None:
            finger_squeeze = _resample(finger_squeeze, source, target)
        wrist = _resample_pose(wrist, source, target)
        obj = _resample_pose(obj[:, None], source, target)[:, 0]
        human_points = _resample(human_points, source, target)
        nearest = np.rint(_resample(nearest.astype(np.float64), source, target)).astype(nearest.dtype)
        frame_ids = np.arange(n)
        timestamps = frame_ids * CONTROL_DT
        points, depth = _fk(layout, q, wrist, obj)
        reference_sha = sha256(f"{reference_sha}:stretch:{stretch:g}".encode()).hexdigest()
        recording = f"{recording}@x{stretch:g}"

    reference = Reference(
        path=path, sha256=reference_sha, object_asset_id=asset_id, reference_stage=stage,
        joint_names=joint_names, source_joint_names=source_joint_names, hand_order=("left", "right"),
        hand_point_names=POINT_NAMES, q_ref=_immutable(q), qd_ref=_immutable(np.gradient(q, timestamps, axis=0)),
        wrist_pose_ref=_immutable(wrist), wrist_twist_ref=_immutable(world_twist(wrist, timestamps)),
        object_pose_ref=_immutable(obj), object_twist_ref=_immutable(world_twist(obj, timestamps)),
        hand_points_ref=_immutable(points), hand_points_human=_immutable(human_points), contact_mask=None,
        contact_valid=None, native_geometry_peak_depth_m=_immutable(depth), timestamps=_immutable(timestamps),
        frame_ids=_immutable(frame_ids), actual_mesh_peak_depth_m=None, object_to_hand_peak_depth_m=None,
        geometry_valid_mask=_immutable((depth <= .002).all(axis=-1)), archived_twist_max_error=None,
        archived_qd_max_error=None, fps=50., recording=recording,
        finger_squeeze=None if finger_squeeze is None else _immutable(finger_squeeze),
    )
    return reference, dict(stretch=stretch, tip_error_m=tip_error)


def load_cube1_reference(library_root, model, clip_id=None, window=None):
    """Load the original library clip, or a pinned v3 clip when ``clip_id`` is given.

    ``window`` = (first, last) keeps source frames first..last inclusive of one clip as the whole reference.
    """
    root = Path(library_root).resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    pinned = _pinned_clips(manifest)
    v3 = pinned is not None
    clip_id = CLIP_ID if clip_id is None else clip_id
    if v3:
        if clip_id not in pinned:
            raise ValueError(f"Clip {clip_id} is not pinned in the {manifest['schema_version']} library")
        robot_sha, human_sha, frames = pinned[clip_id]
    elif clip_id != CLIP_ID:
        raise ValueError("The original library only provides the verified Cube1 clip")
    else:
        robot_sha, human_sha, frames = ROBOT_SHA, HUMAN_SHA, 641
    matches = [entry for entry in manifest["clips"] if entry["id"] == clip_id]
    if len(matches) != 1 or manifest["fps"] != 50 or manifest["time_step_ns"] != 20_000_000:
        raise ValueError("Expected one selected clip in the 50 Hz library")
    clip = matches[0]
    block = manifest["object_asset"]
    if v3:  # The v3 manifest names the block; its size and mass live in the shared asset folder.
        block = json.loads((root / "assets" / block / "asset.json").read_text())
    if (clip["frames"] != frames or clip["robot_sha256"] != robot_sha or clip.get("human_sha256") != human_sha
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
    with (_archive(root, clip["robot_npz"], robot_sha) as robot,
          _archive(root, clip["human_npz"], human_sha) if human_sha else nullcontext(None) as human):
        clock = _read(robot, "timestamps_ns", (n,), "i")
        nearest = _read(robot, "source_frame_ids", (n,), "i")
        if not (np.array_equal(clock, clip["first_time_ns"] + frame_ids * 20_000_000)
                and clock[-1] == clip["last_time_ns"] and np.array_equal(robot["frame_ids"], frame_ids)
                and np.allclose(robot["timestamps"], timestamps, rtol=0., atol=1e-12) and float(robot["fps"]) == 50.
                and (human is None or (np.array_equal(clock, human["timestamps"])
                                       and np.array_equal(human["frame_ids"], frame_ids)
                                       and np.array_equal(nearest, human["nearest_source_frame_id"])
                                       and float(human["fps"]) == 50.))):
            raise ValueError("Robot and human archives disagree on the 50 Hz clock or source frames")
        if (tuple(robot["hand_order"]) != ("left", "right")
                or (human is not None and tuple(human["hand_order"]) != ("left", "right"))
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
        # Optional: how far the finger commands of a grip that holds lie beyond its finger angles (env.py adds it).
        squeeze = _read(robot, "finger_squeeze", (n, 40), "f")[:, [names.index(name) for name in joint_names]] \
            if "finger_squeeze" in robot else None
        if human is None:  # the robot archive's own object motion stands in, so the comparison below is trivially exact
            human_box = np.tile(np.eye(4), (n, 1, 1))
            human_box[:, :3, :3] = CAMERA_TO_WORLD.T @ Rotation.from_quat(box_pose[:, 3:], scalar_first=True).as_matrix()
            human_box[:, :3, 3] = box_pose[:, :3] @ CAMERA_TO_WORLD
            human_quality = np.zeros(n, bool)
        else:
            human_box = _read(human, "object_pose", (n, 4, 4), "f")
            human_quality = _read(human, "quality_verified", (n,), "b")

    clip_frames = n
    if window is not None:
        first, last = (int(value) for value in window)
        if not 0 <= first < last < n:
            raise ValueError(f"Window {window} leaves the {n}-frame clip")
        keep = slice(first, last + 1)
        q, mount, box_pose, tips, human_points, human_box, nearest, human_quality = (
            array[keep] for array in (q, mount, box_pose, tips, human_points, human_box, nearest, human_quality))
        squeeze = None if squeeze is None else squeeze[keep]
        n = last - first + 1
        frame_ids = np.arange(n)
        timestamps = frame_ids * CONTROL_DT
    human_quality_count = int(human_quality.sum())
    reference_sha = robot_sha if window is None else sha256(
        f"{robot_sha}:{window[0]}:{window[1]}".encode()).hexdigest()
    recording = clip_id if window is None else f"{clip_id}@{window[0]}-{window[1]}"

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
    reference, facts = assemble_reference(
        layout, q=q, wrist=wrist, obj=obj, tips=tips, human_points=human_points, nearest=nearest,
        source_joint_names=names, joint_names=joint_names, path=path, sha=reference_sha, recording=recording,
        asset_id="cube1", stage="toporetarget_library_50hz", finger_squeeze=squeeze)
    reference_sha, n = reference.sha256, reference.num_states
    stretch, tip_error, depth = facts["stretch"], facts["tip_error_m"], reference.native_geometry_peak_depth_m
    return reference, dict(
        clip=clip_id, library_schema=manifest.get("schema_version", "original"),
        library_manifest_sha256=sha256(manifest_bytes).hexdigest(), robot_sha256=robot_sha,
        human_sha256=human_sha, clip_frame_count=clip_frames, window=None if window is None else list(window),
        reference_sha256=reference_sha, frame_count=n, time_stretch=stretch, duration_s=reference.duration_s,
        source_frame_range=[int(nearest[0]), int(nearest[-1])], human_quality_verified_frames=human_quality_count,
        source_mount_to_dexgym_wrist_m=MOUNT_TO_WRIST_M.tolist(),
        source_mount_to_dexgym_wrist_wxyz=MOUNT_TO_WRIST_WXYZ.tolist(),
        object_position_alignment_max_m=position_error, object_rotation_matrix_alignment_max=orientation_error,
        max_source_tip_fk_error_m=tip_error, source_gravity_calibrated=manifest.get("schema_version") == STATION_SCHEMA, object_half_size_m=list(BOX_HALF_SIZE),
        object_mass_kg=mass, max_native_penetration_m=depth.max(axis=0).tolist(),
        reference_transform="source world preserved; palm frame conversion and WXYZ to XYZW",
    )
