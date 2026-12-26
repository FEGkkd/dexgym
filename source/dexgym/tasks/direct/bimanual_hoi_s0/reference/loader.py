"""Read and verify the frozen remote-control reference without a simulator."""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


REFERENCE_PATH = Path("data/hoi/processed/remote_control_0820_take01/reference.npz")
REFERENCE_SHA256 = "703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33"
SOLVER_COMPATIBLE_REFERENCE_SHA256 = "f5b0689a9a08c625c4edcfe81f972209cd694d0d0563ca36fdcc3e8579e89529"
FULL_SURFACE_REFERENCE_SHA256 = "719b0a42b622a62b3b51672f5a71d7e495a1f7761c341aa1ffd24bdea70b1d18"
V1G_REFERENCE_SHA256S = frozenset((SOLVER_COMPATIBLE_REFERENCE_SHA256, FULL_SURFACE_REFERENCE_SHA256))
REMOTE_REFERENCE_SHA256S = V1G_REFERENCE_SHA256S | {REFERENCE_SHA256}
OBJECT_ASSET_ID = "remote_control-a40d7079b9ab"
RECORDING = "Remote_Control_0820_fwd--take01"
FRAMES = 1233
CONTROL_DT = 0.020
FPS = 50.0
REGIONS = ("thumb", "index", "middle", "ring", "pinky", "palm")
DEPTH_CHANNELS = ("hand_object", "self", "hand_hand")


def _immutable(value):
    # The bytes owner prevents consumers from re-enabling writes with setflags.
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _read(archive, name, shape, kind):
    value = archive[name]
    if value.shape != shape or value.dtype.kind not in kind:
        raise ValueError(f"{name}: expected {kind} array of shape {shape}, got {value.dtype} {value.shape}")
    if kind in ("f", "iu") and not np.isfinite(value).all():
        raise ValueError(f"{name}: contains nonfinite values")
    return value


def _rotation_checks(poses, name):
    quaternion = poses[..., 3:]
    norm_error = float(np.abs(np.linalg.norm(quaternion, axis=-1) - 1.0).max())
    minimum_dot = float(np.sum(quaternion[1:] * quaternion[:-1], axis=-1).min())
    if norm_error > 2e-6 or minimum_dot <= 0.0:
        raise ValueError(f"{name}: expected unit XYZW quaternions with continuous sign and unambiguous shortest arcs")
    matrices = Rotation.from_quat(quaternion.reshape(-1, 4)).as_matrix()
    orthogonality = float(np.abs(matrices @ np.swapaxes(matrices, -1, -2) - np.eye(3)).max())
    determinant_error = float(np.abs(np.linalg.det(matrices) - 1.0).max())
    if max(orthogonality, determinant_error) > 2e-6:
        raise ValueError(f"{name}: invalid rotation matrix")
    return {
        "max_quaternion_norm_error": norm_error,
        "minimum_adjacent_quaternion_dot": minimum_dot,
        "max_rotation_orthogonality_error": orthogonality,
        "max_rotation_determinant_error": determinant_error,
    }


def world_twist(poses, seconds):
    """Return world-frame XYZ m/s and angular XYZ rad/s from XYZ + XYZW poses."""
    poses = np.asarray(poses, dtype=np.float64)
    seconds = np.asarray(seconds, dtype=np.float64)
    if (poses.ndim < 2 or poses.shape[-1] != 7 or poses.shape[0] != len(seconds)
            or seconds.ndim != 1 or len(seconds) < 2):
        raise ValueError("Expected a pose trajectory and a matching one-dimensional clock")
    intervals = np.diff(seconds)
    if not np.isfinite(seconds).all() or np.any(intervals <= 0) or not np.isfinite(poses).all():
        raise ValueError("Expected finite poses and a strictly increasing clock")
    linear = np.gradient(poses[..., :3], seconds, axis=0)
    quaternions = poses[..., 3:]
    right = Rotation.from_quat(quaternions[1:].reshape(-1, 4))
    left = Rotation.from_quat(quaternions[:-1].reshape(-1, 4))
    world_delta = (right * left.inv()).as_rotvec().reshape(linear[1:].shape)
    intervals = intervals.reshape((-1,) + (1,) * (linear.ndim - 1))
    slopes = world_delta / intervals
    angular = np.empty_like(linear)
    angular[0], angular[-1] = slopes[0], slopes[-1]
    angular[1:-1] = (
        slopes[:-1] * intervals[1:] + slopes[1:] * intervals[:-1]
    ) / (intervals[:-1] + intervals[1:])
    return np.concatenate((linear, angular), axis=-1)


def _magnitudes(values):
    p50, p95, p99, maximum = np.percentile(values, [50, 95, 99, 100])
    return {key: float(value) for key, value in zip(("p50", "p95", "p99", "max"),
                                                      (p50, p95, p99, maximum), strict=True)}


def _pose_statistics(pose, twist, time):
    acceleration = np.gradient(twist, time, axis=0)
    quaternion = pose[..., 3:]
    current = Rotation.from_quat(quaternion.reshape(-1, 4))
    start_at_every_sample = Rotation.from_quat(np.broadcast_to(quaternion[0], quaternion.shape).reshape(-1, 4))
    steps = Rotation.from_quat(quaternion[1:].reshape(-1, 4)) * Rotation.from_quat(quaternion[:-1].reshape(-1, 4)).inv()
    return {
        **_rotation_checks(pose, "pose"),
        "linear_speed_mps": _magnitudes(np.linalg.norm(twist[..., :3], axis=-1)),
        "angular_speed_radps": _magnitudes(np.linalg.norm(twist[..., 3:], axis=-1)),
        "linear_acceleration_mps2": _magnitudes(np.linalg.norm(acceleration[..., :3], axis=-1)),
        "angular_acceleration_radps2": _magnitudes(np.linalg.norm(acceleration[..., 3:], axis=-1)),
        "translation_step_m": _magnitudes(np.linalg.norm(np.diff(pose[..., :3], axis=0), axis=-1)),
        "rotation_step_rad": _magnitudes(steps.magnitude()),
        "max_translation_from_first_m": float(np.linalg.norm(pose[..., :3] - pose[0, ..., :3], axis=-1).max()),
        "max_rotation_from_first_rad": float((current * start_at_every_sample.inv()).magnitude().max()),
    }


@dataclass(frozen=True)
class Reference:
    """Immutable arrays. Finger channels are in the caller's named model order."""

    path: Path
    sha256: str
    object_asset_id: str
    reference_stage: str
    joint_names: tuple[str, ...]
    source_joint_names: tuple[str, ...]
    hand_order: tuple[str, str]
    hand_point_names: tuple[str, ...]
    q_ref: np.ndarray
    qd_ref: np.ndarray
    wrist_pose_ref: np.ndarray
    wrist_twist_ref: np.ndarray
    object_pose_ref: np.ndarray
    object_twist_ref: np.ndarray
    hand_points_ref: np.ndarray
    hand_points_human: np.ndarray
    contact_mask: np.ndarray | None
    contact_valid: np.ndarray | None
    native_geometry_peak_depth_m: np.ndarray
    timestamps: np.ndarray
    frame_ids: np.ndarray
    actual_mesh_peak_depth_m: np.ndarray | None
    object_to_hand_peak_depth_m: np.ndarray | None
    geometry_valid_mask: np.ndarray
    archived_twist_max_error: tuple[float, float] | None
    archived_qd_max_error: float | None
    fps: float
    recording: str = RECORDING
    # Clocked references: signed source frames per control that produced each frame (None: rate 1), and for a
    # concatenated command-sequence pool the last frame of each frame's segment (None: one segment).
    command_rate: np.ndarray | None = None
    segment_end: np.ndarray | None = None
    # Squeeze of a verified grip: finger command minus finger pose (frames, 40) while a hand carries the object.
    finger_squeeze: np.ndarray | None = None

    @classmethod
    def load(cls, path=REFERENCE_PATH, *, model_joint_names=None):
        """Verify exact content, recording schema, pose conventions and joint-name bijection."""
        path = Path(path)
        content = path.read_bytes()
        sha256 = hashlib.sha256(content).hexdigest()
        if sha256 not in REMOTE_REFERENCE_SHA256S:
            raise ValueError(f"Reference SHA256 differs from the frozen recording: {sha256}")
        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            return cls._from_archive(path, sha256, archive, model_joint_names)

    @classmethod
    def _from_archive(cls, path, sha256, archive, model_joint_names):
        n = FRAMES
        schema = {
            "q_ref": ((n, 40), "f"),
            "qd_ref": ((n, 40), "f"),
            "wrist_pose_ref": ((n, 2, 7), "f"),
            "object_pose_ref": ((n, 7), "f"),
            "hand_points_ref": ((n, 2, 21, 3), "f"),
            "hand_points_human": ((n, 2, 21, 3), "f"),
            "contact_mask": ((n, 2, 6), "b"),
            "contact_valid": ((n, 2, 6), "b"),
            "native_geometry_peak_depth_m": ((n, 3), "f"),
            "timestamps": ((n,), "f"),
            "frame_ids": ((n,), "iu"),
            "actual_mesh_peak_depth_m": ((n,), "f"),
            "object_to_hand_peak_depth_m": ((n,), "f"),
            "geometry_valid_mask": ((n,), "b"),
        }
        values = {name: _read(archive, name, shape, kind) for name, (shape, kind) in schema.items()}
        fps = float(_read(archive, "fps", (), "f"))
        asset_id = str(_read(archive, "object_asset_id", (), "U"))
        stage = str(_read(archive, "reference_stage", (), "U"))
        source_joint_names = tuple(_read(archive, "joint_names", (40,), "U").tolist())
        hand_order = tuple(_read(archive, "hand_order", (2,), "U").tolist())
        hand_point_names = tuple(_read(archive, "hand_point_names", (21,), "U").tolist())
        seconds = values["timestamps"]
        if not (fps == FPS and np.allclose(seconds, np.arange(n) * CONTROL_DT, rtol=0., atol=1e-12)):
            raise ValueError("Expected 1,233 ticks on the 50 Hz control clock from 0 through 24.64 s")
        if np.any(np.diff(values["frame_ids"]) != 1):
            raise ValueError("Expected consecutive reference frame IDs")
        if asset_id != OBJECT_ASSET_ID or hand_order != ("left", "right"):
            raise ValueError("Expected the locked remote control and left/right hand order")
        if len(set(source_joint_names)) != 40 or len(set(hand_point_names)) != 21:
            raise ValueError("Duplicate hinge or point names in the source reference")
        if np.any(values["contact_valid"] & ~values["contact_mask"]):
            raise ValueError("Geometric contact validity must be a subset of contact intent")
        for name in ("native_geometry_peak_depth_m", "actual_mesh_peak_depth_m", "object_to_hand_peak_depth_m"):
            if np.any(values[name] < 0):
                raise ValueError(f"{name}: penetration depth must be nonnegative")
        joint_names = source_joint_names if model_joint_names is None else tuple(model_joint_names)
        if len(joint_names) != 40 or set(joint_names) != set(source_joint_names):
            missing = sorted(set(source_joint_names) - set(joint_names))
            unknown = sorted(set(joint_names) - set(source_joint_names))
            raise ValueError(f"Expected a named 40/40 model hinge bijection; missing={missing}, unknown={unknown}")
        columns = [source_joint_names.index(name) for name in joint_names]
        values["q_ref"] = values["q_ref"][:, columns]
        values["qd_ref"] = values["qd_ref"][:, columns]
        qd_error = float(np.abs(np.gradient(values["q_ref"], seconds, axis=0) - values["qd_ref"]).max())
        if qd_error > 2e-5:
            raise ValueError("Archived qd_ref disagrees with finite differences of the named q_ref")
        twist_errors = []
        for stem in ("wrist", "object"):
            pose_name = f"{stem}_pose_ref"
            twist_name = f"{stem}_twist_ref"
            _rotation_checks(values[pose_name], pose_name)
            twist = world_twist(values[pose_name], seconds)
            archived = _read(archive, twist_name, twist.shape, "f")
            twist_errors.append(float(np.abs(twist - archived).max()))
            values[twist_name] = twist
        return cls(path=path, sha256=sha256, object_asset_id=asset_id,
                   reference_stage=stage, joint_names=joint_names, source_joint_names=source_joint_names,
                   hand_order=hand_order, hand_point_names=hand_point_names,
                   archived_twist_max_error=tuple(twist_errors), archived_qd_max_error=qd_error, fps=fps,
                   **{name: _immutable(value) for name, value in values.items()})

    @property
    def num_states(self):
        return len(self.timestamps)

    @property
    def control_intervals(self):
        return self.num_states - 1

    @property
    def duration_s(self):
        return float(self.timestamps[-1] - self.timestamps[0])

    def initial_state(self, frame):
        """Freeze one physical state and command history at a named tick."""
        from ..physics.contract import InitialState

        if not isinstance(frame, (int, np.integer)) or not 0 <= frame < self.num_states:
            raise ValueError("Reset frame is out of range")
        return InitialState(finger_q=self.q_ref[frame], finger_qd=self.qd_ref[frame],
                            wrist_pose=self.wrist_pose_ref[frame], wrist_twist=self.wrist_twist_ref[frame],
                            object_pose=self.object_pose_ref[frame], object_twist=self.object_twist_ref[frame])

    def statistics(self):
        """Summarize the unmodified source and the derived physical velocities."""
        return {
            "recording": self.recording,
            "sha256": self.sha256,
            "asset_id": self.object_asset_id,
            "state_count": self.num_states,
            "control_interval_count": self.control_intervals,
            "duration_s": self.duration_s,
            "fps": self.fps,
            "source_joint_names": list(self.source_joint_names),
            "model_joint_names": list(self.joint_names),
            "archived_qd_error_max_radps": self.archived_qd_max_error,
            "archived_world_twist_error_max": (dict(zip(("wrist", "object"), self.archived_twist_max_error, strict=True))
                                              if self.archived_twist_max_error is not None else None),
            "finger_speed_abs_radps": _magnitudes(np.abs(self.qd_ref)),
            "finger_acceleration_abs_radps2": _magnitudes(np.abs(np.gradient(self.qd_ref, self.timestamps, axis=0))),
            "finger_step_abs_rad": _magnitudes(np.abs(np.diff(self.q_ref, axis=0))),
            "finger_range_rad_by_hinge": np.ptp(self.q_ref, axis=0).tolist(),
            "wrist_left": _pose_statistics(self.wrist_pose_ref[:, 0], self.wrist_twist_ref[:, 0], self.timestamps),
            "wrist_right": _pose_statistics(self.wrist_pose_ref[:, 1], self.wrist_twist_ref[:, 1], self.timestamps),
            "object": _pose_statistics(self.object_pose_ref, self.object_twist_ref, self.timestamps),
            "contact_semantics": ("hand/region geometric intent and 2 mm proximity subset"
                                  if self.contact_mask is not None else None),
            "region_order": list(REGIONS),
            "contact_intent_counts": self.contact_mask.sum(axis=0).tolist() if self.contact_mask is not None else None,
            "contact_valid_counts": self.contact_valid.sum(axis=0).tolist() if self.contact_valid is not None else None,
            "archived_penetration_max_m": dict(
                zip(DEPTH_CHANNELS, self.native_geometry_peak_depth_m.max(axis=0).tolist(), strict=True)
            ),
        }
