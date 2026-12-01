"""World-pose commands and MuJoCo free-joint tangent-space velocity."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


PHYSICS_DT = 0.002
CONTROL_DT = 0.020
SUBSTEPS = 10


def wxyz_to_xyzw(pose):
    return np.asarray(pose)[..., [0, 1, 2, 4, 5, 6, 3]]


def xyzw_to_wxyz(pose):
    return np.asarray(pose)[..., [0, 1, 2, 6, 3, 4, 5]]


def normalise_pose(value):
    pose = np.array(value, dtype=float, copy=True)
    length = np.linalg.norm(pose[..., 3:], axis=-1, keepdims=True)
    if not np.isfinite(pose).all() or not np.isfinite(length).all() or np.any(length < 1e-12):
        raise ValueError("Expected finite world pose (x, y, z, qx, qy, qz, qw) with nonzero quaternion")
    pose[..., 3:] /= length
    return pose


def _rotate_vectors(pose, twist, inverse):
    shape = np.shape(twist)
    rotation = Rotation.from_quat(np.asarray(pose)[..., 3:].reshape(-1, 4))
    result = np.array(twist, copy=True)
    result[..., 3:] = rotation.apply(
        result[..., 3:].reshape(-1, 3), inverse=inverse,
    ).reshape(*shape[:-1], 3)
    return result


def twist_from_mujoco(pose, twist):
    """Convert world-linear/local-angular free-joint qvel to a world twist."""
    return _rotate_vectors(pose, twist, False)


def twist_to_mujoco(pose, twist):
    """Convert a world twist to world-linear/local-angular free-joint qvel."""
    return _rotate_vectors(pose, twist, True)


@dataclass(frozen=True)
class WristTrajectory:
    pose: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    world_twist: np.ndarray

    @classmethod
    def between(cls, start, target):
        """Sample shortest-arc constant-speed SE(3) interpolation at its endpoints."""
        start_shape = start.shape
        r0 = Rotation.from_quat(start[..., 3:].reshape(-1, 4))
        r1 = Rotation.from_quat(target[..., 3:].reshape(-1, 4))
        local_delta = (r0.inv() * r1).as_rotvec()
        offset = (target[..., :3] - start[..., :3]).reshape(-1, 3)
        pose = []
        for alpha in np.linspace(0, 1, SUBSTEPS + 1):
            xyz = start[..., :3].reshape(-1, 3) + alpha * offset
            quat = (r0 * Rotation.from_rotvec(alpha * local_delta)).as_quat()
            pose.append(np.concatenate([xyz, quat], axis=-1).reshape(start_shape))
        pose = np.stack(pose)
        qvel = (np.concatenate([offset, local_delta], axis=-1) / CONTROL_DT).reshape(*start_shape[:-1], 6)
        return cls(pose, xyzw_to_wxyz(pose), qvel, twist_from_mujoco(start, qvel))
