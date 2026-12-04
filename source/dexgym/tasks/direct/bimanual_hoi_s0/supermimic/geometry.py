"""Differentiable Wuji landmark kinematics and exact Cube1 visual Box SDF.

Only scene constants are read from MuJoCo. Runtime features and gradients use
batched PyTorch with the same named links, anchors and signed-distance region
selection as V1-D.
"""

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from ..mdp import exp_so3
from ..physics.contract import Layout
from ..sim_batch import hand_landmarks
from .codec import quat_to_matrix


def _ancestor_transform(model, ancestor, body):
    """Compose fixed offsets from the preceding named joint to a child body."""
    position, rotation = np.zeros(3), np.eye(3)
    moving_body = body
    while body != ancestor:
        if body == 0 or (body != moving_body and model.body_jntnum[body]):
            raise ValueError("Wuji geometry must follow the canonical serial finger chains")
        orient = Rotation.from_quat(model.body_quat[body], scalar_first=True).as_matrix()
        position = model.body_pos[body] + orient @ position
        rotation = orient @ rotation
        body = int(model.body_parentid[body])
    return position, rotation


def _visual_box(model, layout):
    if model.geom_type[layout.object_geom_id] != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError("The differentiable surface is defined for the represented Cube1 box")
    visual = layout.object_visual_geom_id
    mesh = int(model.geom_dataid[visual])
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    vertices = Rotation.from_quat(model.geom_quat[visual], scalar_first=True).apply(vertices) + model.geom_pos[visual]
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center, half_size = (lo + hi) / 2, (hi - lo) / 2
    corners = np.unique(vertices > center, axis=0)
    if (len(corners) != 8 or not np.allclose(np.abs(vertices - center), half_size, atol=2e-6, rtol=0)
            or not np.allclose(half_size, model.geom_size[layout.object_geom_id], atol=2e-6, rtol=0)):
        raise ValueError("Cube1 visual vertices must match the axis-aligned box in object coordinates")
    return center, half_size


def _apply(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def box_signed_distance(points, center, half_size):
    difference = (points - center).abs() - half_size
    return torch.linalg.vector_norm(difference.clamp_min(0), dim=-1) + difference.amax(-1).clamp_max(0)


class HandObjectGeometry(nn.Module):
    """Reconstruct 21 landmarks and six surface distances per hand."""

    def __init__(self, model):
        super().__init__()
        layout = Layout(model)
        joints = layout.joint_ids.reshape(2, 5, 4)
        bodies = model.jnt_bodyid[joints]
        link_pos = np.empty((2, 5, 4, 3))
        link_rot = np.empty((2, 5, 4, 3, 3))
        tip_pos = np.empty((2, 5, 3))
        for side in range(2):
            for finger in range(5):
                previous = int(layout.wrist_ids[side])
                for i, body in enumerate(bodies[side, finger]):
                    if model.body_jntnum[body] != 1:
                        raise ValueError("Expected one named hinge on each Wuji moving link body")
                    link_pos[side, finger, i], link_rot[side, finger, i] = _ancestor_transform(
                        model, previous, int(body),
                    )
                    previous = int(body)
                tip = layout.tip_ids[side, finger]
                tip_body = int(model.site_bodyid[tip])
                if tip_body != previous and model.body_jntnum[tip_body]:
                    raise ValueError("The Wuji fingertip site must be rigid relative to the final hinge")
                position, rotation = _ancestor_transform(model, previous, tip_body)
                tip_pos[side, finger] = position + rotation @ model.site_pos[tip]
        center, half_size = _visual_box(model, layout)
        for name, value in (
            ("body_position", link_pos), ("body_rotation", link_rot),
            ("hinge_anchor", model.jnt_pos[joints]), ("hinge_axis", model.jnt_axis[joints]),
            ("rest_q", model.qpos0[layout.finger_qpos].reshape(2, 5, 4)), ("tip_position", tip_pos),
            ("box_center", center), ("box_half_size", half_size),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=torch.get_default_dtype()))

    def landmarks(self, finger_q, wrist_pose):
        wrist_position = wrist_pose[..., :3]
        position = wrist_position.unsqueeze(-2)
        rotation = quat_to_matrix(wrist_pose[..., 3:]).unsqueeze(-3)
        angles = finger_q.unflatten(-1, (2, 5, 4)) - self.rest_q
        local = quat_to_matrix(exp_so3(self.hinge_axis * angles.unsqueeze(-1)))
        joint_anchors = []
        for i in range(4):
            pre_position = position + _apply(rotation, self.body_position[..., i, :])
            pre_rotation = rotation @ self.body_rotation[..., i, :, :]
            anchor = self.hinge_anchor[..., i, :]
            world_anchor = pre_position + _apply(pre_rotation, anchor)
            rotation = pre_rotation @ local[..., i, :, :]
            position = world_anchor - _apply(rotation, anchor)
            joint_anchors.append(world_anchor)
        tips = position + _apply(rotation, self.tip_position)
        anchors = torch.stack((joint_anchors[0], joint_anchors[2], joint_anchors[3]), dim=-2)
        return hand_landmarks(wrist_position, anchors, tips)

    def distances(self, points, object_pose):
        inverse = quat_to_matrix(object_pose[..., 3:]).transpose(-2, -1)
        local = _apply(inverse[..., None, None, :, :], points - object_pose[..., None, None, :3])
        # Warp's point-query radius is 1 m. Preserve its out-of-range fallback.
        distance = box_signed_distance(local, self.box_center, self.box_half_size).clamp_max(1.0)
        digits = distance[..., 1:].unflatten(-1, (5, 4))
        nearest = digits.gather(-1, digits.abs().argmin(-1, keepdim=True)).squeeze(-1)
        return torch.cat((nearest, distance[..., :1]), dim=-1)

    def forward(self, finger_q, wrist_pose, object_pose):
        points = self.landmarks(finger_q, wrist_pose)
        return points, self.distances(points, object_pose)
