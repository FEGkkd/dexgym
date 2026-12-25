"""Differentiable Wuji landmark kinematics and exact Cube1 visual Box SDF.

Only scene constants are read from MuJoCo. Runtime features and gradients use
batched PyTorch with the same named links, anchors and signed-distance region
selection as V1-D.
"""

from itertools import product

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from torch import nn

from ..extremes import largest, smallest
from ..mdp import exp_so3
from ..physics.contract import Layout
from ..sim_batch import hand_landmarks
from .codec import quat_to_matrix
from .small_matmul import small_matmul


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


def _apply(matrix, vector, multiply=torch.matmul):
    return multiply(matrix, vector.unsqueeze(-1)).squeeze(-1)


def box_signed_distance(points, center, half_size):
    difference = (points - center).abs() - half_size
    return torch.linalg.vector_norm(difference.clamp_min(0), dim=-1) + largest(difference).clamp_max(0)


class HandObjectGeometry(nn.Module):
    """Reconstruct 21 landmarks and six surface distances per hand."""

    def __init__(self, model, *, mesh_distance=None):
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
        self.mesh_distance = mesh_distance
        if mesh_distance is None:
            center, half_size = _visual_box(model, layout)
            self.register_buffer("box_center", torch.tensor(center, dtype=torch.get_default_dtype()))
            self.register_buffer("box_half_size", torch.tensor(half_size, dtype=torch.get_default_dtype()))
        for name, value in (
            ("body_position", link_pos), ("body_rotation", link_rot),
            ("hinge_anchor", model.jnt_pos[joints]), ("hinge_axis", model.jnt_axis[joints]),
            ("rest_q", model.qpos0[layout.finger_qpos].reshape(2, 5, 4)), ("tip_position", tip_pos),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=torch.get_default_dtype()))

    def _kinematics(self, finger_q, wrist_pose, *, landmarks=True, frames=False):
        multiply = small_matmul if self.mesh_distance is None else torch.matmul
        wrist_position = wrist_pose[..., :3]
        wrist_rotation = quat_to_matrix(wrist_pose[..., 3:])
        position = wrist_position.unsqueeze(-2)
        rotation = wrist_rotation.unsqueeze(-3)
        angles = finger_q.unflatten(-1, (2, 5, 4)) - self.rest_q
        local = quat_to_matrix(exp_so3(self.hinge_axis * angles.unsqueeze(-1)))
        joint_anchors, link_positions, link_rotations = [], [], []
        for i in range(4):
            pre_position = position + _apply(rotation, self.body_position[..., i, :], multiply)
            pre_rotation = multiply(rotation, self.body_rotation[..., i, :, :])
            anchor = self.hinge_anchor[..., i, :]
            world_anchor = pre_position + _apply(pre_rotation, anchor, multiply)
            rotation = multiply(pre_rotation, local[..., i, :, :])
            position = world_anchor - _apply(rotation, anchor, multiply)
            if landmarks:
                joint_anchors.append(world_anchor)
            if frames:
                link_positions.append(position)
                link_rotations.append(rotation)

        points, body_frames = None, None
        if landmarks:
            tips = position + _apply(rotation, self.tip_position, multiply)
            anchors = torch.stack((joint_anchors[0], joint_anchors[2], joint_anchors[3]), dim=-2)
            points = hand_landmarks(wrist_position, anchors, tips)
        if frames:
            positions = torch.cat((wrist_position.unsqueeze(-2), torch.stack(link_positions, -2).flatten(-3, -2)), -2)
            rotations = torch.cat((wrist_rotation.unsqueeze(-3), torch.stack(link_rotations, -3).flatten(-4, -3)), -3)
            body_frames = positions, rotations
        return points, body_frames

    def landmarks(self, finger_q, wrist_pose):
        return self._kinematics(finger_q, wrist_pose)[0]

    def body_frames(self, finger_q, wrist_pose):
        return self._kinematics(finger_q, wrist_pose, landmarks=False, frames=True)[1]

    def landmarks_and_clearance_depth(self, finger_q, wrist_pose, object_pose, clearance):
        points, frames = self._kinematics(finger_q, wrist_pose, frames=True)
        return points, clearance(*frames, object_pose)

    def signed_distance_local(self, points):
        if self.mesh_distance is not None:
            return self.mesh_distance(points)
        return box_signed_distance(points, self.box_center, self.box_half_size)

    def landmark_distances(self, points, object_pose):
        inverse = quat_to_matrix(object_pose[..., 3:]).transpose(-2, -1)
        local = _apply(inverse[..., None, None, :, :], points - object_pose[..., None, None, :3])
        # Warp's point-query radius is 1 m. Preserve its out-of-range fallback.
        return self.signed_distance_local(local).clamp_max(1.0)

    def distances(self, points, object_pose):
        distance = self.landmark_distances(points, object_pose)
        digits = distance[..., 1:].unflatten(-1, (5, 4))
        nearest = digits.gather(-1, digits.abs().argmin(-1, keepdim=True)).squeeze(-1)
        return torch.cat((nearest, distance[..., :1]), dim=-1)

    def forward(self, finger_q, wrist_pose, object_pose):
        points = self.landmarks(finger_q, wrist_pose)
        return points, self.distances(points, object_pose)

def collider_support_points(model, geom, directions):
    """Sample each compiled collider in its own geom frame."""
    geom_type = int(model.geom_type[geom])
    if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        hull = vertices[ConvexHull(vertices).vertices]
        return np.unique(hull[(directions @ hull.T).argmax(axis=-1)], axis=0)
    if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius, half_length = model.geom_size[geom, :2]
        points = radius * directions / np.linalg.norm(directions, axis=-1, keepdims=True)
        points[:, 2] += np.sign(points[:, 2]) * half_length
        return points
    raise ValueError(f"Unsupported Wuji collision geom type {geom_type}")


class CollisionClearance(nn.Module):
    """Per-hand sampled internal depth from physical hand colliders."""

    def __init__(self, model, *, mesh_distance=None):
        super().__init__()
        layout = Layout(model)
        box = layout.object_geom_id
        self.mesh_distance = mesh_distance
        if mesh_distance is None and (model.geom_type[box] != mujoco.mjtGeom.mjGEOM_BOX
                                      or model.geom_bodyid[box] != layout.object_body_id):
            raise ValueError("Collision clearance requires Cube1's single attached collision box")
        joints = model.jnt_bodyid[layout.joint_ids].reshape(2, 20)
        carrier_bodies = np.column_stack((layout.wrist_ids, joints))
        carrier_index = {int(body): index for index, body in enumerate(carrier_bodies.flat)}
        directions = np.asarray([v for v in product((-1., 0., 1.), repeat=3) if any(v)])
        self.directions = directions
        object_geoms = np.array(sorted(layout.object_geom_ids))
        eligible = ((model.geom_contype[:, None] & model.geom_conaffinity[object_geoms] != 0) |
                    (model.geom_conaffinity[:, None] & model.geom_contype[object_geoms] != 0)).any(axis=1)
        by_side = tuple(tuple(map(int, np.flatnonzero(eligible & (layout.hand_side == side)))) for side in range(2))
        kinds = model.geom_type[np.asarray([geom for side in by_side for geom in side], dtype=np.int64)]
        if (tuple(map(len, by_side)) != (21, 21)
                or (kinds == mujoco.mjtGeom.mjGEOM_MESH).sum() != 22
                or (kinds == mujoco.mjtGeom.mjGEOM_CAPSULE).sum() != 20):
            raise ValueError("Expected the 42 Cube1-compatible Wuji colliders, 22 meshes and 20 capsules")
        self.geom_ids = by_side
        self.sample_counts = []
        carriers, points_by_geom = [], []
        for geom in (geom for side in by_side for geom in side):
            geom_body = int(model.geom_bodyid[geom])
            carrier = geom_body
            while carrier not in carrier_index:
                if carrier == 0 or model.body_jntnum[carrier]:
                    raise ValueError(f"Wuji collision geom {geom} has no canonical rigid carrier")
                carrier = int(model.body_parentid[carrier])
            offset, orientation = _ancestor_transform(model, carrier, geom_body)
            points = collider_support_points(model, geom, directions)
            self.sample_counts.append(len(points))
            geom_orientation = Rotation.from_quat(model.geom_quat[geom], scalar_first=True)
            body_points = geom_orientation.apply(points) + model.geom_pos[geom]
            local = body_points @ orientation.T + offset
            local = np.pad(local, ((0, len(directions) - len(local)), (0, 0)), mode="edge")
            points_by_geom.append(local)
            carriers.append(carrier_index[carrier])
        self.register_buffer("carrier_index", torch.tensor(carriers, dtype=torch.long))
        transform = ((model.geom_pos[box], Rotation.from_quat(model.geom_quat[box], scalar_first=True).as_matrix())
                     if mesh_distance is None else (np.zeros(3), np.eye(3)))
        for name, value in (("support_points", np.stack(points_by_geom)), ("box_position", transform[0]),
                            ("box_rotation", transform[1]), ("box_half_size", model.geom_size[box, :3])):
            self.register_buffer(name, torch.tensor(value, dtype=torch.get_default_dtype()))

    def sample_points_in_box(self, body_position, body_rotation, object_pose):
        position = body_position.flatten(-3, -2).index_select(-2, self.carrier_index)
        rotation = body_rotation.flatten(-4, -3).index_select(-3, self.carrier_index)
        object_rotation = quat_to_matrix(object_pose[..., 3:])
        box_position = object_pose[..., :3] + _apply(object_rotation, self.box_position)
        inverse = (object_rotation @ self.box_rotation).transpose(-1, -2)[..., None, :, :]
        offset = _apply(inverse, position - box_position[..., None, :])
        relative_rotation = inverse @ rotation
        # Keep the local support bank shared across worlds. Each collider is a small batched GEMM.
        rotated = torch.einsum("gpc,...gdc->...gpd", self.support_points, relative_rotation)
        return rotated + offset.unsqueeze(-2)

    def forward(self, body_position, body_rotation, object_pose):
        points = self.sample_points_in_box(body_position, body_rotation, object_pose)
        inner_depth = (smallest(self.box_half_size - points.abs()) if self.mesh_distance is None
                       else -self.mesh_distance(points))
        return largest(inner_depth.unflatten(-2, (2, 21)), (-2, -1)).clamp_min(0)
