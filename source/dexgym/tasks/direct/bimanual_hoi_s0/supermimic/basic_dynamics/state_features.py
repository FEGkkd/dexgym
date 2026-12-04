"""Current-state features for the Cube1 direct and structured delta models."""

from itertools import accumulate, pairwise

import torch
from torch import nn

from ...physics.wrist_control import CONTROL_DT
from ..codec import COMMAND_DIM, STATE_DIM, STATE_SLICES, matrix_to_quat
from ..geometry import box_signed_distance


WRIST_CONTEXT_DIM = 24
SIM_CONTEXT_DIM = 10
FEATURE_GROUPS = (
    ("finger_state", 80), ("relative_wrist_pose", 18), ("relative_wrist_twist", 12),
    ("landmark_position", 126), ("surface_distance", 42), ("object_twist", 6),
    ("physics_context", 10), ("finger_control", 40), ("wrist_control", 18), ("wrist_history", 18),
)
FEATURE_DIM = sum(width for _, width in FEATURE_GROUPS)
FEATURE_SLICES = {name: slice(start, end) for (name, _), (start, end) in
                  zip(FEATURE_GROUPS, pairwise(accumulate((d for _, d in FEATURE_GROUPS), initial=0)), strict=True)}


def object_rotation(x):
    """Active rotation from the current object's body axes to world XYZ."""
    return x[..., STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3))


def _apply(rotation, vectors):
    return (rotation @ vectors.unsqueeze(-1)).squeeze(-1)


def _relative_vector(rotation, vectors):
    return _apply(rotation.transpose(-1, -2), vectors)


def _rotation_6d(rotation):
    return rotation[..., :, :2].transpose(-1, -2).flatten(-2)


def _pose_features(position, rotation):
    return torch.cat((position, _rotation_6d(rotation)), dim=-1).flatten(-2)


def _wrist_pose(encoded):
    position, matrix = encoded.split((6, 18), dim=-1)
    return position.unflatten(-1, (2, 3)), matrix.unflatten(-1, (2, 3, 3))


def _relative_geometry(anchor_position, anchor_rotation, anchor_linear, anchor_angular,
                       other_position, other_rotation, other_linear, other_angular):
    displacement = other_position - anchor_position
    basis = anchor_rotation.transpose(-1, -2)
    # Differentiate the displacement in the rotating anchor frame, not just
    # the difference between velocities expressed in that frame.
    transport = torch.linalg.cross(anchor_angular.expand_as(displacement), displacement)
    linear = _apply(basis, other_linear - anchor_linear - transport)
    angular = _apply(basis, other_angular - anchor_angular)
    pose = _pose_features(_apply(basis, displacement), basis @ other_rotation)
    return pose, torch.cat((linear, angular), dim=-1).flatten(-2)


class StateFeatures(nn.Module):
    """Fixed-width object-centric or palm-centric WM inputs built without a reference."""

    feature_dim = FEATURE_DIM

    def __init__(self, geometry, *, mode="object", control_error=True):
        super().__init__()
        if mode not in {"object", "palm"}:
            raise ValueError("State feature mode must be 'object' or 'palm'")
        self.geometry = geometry
        self.mode = mode
        self.control_error = bool(control_error)

    def forward(self, x, issued, previous_wrist, sim):
        if (x.shape[-1], issued.shape[-1], previous_wrist.shape[-1], sim.shape[-1]) != (
            STATE_DIM, COMMAND_DIM, WRIST_CONTEXT_DIM, SIM_CONTEXT_DIM,
        ):
            raise ValueError("Expected current 134D state, issued 64D command, 24D wrist history and 10D physics context")
        issued = issued.expand(*x.shape[:-1], COMMAND_DIM)
        previous_wrist = previous_wrist.expand(*x.shape[:-1], WRIST_CONTEXT_DIM)
        finger_q = x[..., STATE_SLICES["finger_q"]]
        finger_qd = x[..., STATE_SLICES["finger_qd"]]
        wrist_p = x[..., STATE_SLICES["wrist_position"]].unflatten(-1, (2, 3))
        wrist_r = x[..., STATE_SLICES["wrist_rotation"]].unflatten(-1, (2, 3, 3))
        wrist_v = x[..., STATE_SLICES["wrist_linear_velocity"]].unflatten(-1, (2, 3))
        wrist_w = x[..., STATE_SLICES["wrist_angular_velocity"]].unflatten(-1, (2, 3))
        obj_p = x[..., STATE_SLICES["object_position"]]
        obj_r = object_rotation(x)
        obj_v = x[..., STATE_SLICES["object_linear_velocity"]]
        obj_w = x[..., STATE_SLICES["object_angular_velocity"]]
        object_frame = (obj_p.unsqueeze(-2), obj_r.unsqueeze(-3), obj_v.unsqueeze(-2), obj_w.unsqueeze(-2))
        palms = (wrist_p, wrist_r, wrist_v, wrist_w)
        points = self.geometry.landmarks(finger_q, torch.cat((wrist_p, matrix_to_quat(wrist_r)), dim=-1))
        obj_points = _relative_vector(obj_r[..., None, None, :, :], points - obj_p[..., None, None, :])
        sdf = box_signed_distance(obj_points, self.geometry.box_center, self.geometry.box_half_size)
        if self.mode == "object":
            relative_pose, relative_twist = _relative_geometry(*object_frame, *palms)
            local_points = obj_points
        else:
            relative_pose, relative_twist = _relative_geometry(*palms, *object_frame)
            local_points = _relative_vector(wrist_r.unsqueeze(-3), points - wrist_p.unsqueeze(-2))

        sim = sim.expand(*x.shape[:-1], SIM_CONTEXT_DIM)
        physics = torch.cat((_relative_vector(obj_r, sim[..., :3]), sim[..., 3:]), dim=-1)
        object_twist = torch.cat((_relative_vector(obj_r, obj_v), _relative_vector(obj_r, obj_w)), dim=-1)
        finger_target = issued[..., :40]
        target_p, target_r = _wrist_pose(issued[..., 40:])
        previous_p, previous_r = _wrist_pose(previous_wrist)
        basis = obj_r.unsqueeze(-3)
        inverse = basis.transpose(-1, -2)
        if self.control_error:
            finger_control = finger_target - finger_q
            wrist_control = _pose_features(_apply(inverse, target_p - wrist_p),
                                          inverse @ target_r @ wrist_r.transpose(-1, -2) @ basis)
            wrist_history = _pose_features(_apply(inverse, (target_p - previous_p) / CONTROL_DT),
                                          inverse @ target_r @ previous_r.transpose(-1, -2) @ basis)
        else:
            finger_control = finger_target
            wrist_control = _pose_features(_apply(inverse, target_p - object_frame[0]), inverse @ target_r)
            wrist_history = _pose_features(_apply(inverse, previous_p - object_frame[0]), inverse @ previous_r)
        return torch.cat((finger_q, finger_qd, relative_pose, relative_twist, local_points.flatten(-3),
                          sdf.flatten(-2), object_twist, physics, finger_control, wrist_control, wrist_history), dim=-1)
