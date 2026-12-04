"""Current-state Cube1 contact cues for the learned wrench head."""

import torch
from torch import nn
from torch.nn.functional import one_hot

from ...mdp import orientation_error
from ..codec import STATE_DIM, STATE_SLICES, _issued_wrist_pose
from ..contact_geometry import BASE_DYNAMICS_DIM, CONTACT_DYNAMICS_DIM, LANDMARK_POSITION_DIM


LANDMARKS = (0, 4, 8, 12, 16, 20)
WRENCH_FEATURE_DIM = 2 * len(LANDMARKS) * 10 + 40 + 12


def _vector(transform, local):
    return (transform @ local[..., None]).squeeze(-1)


def box_surface_normal(point, box_center, box_half_size):
    offset = point - box_center
    distance = offset.abs() - box_half_size
    side = torch.where(offset < 0., -1., 1.)
    outside = distance.clamp_min(0.) * side
    length = outside.norm(dim=-1, keepdim=True)
    face = one_hot(distance.argmax(-1), num_classes=3).to(point.dtype) * side
    return torch.where(length > 0., outside / length.clamp_min(1.e-12), face)


class WrenchFeatures(nn.Module):
    """Levers, candidate normals and rigid wrist transport relative to the object.

    Landmark linear velocity uses the actual wrist twist with a rigid offset.
    Finger articulation velocity remains in the original 134D state, not in
    this approximate landmark velocity cue.
    """

    def __init__(self, geometry, com_local):
        super().__init__()
        self.register_buffer("box_center", geometry.box_center.detach().clone().float())
        self.register_buffer("box_half_size", geometry.box_half_size.detach().clone().float())
        self.register_buffer("com_local", torch.as_tensor(com_local, dtype=torch.float32).clone())
        self.register_buffer("landmarks", torch.tensor(LANDMARKS))

    def forward(self, state, issued, dynamics):
        if dynamics.shape[-1] != CONTACT_DYNAMICS_DIM:
            raise ValueError("Wrench cues require the existing current-state contact geometry")
        pose = dynamics[..., BASE_DYNAMICS_DIM:BASE_DYNAMICS_DIM + LANDMARK_POSITION_DIM]
        point = pose.unflatten(-1, (2, 21, 3)).index_select(-2, self.landmarks)
        object_position = state[..., STATE_SLICES["object_position"]]
        object_rotation = state[..., STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3))
        rotation = object_rotation[..., None, None, :, :]
        world_point = object_position[..., None, None, :] + _vector(rotation, point)
        lever = point - self.com_local
        normal = box_surface_normal(point, self.box_center, self.box_half_size)

        wrist_position = state[..., STATE_SLICES["wrist_position"]].unflatten(-1, (2, 3))
        wrist_linear = state[..., STATE_SLICES["wrist_linear_velocity"]].unflatten(-1, (2, 3))
        wrist_angular = state[..., STATE_SLICES["wrist_angular_velocity"]].unflatten(-1, (2, 3))
        wrist_offset = world_point - wrist_position[..., :, None, :]
        wrist_motion = wrist_linear[..., :, None, :] + torch.linalg.cross(
            wrist_angular[..., :, None, :], wrist_offset, dim=-1,
        )
        linear = state[..., STATE_SLICES["object_linear_velocity"]][..., None, None, :]
        angular = state[..., STATE_SLICES["object_angular_velocity"]][..., None, None, :]
        object_offset = world_point - object_position[..., None, None, :]
        object_motion = linear + torch.linalg.cross(angular, object_offset, dim=-1)
        relative = _vector(rotation.transpose(-2, -1), wrist_motion - object_motion)
        normal_speed = (relative * normal).sum(-1, keepdim=True)
        tangent = relative - normal * normal_speed
        geometry = torch.cat((normal, normal_speed / .5, tangent / .5, lever / .05), -1).flatten(-3)

        goal_fingers = (issued[..., :40] - state[..., STATE_SLICES["finger_q"]]) / .25
        previous = _issued_wrist_pose(dynamics[..., STATE_DIM:STATE_DIM + 24])
        goal = _issued_wrist_pose(issued[..., 40:])
        wrist_translation = (goal[..., :3] - previous[..., :3]).flatten(-2) / .02
        wrist_rotation = orientation_error(previous[..., 3:], goal[..., 3:]).flatten(-2) / .17
        return torch.cat((geometry, goal_fingers, wrist_translation, wrist_rotation), -1)
