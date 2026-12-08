"""Training-only recorded PD support for the optional Round 3 curriculum."""

import torch

from .mdp import orientation_error


CONFIG = dict(fade_updates=4000, position_kp=64., position_kd=16.,
              rotation_kp=64., rotation_kd=16., force_bodyweights=1., moment_arm_m=.03)


def scale(iteration):
    return max(0., 1. - iteration / CONFIG["fade_updates"])


def bounded_vector(vector, limit):
    magnitude = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector * (limit / magnitude.clamp_min(1.e-12)).clamp_max(1.)


def wrench(state, goal, active, gain, mass, inertia):
    pos = goal.object_pose[..., :3] - state.object_pose[..., :3]
    rot = orientation_error(state.object_pose[..., 3:], goal.object_pose[..., 3:])
    diff = goal.object_twist - state.object_twist
    maximum = mass * (9.81 * CONFIG["force_bodyweights"])
    force = mass * (CONFIG["position_kp"] * pos + CONFIG["position_kd"] * diff[..., :3])
    torque = inertia * (CONFIG["rotation_kp"] * rot + CONFIG["rotation_kd"] * diff[..., 3:])
    result = torch.cat((bounded_vector(force, maximum),
                        bounded_vector(torque, maximum * CONFIG["moment_arm_m"])), dim=-1)
    return torch.where(active.unsqueeze(-1), result * gain, 0.)
