"""Opt-in Cube1 training augmentation. No extra policy inputs or deploy filters."""
from dataclasses import dataclass, replace
import torch

from .extremes import largest, smallest


@dataclass(frozen=True)
class ContactTransfer:
    version: int = 1
    static_fraction_at_zero: float = .75
    start_translation_m: float = .0015
    start_rotation_deg: float = .5
    start_noise_probability: float = .65
    wrist_spread_m_per_side: float = .004
    near_m: float = .008
    clear_m: float = .015
    spin_weight: float = .08
    spin_sigma_rad_s: float = 2.
    penetration_at_3mm: float = .03
    penetration_at_5mm: float = .15

    def activate(self, env):
        env.contact_transfer = self
        env.perception.contact_transfer = (self, env.hand_object_geometry)
        if not hasattr(env, 'base_reward'):
            env.base_reward = env.config.reward
        env.config = replace(env.config, reward=replace(
            env.config.reward, penetration_persistent_penalty=self.penetration_at_3mm,
            penetration_immediate_penalty=self.penetration_at_5mm))

    def reset_fields(self, fields, frames, generator):
        # Do not change the qualified frame distribution or perturb a nonzero
        # RSI frame twice. The caller applies its usual RSI noise to those.
        sample = torch.rand(frames.shape, generator=generator, device=frames.device)
        stop = (frames == 0) & (sample < self.static_fraction_at_zero)
        for key in (1, 3, 5):
            x = fields[key]
            fields[key] = torch.where(stop.view(-1, *([1] * (x.ndim - 1))), 0., x)
        return fields

    def spread(self, issued, current, distance, sample):
        # A bounded proxy for grasp compliance, not a second temporal filter.
        # Both hands must be near the cube. One per-episode scalar, shared by
        # the two arms. Preserve midpoint and orientation.
        gap = largest(smallest(distance[..., 1:]))
        gate = ((self.clear_m - gap) / (self.clear_m - self.near_m)).clamp(0., 1.)
        axis = torch.nn.functional.normalize(current[:, 1, :3] - current[:, 0, :3], dim=-1, eps=1.e-5)
        delta = axis * (self.wrist_spread_m_per_side * gate * sample)[:, None]
        xyz = issued[..., :3] + torch.stack((-delta, delta), dim=1)
        return torch.cat((xyz, issued[..., 3:]), dim=-1)

    def spin(self, actual, target):
        # Vector tracking distinguishes forward progress from backspin.
        error = torch.linalg.vector_norm(actual[..., 3:] - target[..., 3:], dim=-1)
        return self.spin_weight * torch.exp(-error / self.spin_sigma_rad_s)
