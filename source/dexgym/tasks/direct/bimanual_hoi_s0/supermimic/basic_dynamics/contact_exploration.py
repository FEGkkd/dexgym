"""Frozen actions that seek right-hand support and bilateral interaction in Warp."""

import torch

from ...mdp import conjugate, rotate


TARGETS = ("ordinary", "right_support", "load_transfer", "bilateral_rotation")
PROFILE_WEIGHTS = (0.56, 0.23, 0.21)


def _unit(vector):
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)


class ContactExploration:
    """Seek desired contacts using only current measured physical feedback."""

    def __init__(self, lanes, device, seed):
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.episode = torch.full((lanes,), -1, device=device, dtype=torch.long)
        self.age = torch.zeros_like(self.episode)
        self.period = torch.full_like(self.episode, 16)
        self.profile = torch.zeros_like(self.episode)
        self.target = torch.zeros_like(self.episode)
        self.axis = torch.zeros_like(self.episode)
        self.sign = torch.ones(lanes, device=device)
        self.unload = torch.zeros(lanes, 2, device=device)
        self.axes = torch.eye(3, device=device)
        self.weights = torch.tensor(PROFILE_WEIGHTS, device=device)
        # Canonical Wuji order is thumb CMC/MCP/IP, then MCP/PIP/DIP per digit.
        self.flexion = torch.tensor(
            [[.25, 0., .55, .55]] + [[1., 0., .75, .55]] * 4, device=device
        ).flatten()

    def __call__(self, raw, teacher, episode, enabled, wrist_pose, object_pose, goal_wrist,
                 contact_mode, contact_known):
        new = self.episode != episode
        device, size = self.episode.device, self.episode.shape
        next_profile = 1 + torch.multinomial(self.weights, len(self.episode), replacement=True,
                                              generator=self.generator)
        self.profile = torch.where(new, next_profile, self.profile)
        self.target = torch.where(enabled, self.profile, 0)
        self.period = torch.where(new, 12 + 4 * torch.randint(3, size, device=device, generator=self.generator),
                                  self.period)
        self.axis = torch.where(new, torch.randint(3, size, device=device, generator=self.generator), self.axis)
        sign = 2 * torch.randint(2, size, device=device, generator=self.generator) - 1
        self.sign = torch.where(new, sign, self.sign)
        self.age = torch.where(new, 0, self.age + 1)
        self.episode = episode

        loaded = ((contact_mode[:, None] & torch.tensor([1, 2], device=device)) != 0)
        loaded &= contact_known[:, None]
        transfer_to_left = (self.target == 2) & (self.age.div(self.period, rounding_mode="floor") % 2 == 1)
        primary = torch.stack((transfer_to_left, ~transfer_to_left), dim=-1)
        bilateral = self.target == 3
        needs_support = (self.target == 1) | (self.target == 2)
        pressure = primary & needs_support[:, None]
        support_loaded = (loaded & pressure).any(dim=-1)
        release = ~primary & needs_support[:, None] & support_loaded[:, None]
        old_unload = torch.where(new[:, None], 0., self.unload)
        self.unload = .8 * old_unload + .2 * release.float()

        away = _unit(wrist_pose[..., :3] - object_pose[:, None, :3])
        tangent = _unit(torch.linalg.cross(self.axes[self.axis, None].expand_as(away), away))
        reach = torch.where(loaded, .2, .68) * pressure
        world_shift = (self.unload * .92 - reach)[..., None] * away
        bilateral_shift = -.20 * away + self.sign[:, None, None] * tangent * torch.where(
            loaded.all(-1)[:, None, None], .32, .13
        )
        world_shift = torch.where(bilateral[:, None, None], bilateral_shift, world_shift)
        local_shift = rotate(conjugate(goal_wrist[..., 3:]), world_shift)
        squeeze = .45 * pressure - .80 * self.unload + .20 * bilateral[:, None]
        finger_delta = (squeeze[..., None] * self.flexion).flatten(1)
        delta = torch.cat((finger_delta, local_shift.flatten(1), torch.zeros_like(teacher[:, 46:])), dim=-1)
        target_action = (teacher.clamp(-.70, .70) + delta).clamp(-1., 1.)
        return torch.where(enabled[:, None], target_action, raw)
