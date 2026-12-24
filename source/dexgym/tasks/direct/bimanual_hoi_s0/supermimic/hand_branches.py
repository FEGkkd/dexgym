"""Actor with one branch per hand (DEXGYM_HAND_BRANCHES=1).

Each hand has its own weights and sees its own state, reference and history, the object, and its role: how much the
reference engages this hand with the object now and shortly ahead. The hands exchange only a small message, so a change
of one hand's skill cannot rewrite the other hand's output through shared layers. The same network covers left-hand,
right-hand and two-hand work and the switches between them; only the roles differ.
"""

import torch
from torch import nn

from ..mdp import ACTION_DIM, CAMERA_HISTORY, CAMERA_OBS, HAND_ROLE_WIDTH, PREVIEW_WIDTH, TEACHER_OBS, DOMAIN_FACTORS, \
    GOAL_PREVIEW, WRIST_HAND_GROUPS, WRIST_OBS

LEFT, RIGHT, OBJECT, CROSS, ROLE = 0, 1, 2, 3, 4  # owner of an observation column


def _pair(width):
    return [LEFT] * width + [RIGHT] * width


def observation_owners(include_surface):
    """Owner of every observation column, in the order of mdp.observation."""
    if WRIST_OBS:  # everything, the object included, is already in each hand's own frame
        return torch.tensor(_pair(sum(size for _, size in WRIST_HAND_GROUPS)) + [CROSS] * 9 + [ROLE] * HAND_ROLE_WIDTH)
    points = _pair(21 * 3)
    previous_action = _pair(20) + _pair(3) + _pair(3)
    columns = [
        _pair(20), _pair(20), _pair(9), _pair(6), [OBJECT] * 15, _pair(9), [CROSS] * 9,
        _pair(6) if include_surface else [],
        _pair(20), _pair(9), [OBJECT] * 15, points, _pair(9), [CROSS] * 9,
        _pair(20), _pair(3), _pair(3), [OBJECT] * 12, points,
        _pair(20), _pair(9), _pair(6), previous_action, previous_action, [OBJECT] * 3,
        _pair(9) * CAMERA_HISTORY if CAMERA_OBS else [],
        (_pair(20) + _pair(3) + _pair(3) + [OBJECT] * 6) * max(GOAL_PREVIEW - 1, 0) if PREVIEW_WIDTH else [],
        [OBJECT] * (1 + DOMAIN_FACTORS) if TEACHER_OBS else [],
        [ROLE] * HAND_ROLE_WIDTH,
    ]
    return torch.tensor([owner for group in columns for owner in group])


ACTION_OWNERS = torch.tensor(_pair(20) + _pair(3) + _pair(3))


class HandLinear(nn.Module):
    """One linear layer per hand on (batch, 2, features)."""

    def __init__(self, inputs, outputs):
        super().__init__()
        layers = [nn.Linear(inputs, outputs) for _ in range(2)]
        self.weight = nn.Parameter(torch.stack([layer.weight.detach() for layer in layers]))
        self.bias = nn.Parameter(torch.stack([layer.bias.detach() for layer in layers]))

    def forward(self, x):
        return torch.einsum("...hi,hoi->...ho", x, self.weight) + self.bias


class HandTrunk(nn.Module):
    def __init__(self, include_surface, hidden=(768, 512, 256), message=64):
        super().__init__()
        owners = observation_owners(include_surface)
        role = (owners == ROLE).nonzero().flatten().reshape(-1, 2)  # (horizons, hands)
        shared = (owners == OBJECT).nonzero().flatten()
        own = torch.stack([torch.cat(((owners == hand).nonzero().flatten(), shared, role[:, hand], role[:, 1 - hand]))
                           for hand in (LEFT, RIGHT)])
        self.register_buffer("own", own, persistent=False)
        self.register_buffer("cross", (owners == CROSS).nonzero().flatten(), persistent=False)
        self.encode = HandLinear(own.shape[1], hidden[0])
        self.message = HandLinear(hidden[0], message)
        self.mix = HandLinear(hidden[0] + message + len(self.cross), hidden[1])
        self.last = HandLinear(hidden[1], hidden[2])
        self.act = nn.ELU()

    def forward(self, x):
        hidden = self.act(self.encode(x[..., self.own]))
        received = torch.tanh(self.message(hidden)).flip(-2)  # what the other hand says
        cross = x[..., None, self.cross].expand(*hidden.shape[:-1], -1)
        return self.act(self.last(self.act(self.mix(torch.cat((hidden, received, cross), -1)))))


class HandHeads(nn.Module):
    """Outputs of each hand, in the common action layout. `weight` and `bias` start as in the one-network actor."""

    def __init__(self, inputs):
        super().__init__()
        rows = torch.stack([(ACTION_OWNERS == hand).nonzero().flatten() for hand in (LEFT, RIGHT)])
        self.register_buffer("order", rows.flatten().argsort(), persistent=False)
        self.weight = nn.Parameter(torch.stack([nn.init.orthogonal_(torch.empty(ACTION_DIM // 2, inputs), gain=.01)
                                                for _ in range(2)]))
        self.bias = nn.Parameter(torch.zeros(2, ACTION_DIM // 2))

    def forward(self, x):
        out = torch.einsum("...hi,hoi->...ho", x, self.weight) + self.bias
        return out.flatten(-2)[..., self.order]


def two_hand_network(include_surface):
    return nn.Sequential(HandTrunk(include_surface), HandHeads(256))
