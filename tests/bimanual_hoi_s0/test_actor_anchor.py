"""DEXGYM_ACTOR_ANCHOR: the pull towards a kept policy is the gradient of weight * squared distance, summed over time, averaged over the batch."""
import copy

import torch
from torch import nn

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import anchor_pull


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 16), nn.ELU(), nn.Linear(16, 5))

    def simulation_action(self, x):
        return torch.tanh(self.net(x))


def test_pull_is_the_gradient_of_the_cost():
    torch.manual_seed(0)
    actor, anchor, seen = Policy(), Policy().requires_grad_(False), torch.randn(4, 6, 7)
    alive = torch.rand(4, 6) > .3
    pull, distance = anchor_pull(actor, anchor, .05, seen, alive)
    gap = (actor.simulation_action(seen) - anchor.simulation_action(seen)).square().sum(-1) * alive
    expected = torch.autograd.grad(.05 * gap.sum(0).mean(), tuple(actor.parameters()))
    for a, b in zip(pull, expected, strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(distance, (gap.sum() / alive.sum()).detach())


def test_no_pull_at_the_anchor():
    actor = Policy()
    pull, distance = anchor_pull(actor, copy.deepcopy(actor).requires_grad_(False), 1., torch.randn(3, 2, 7), torch.ones(3, 2, dtype=torch.bool))
    assert distance == 0. and all(not p.any() for p in pull)
