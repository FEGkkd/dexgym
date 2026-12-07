import torch

from dexgym.algorithms.supermimic.dex_reference.networks import Critic
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import SURFACE_GEOMETRY_SLICE
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import (
    V1GActor, V1GCritic, migrate_actor_state,
)


def test_critic_uses_actor_columns_for_physical_and_imagined_batches():
    torch.manual_seed(49)
    actor, critic = V1GActor(), V1GCritic()
    obs = torch.randn(3, 4, 757, requires_grad=True)
    kept = actor.simulation_input(obs)
    assert critic.net[0].in_features == critic.norm.mean.numel() == 745
    torch.testing.assert_close(critic.simulation_input(obs), kept, rtol=0, atol=0)
    torch.testing.assert_close(critic(obs), critic(kept), rtol=0, atol=0)
    zeroed = obs.detach().clone()
    zeroed[..., SURFACE_GEOMETRY_SLICE] = 1e4
    torch.testing.assert_close(critic(zeroed), critic(obs), rtol=0, atol=0)
    grad, = torch.autograd.grad(critic(obs).sum(), obs)
    assert grad[..., SURFACE_GEOMETRY_SLICE].count_nonzero() == 0
    assert critic.simulation_input(grad).abs().sum() > 0


def test_legacy_critic_migration_keeps_centered_output_and_norm():
    source, target = Critic(757, amp=False), V1GCritic()
    obs = torch.randn(9, 757)
    source.norm.update(obs)
    target.load_state_dict(migrate_actor_state(source.state_dict()))
    centered = obs.clone()
    centered[..., SURFACE_GEOMETRY_SLICE] = source.norm.mean[SURFACE_GEOMETRY_SLICE]
    torch.testing.assert_close(target(obs), source(centered), rtol=1e-5, atol=1e-6)
    assert target.norm.count == source.norm.count
