"""Scratch SuperMimic update, actor inputs and rollout boundary regression tests."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (
    OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE, SURFACE_GEOMETRY_SLICE, observation,
)
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_learner_config, make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import OnlineDynamics, fit_prefill_normalizers
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import OnlineCubeEngine, lambda_targets
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import (
    OnlineActor, migrate_actor_optimizer, migrate_actor_state,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay


LIBRARY = Path(__file__).resolve().parents[2] / "data/hoi/processed/cube1_1085186d_000165_000543"


def test_lambda_stops_across_truncation_and_bootstraps_the_timeout_observation():
    rewards = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
    discounts = torch.tensor([[1., 1., 0.], [1., 1., 1.]])
    timeout = torch.tensor([[False, True, False], [False, False, False]])
    next_values = torch.tensor([[5., 5., 5.], [10., 10., 10.]])

    actual = lambda_targets(rewards, discounts, timeout, next_values, .9, .8)

    torch.testing.assert_close(actual, torch.tensor([[9.82, 5.5, 1.], [11., 11., 11.]]))


def test_surface_observation_migration_keeps_action_and_adam_columns():
    rng = torch.Generator().manual_seed(49)
    source = OnlineActor()
    old_optimizer = torch.optim.AdamW(source.parameters())
    samples = torch.randn(4, OBSERVATION_DIM, generator=rng)
    source.norm.update_masked(samples, torch.ones(len(samples), dtype=torch.bool))
    source(samples).sum().backward()
    old_optimizer.step()

    target = OnlineActor.from_state_dict(migrate_actor_state(source.state_dict()))
    optimizer = torch.optim.AdamW(target.parameters())
    optimizer.load_state_dict(migrate_actor_optimizer(old_optimizer.state_dict()))
    centered = samples.clone()
    centered[:, SURFACE_GEOMETRY_SLICE] = source.norm.mean[SURFACE_GEOMETRY_SLICE]
    torch.testing.assert_close(target.simulation_action(samples), source(centered), rtol=1e-5, atol=1e-6)
    altered = samples.clone()
    altered[:, SURFACE_GEOMETRY_SLICE] = 1e5
    torch.testing.assert_close(target.simulation_action(altered), target.simulation_action(samples), rtol=0., atol=0.)
    assert target.net[0].in_features == OBSERVATION_DIM_WITHOUT_SURFACE
    moments = optimizer.state[target.net[0].weight]
    original = old_optimizer.state[source.net[0].weight]
    for name in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(moments[name], target.simulation_input(original[name]), rtol=0., atol=0.)
    torch.testing.assert_close(moments["step"], original["step"], rtol=0., atol=0.)
    target.simulation_action(samples).sum().backward()
    optimizer.step()


@pytest.mark.parametrize("actor_observation_dim", (OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE))
def test_native_scratch_learning_freezes_warmup_parameters_and_updates_h16_policy(tmp_path, actor_observation_dim):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = load_object_asset("cube1").load_model()
        reference, _ = load_cube1_reference(LIBRARY, model)
        starts = shared_starts(LIBRARY / "rsi_qualification.json", reference)
        cfg = make_learner_config(
            seed=49, wm_only_iters=1, warmup_steps=16, buffer_steps=16, wm_window=2, wm_batch=4,
            pi_batch=4, horizon=16, critic_epochs=1, critic_minibatches=2, amp=False, compile=False,
        )
        physical = make_physical_env(model, reference, starts, num_envs=2, device="cpu", horizon=640)
        world_model = OnlineDynamics(model, physical.device)
        buffer = OnlineReplay(cfg.buffer_steps, physical.num_envs, physical.device)
        engine = OnlineCubeEngine(physical, cfg, tmp_path, world_model=world_model, replay=buffer,
                                  actor_observation_dim=actor_observation_dim)
        assert engine.actor.norm.mean.numel() == actor_observation_dim
        assert engine.critic.norm.mean.numel() == OBSERVATION_DIM
        if actor_observation_dim == OBSERVATION_DIM_WITHOUT_SURFACE:
            _, memory, _ = engine.task.read()
            deploy_state = replace(physical._state, surface_distance=None)
            deploy_obs = observation(deploy_state, engine.task.current_goal(memory), physical.history,
                                     engine.task.simulator_context[:, :3], include_surface_geometry=False)
            torch.testing.assert_close(deploy_obs, engine.actor.simulation_input(engine.obs), rtol=0., atol=0.)
        actor_last = engine.actor.net[-1].weight.detach().clone()
        critic_last = engine.critic.net[-1].weight.detach().clone()
        warmup = engine.collect(cfg.warmup_steps)
        assert int(warmup["physical_solver_substeps"]) == cfg.warmup_steps * physical.num_envs * 10
        assert int(warmup["command_mismatch"]) == 0
        assert int(engine.actor.norm.count) == engine.sim_steps == cfg.warmup_steps * physical.num_envs
        report = fit_prefill_normalizers(
            engine.wm, engine.fail_head, buffer, engine.task.simulator_context, expected_steps=cfg.warmup_steps,
        )
        assert report["fitted_transitions"] > 0
        engine.iteration = 1
        assert engine.fit_world_model()["wm_state_positions"] > 0
        assert engine.wm_updates == 1
        assert engine.policy_updates == engine.critic_updates == 0
        torch.testing.assert_close(engine.actor.net[-1].weight, actor_last, atol=0., rtol=0.)
        torch.testing.assert_close(engine.critic.net[-1].weight, critic_last, atol=0., rtol=0.)
        with pytest.raises(ValueError, match="WM-only"):
            engine.policy_update()
        dynamics_before = tuple(parameter.detach().clone() for parameter in engine.wm.parameters())
        probe = engine.probe_policy_gradients()
        assert int(probe["imagined_transitions"]) == 4 * 16
        assert float(probe["actor_parameter_gradient_norm"]) > 0.
        assert engine.policy_updates == engine.critic_updates == 0

        engine.iteration = 2
        update = engine.policy_update()
        assert engine.policy_updates == 1
        assert engine.critic_updates == 2
        assert float(update["actor_parameter_change"]) > 0.
        assert float(update["action_gradient_nonzero_fraction"]) > 0.
        assert not torch.equal(engine.critic.net[-1].weight, critic_last)
        for before, after in zip(dynamics_before, engine.wm.parameters(), strict=True):
            torch.testing.assert_close(before, after, atol=0., rtol=0.)
    finally:
        torch.set_num_threads(previous_threads)
