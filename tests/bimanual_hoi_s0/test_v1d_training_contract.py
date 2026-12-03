"""Independent return and likelihood oracles for DexGym's RSL-RL adapter."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import ACTION_DIM, OBSERVATION_DIM
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_train import (
    POLICY_CONTRACT, PPOConfig, TASK_ID, atomic_checkpoint, load_checkpoint_models, make_models,
    timeout_corrected_rewards, to_observation,
)
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import SUBSTEPS
from dexgym.tasks.direct.bimanual_hoi_s0.validation.validate_training import _scalar_contact_summary


def test_d4_contact_oracle_maps_real_pair_order_and_retains_cycle_peak():
    names = ("object", "left_ring", "right_palm", "left_index", "floor")
    layout = SimpleNamespace(object_geom_ids={0}, hand_side=[-1, 0, 1, 0, -1],
                             hand_region=[-1, 3, 5, 1, -1],
                             model=SimpleNamespace(geom=lambda index: SimpleNamespace(name=names[index])))
    samples = [
        [(0, (0, 1), -.001, .10), (0, (1, 0), -.0005, .25), (0, (0, 1), .0006, 9.),
         (0, (1, 3), -.002, 1.), (0, (3, 2), -.003, 2.), (0, (0, 4), -.20, 2.)],
        [(1, (2, 0), .0004, .40), (0, (0, 1), -.0002, .015), (-1, (-1, -1), 0., 0.)],
    ] + [[] for _ in range(SUBSTEPS - 2)]
    loads, peaks, depths, strongest = _scalar_contact_summary(samples, layout, worlds=2)
    assert peaks[:, 0, 0, 3].tolist() == [.25, .015] + [0.] * (SUBSTEPS - 2)
    assert loads[0, 0, 0, 3] == .35
    assert peaks[1, 1, 1, 5] == .40
    assert np.count_nonzero(peaks) == 3
    assert depths.tolist() == [[.001, .002, .003], [0., 0., 0.]]
    assert strongest[0, 0, 0, 3] == ("left_ring", "object")
    assert strongest[1, 1, 1, 5] == ("right_palm", "object")


def test_d4_duty_ignores_load_splitting_and_geometric_near_misses():
    names = ("object", "left_middle")
    layout = SimpleNamespace(object_geom_ids={0}, hand_side=[-1, 0], hand_region=[-1, 2],
                             model=SimpleNamespace(geom=lambda index: SimpleNamespace(name=names[index])))
    samples = [[(0, (0, 1), -.001, .06),
                (1, (1, 0), -.001, .035), (1, (0, 1), -.0008, .025),
                (2, (0, 1), .0001, 0.), (2, (0, 1), .0002, -.08), (2, (0, 1), .0006, .1)]]
    samples.extend([] for _ in range(SUBSTEPS - 1))
    loads, peaks, _, _ = _scalar_contact_summary(samples, layout, worlds=3)
    assert np.allclose(loads[0, :, 0, 2], [.06, .06, 0.], rtol=0., atol=1e-12)
    assert peaks[0, :, 0, 2].tolist() == [.06, .035, 0.]
    assert (loads[:, :, 0, 2] > .05).mean(axis=0).tolist() == [.1, .1, 0.]


def _make_algorithm(num_worlds, horizon):
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage

    config = PPOConfig(rollout=horizon, hidden=(16,), epochs=1, mini_batches=1)
    start = torch.linspace(-.2, .2, num_worlds * OBSERVATION_DIM).reshape(num_worlds, OBSERVATION_DIM)
    actor, critic = make_models(start, config)
    obs = to_observation(start)
    storage = RolloutStorage("rl", num_worlds, horizon, obs, (ACTION_DIM,), device="cpu")
    return actor, critic, PPO(actor, critic, storage, gamma=config.gamma, lam=config.gae_lambda,
                              num_learning_epochs=1, num_mini_batches=1, device="cpu"), obs, config


def _analytic_gaussian(sample, mean, std):
    sample, mean, std = (x.detach().double().cpu().numpy() for x in (sample, mean, std))
    return np.sum(-.5 * ((sample - mean) / std) ** 2 - np.log(std) - .5 * math.log(2 * math.pi), axis=-1)


@torch.no_grad()
def test_v1d_rsl_rollout_likelihood_uses_raw_gaussian_samples():
    torch.manual_seed(964)
    actor, _, algorithm, obs, _ = _make_algorithm(4, 1)
    last = [layer for layer in actor.mlp.modules() if isinstance(layer, nn.Linear)][-1]
    last.bias[0], last.bias[1] = 1.7, -1.8
    raw = algorithm.act(obs)
    old_mean, old_std = actor.distribution.mean.clone(), actor.distribution.std.clone()
    assert bool((raw.abs() > 1).any())
    algorithm.process_env_step(obs, torch.zeros(len(raw)), torch.zeros(len(raw), dtype=torch.bool), {})

    storage = algorithm.storage
    stored = storage.actions[0]
    assert torch.equal(stored, raw)
    old_lp = storage.actions_log_prob[0].reshape(-1).double().cpu().numpy()
    expected = _analytic_gaussian(raw, old_mean, old_std)
    assert np.allclose(old_lp, expected, atol=4e-5, rtol=0)

    actor(obs, stochastic_output=True)
    same = actor.get_output_log_prob(stored).reshape(-1)
    assert np.allclose(np.exp(same.double().cpu().numpy() - old_lp), 1.0, atol=4e-5, rtol=0)
    clipped_logprob = _analytic_gaussian(raw.clamp(-1, 1), old_mean, old_std)
    assert np.max(np.abs(clipped_logprob - old_lp)) > 1.0  # A clipped-storage bug is detectably wrong.

    last.bias[0] += .09
    actor(obs, stochastic_output=True)
    changed = actor.get_output_log_prob(stored).reshape(-1).double().cpu().numpy()
    expected = _analytic_gaussian(raw, actor.distribution.mean, actor.distribution.std)
    assert np.allclose(changed - old_lp, expected - old_lp, atol=4e-5, rtol=0)


def _hand_returns(reward, values, successor_values, terminated, truncated, terminal_values, gamma, lam):
    """Scalar GAE with separate state-bootstrap and trace-continuation decisions."""
    steps, worlds = reward.shape
    returns = np.empty((steps, worlds), dtype=float)
    for world in range(worlds):
        next_advantage = 0.
        for tick in reversed(range(steps)):
            hard_end = terminated[tick, world]
            timeout = truncated[tick, world]
            successor = 0. if hard_end else (terminal_values[tick, world] if timeout
                                              else successor_values[tick, world])
            td = reward[tick, world] + gamma * successor - values[tick, world]
            next_advantage = td + (0. if hard_end or timeout else gamma * lam * next_advantage)
            returns[tick, world] = next_advantage + values[tick, world]
    return returns


@torch.no_grad()
def test_v1d_rsl_gae_bootstraps_final_observation_only_for_timeout():
    _, critic, algorithm, obs, config = _make_algorithm(4, 3)
    values = np.array([[.4, -.1, .8, -.2], [77., .3, -.2, .2], [-.7, 88., .1, .3]], dtype=np.float32)
    raw = np.array([[.2, 1.0, -.5, -.1], [-.7, 1.1, .0, .4], [.9, .1, -.3, .7]], dtype=np.float32)
    terminated = np.zeros_like(values, dtype=bool)
    truncated = np.zeros_like(terminated)
    truncated[0, 0] = True  # Next auto-reset state's V is deliberately 77.
    terminated[1, 1] = True  # True end with next auto-reset state's V deliberately 88.
    truncated[2, 2] = True  # Timeout at the rollout boundary.
    terminal = np.array([[3.0, 4.0, 5.0, 6.0], [7.0, 9.0, 10.0, 11.0], [12., 13., 2.0, 15.]])
    for tick in range(len(raw)):
        algorithm.act(obs)
        algorithm.transition.values = torch.from_numpy(values[tick, :, None].copy())
        corrected = timeout_corrected_rewards(torch.from_numpy(raw[tick]),
                                               torch.tensor(terminal[tick], dtype=torch.float32)[:, None],
                                               torch.from_numpy(truncated[tick]), config.gamma)
        done = torch.from_numpy(terminated[tick] | truncated[tick])
        algorithm.process_env_step(obs, corrected, done, {})
    algorithm.compute_returns(obs)

    following = np.concatenate((values[1:], critic(obs).detach().numpy().reshape(1, -1)))
    expected = _hand_returns(raw, values, following, terminated, truncated, terminal,
                             config.gamma, config.gae_lambda)
    actual = algorithm.storage.returns.squeeze(-1).cpu().numpy()
    assert np.allclose(actual, expected, atol=1e-5, rtol=0)
    assert np.isclose(actual[0, 0], raw[0, 0] + config.gamma * terminal[0, 0], atol=1e-5)
    assert np.isclose(actual[1, 1], raw[1, 1], atol=1e-5)
    assert np.isclose(actual[2, 2], raw[2, 2] + config.gamma * terminal[2, 2], atol=1e-5)
    assert torch.isfinite(algorithm.storage.advantages).all()


@torch.no_grad()
def test_v1d_checkpoint_retains_normalized_eval_and_distribution(tmp_path):
    from dataclasses import asdict

    actor, critic, algorithm, obs, config = _make_algorithm(4, 1)
    actor.update_normalization(obs)
    critic.update_normalization(obs)
    actor.eval()
    critic.eval()
    expected_actor, expected_critic = actor(obs).clone(), critic(obs).clone()
    path = tmp_path / "smoke.pt"
    payload = dict(task_id=TASK_ID, ppo_config=asdict(config), actor=actor.state_dict(),
                   critic=critic.state_dict(), optimizer=algorithm.optimizer.state_dict())
    atomic_checkpoint(payload, path)
    with pytest.raises(ValueError, match=POLICY_CONTRACT):
        load_checkpoint_models(path, "cpu")
    payload["policy_contract"] = POLICY_CONTRACT
    atomic_checkpoint(payload, path)
    restored_actor, restored_critic, contents = load_checkpoint_models(path, "cpu")
    assert "optimizer" in contents
    torch.testing.assert_close(restored_actor(obs), expected_actor, rtol=0, atol=0)
    torch.testing.assert_close(restored_critic(obs), expected_critic, rtol=0, atol=0)
