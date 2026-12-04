import os
from itertools import combinations, product
from pathlib import Path

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import advance, reset_progress
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.adaptive_reset import (
    AdaptiveReset, AdaptiveResetConfig, enable_full_reference,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import DELTA_SLICES, StateCodec
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import R0_REWARD, make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_physical_checkpoint import (
    capture_physical_checkpoint, restore_physical_checkpoint,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.replay import PhysicalReplayEnv
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physical_snapshot import capture_snapshot, restore_snapshot


LIBRARY = Path(__file__).resolve().parents[2] / "data/hoi/processed/cube1_1085186d_000165_000543"


@pytest.fixture(scope="module")
def cube1():
    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(LIBRARY, model)
    return model, reference, shared_starts(LIBRARY / "rsi_qualification.json", reference)


def test_full_reference_preserves_qualified_and_near_end_physical_resets(cube1):
    env = make_physical_env(*cube1, num_envs=2, device="cpu")
    assert env.config.horizon == 150 and env.starts.max() < 491
    enable_full_reference(env)
    assert env.config.horizon == 640 and env.config.gravity == 1.
    assert env.starts.tolist() == [int(index) for index in cube1[2] if index < 640]
    final_start = int(env.starts.max())
    assert final_start > 490
    obs = env.reset(frames=[0, final_start])
    assert obs.shape == (2, 757)
    assert env.progress.cursor.tolist() == [0, final_start]
    indices = torch.tensor([0, final_start])
    expected = env.ref
    torch.testing.assert_close(env._state.finger_qd, expected["qd_ref"][indices])
    torch.testing.assert_close(env._state.wrist_twist, expected["wrist_twist_ref"][indices])
    torch.testing.assert_close(env._state.object_twist, expected["object_twist_ref"][indices])
    torch.testing.assert_close(env.history.previous_command.finger_q, expected["q_ref"][indices])
    torch.testing.assert_close(env.history.previous_command.wrist_pose, expected["wrist_pose_ref"][indices])
    with pytest.raises(ValueError, match="qualified"):
        env.reset(frames=640)
    with pytest.raises(ValueError, match="normal gravity"):
        env.set_curriculum(640, .75)


def test_full_reference_progress_boundary_has_zero_bootstrap(cube1):
    env = make_physical_env(*cube1, num_envs=2, device="cpu")
    enable_full_reference(env)
    env.reset(frames=0)
    goal = env._goal(torch.zeros(2, dtype=torch.long))
    progress = reset_progress(torch.tensor([0, 639]))
    for interval in range(640):
        result = advance(progress, env._state, goal, None, env.config.horizon, num_states=env.num_states)
        progress = result.progress
        assert not result.failure.any()
        assert not result.truncated.any()
        assert bool(result.reference_end[0]) == (interval == 639)
        assert bool(result.reference_end[1]) == (interval == 0)
        if interval in (0, 639):
            assert not result.bootstrap[result.reference_end].any()
    assert progress.cursor.tolist() == [640, 640]
    assert progress.steps.tolist() == [640, 1]


def test_adaptive_sampling_uses_causal_phase_and_exact_rng_resume():
    count = 8192
    available = torch.arange(640)
    starts = available[available % 3 != 1]
    config = AdaptiveResetConfig(refresh_every=1)
    sampler = AdaptiveReset(starts, 641, count, 32, R0_REWARD, config)
    mask = torch.ones(count, dtype=torch.bool)
    cold = sampler.sample(mask)
    assert torch.isin(cold, starts).all()
    metrics = sampler.metrics()
    assert not metrics["ready"]
    assert metrics["mixture_counts"]["adaptive_rsi"] == 0
    assert metrics["mixture_counts"]["first_frame"] / count == pytest.approx(.25, abs=.015)
    assert metrics["mixture_counts"]["uniform_rsi"] / count == pytest.approx(.50, abs=.015)
    assert metrics["mixture_counts"]["adaptive_cold_fallback"] / count == pytest.approx(.25, abs=.015)

    phase = torch.arange(count) % 8
    difficult = phase == 5
    silence = torch.zeros(count)
    load = torch.zeros(count, 2, dtype=torch.bool)
    signals = dict(cursor=phase * 32 + 1, active=mask, failure=difficult, dropped=difficult, feasible=mask,
                   valid=mask, error=(difficult * .12, difficult * .6, silence, silence), reward=1. - difficult.float())
    sampler.observe(**signals, loaded=load)
    partial_reset = difficult & (torch.arange(count) < count // 2)
    sampler.clear_contact(partial_reset)
    load[:, 1] = difficult
    sampler.observe(**signals, loaded=load)
    metrics = sampler.metrics()
    hard = metrics["phases"][5]
    assert metrics["ready"] and hard["failures"] == hard["drops"] == hard["visits"] == count // 4
    assert hard["contact_switches"] == hard["contact_pairs"] == count // 16
    assert hard["adaptive_probability"] > metrics["phases"][1]["adaptive_probability"]
    probabilities = sampler.probabilities
    assert float(probabilities.sum()) == pytest.approx(1., abs=1.e-6)
    assert float(probabilities.min()) >= .50 / len(probabilities)
    assert float(probabilities.max()) <= .12

    state = sampler.state_dict()
    actual = sampler.sample(mask)
    restored = AdaptiveReset(starts, 641, count, 999, R0_REWARD, config)
    restored.load_state_dict(state)
    assert torch.equal(restored.sample(mask), actual)
    assert restored.metrics() == sampler.metrics()
    assert torch.isin(actual, starts).all()
    assert sampler.metrics()["mixture_counts"]["adaptive_rsi"] / count == pytest.approx(.25, abs=.015)


@pytest.mark.skipif(os.environ.get("DEXGYM_TEST_WARP_RESUME") != "1" or not torch.cuda.is_available(),
                    reason="Run the Warp resume test in a dedicated GPU slot")
def test_warp_checkpoint_exactly_reconstructs_task_state_and_next_interval(cube1, tmp_path):
    def make_wrapper():
        env = make_physical_env(*cube1, num_envs=4)
        enable_full_reference(env, adaptive=True)
        return PhysicalReplayEnv(env)

    source = make_wrapper()
    source.reset()
    zero = torch.zeros((4, 52), device="cuda:0")
    for _ in range(4):
        source.step(zero)
    payload = capture_physical_checkpoint(source)
    path = tmp_path / "physical.pt"
    torch.save(payload, path)
    fresh = make_wrapper()
    observation = restore_physical_checkpoint(fresh, torch.load(path, weights_only=True))
    assert torch.equal(observation, source._observation)
    assert torch.equal(fresh.episode_id, source.episode_id)
    assert fresh.physical_env.reset_sampler.metrics() == source.physical_env.reset_sampler.metrics()
    recorded = capture_physical_checkpoint(fresh)
    assert all(torch.equal(values, recorded["fields"][name]) for name, values in payload["fields"].items())
    action = torch.linspace(-.05, .05, 52, device="cuda:0").expand(4, -1)

    def repeated_endpoints(wrapper):
        physical = wrapper.physical_env
        branch = capture_snapshot(physical)
        sampler = physical.reset_sampler.state_dict()
        endpoints = []
        for _ in range(6):
            restore_snapshot(physical, branch)
            physical.reset_sampler.load_state_dict(sampler)
            endpoints.append(StateCodec.encode(physical.step(action).state))
        restore_snapshot(physical, branch)
        physical.reset_sampler.load_state_dict(sampler)
        return endpoints

    source_noise = repeated_endpoints(source)
    fresh_noise = repeated_endpoints(fresh)
    _, score, terminal, truncated, _ = source.step(action)
    _, restored_score, restored_terminal, restored_truncated, _ = fresh.step(action)
    assert torch.equal(fresh.transition["u"], source.transition["u"])
    assert torch.equal(restored_terminal, terminal)
    assert torch.equal(restored_truncated, truncated)
    assert torch.equal(fresh.episode_id, source.episode_id)
    torch.testing.assert_close(restored_score, score, rtol=1.e-5, atol=1.e-5)
    repeated = torch.stack([StateCodec.difference(a, b).abs().amax(0)
                            for endpoints in (source_noise, fresh_noise) for a, b in combinations(endpoints, 2)])
    cross = torch.stack([StateCodec.difference(a, b).abs().amax(0) for a, b in product(source_noise, fresh_noise)])
    resumed = StateCodec.difference(source.transition["x1"], fresh.transition["x1"]).abs().amax(0)
    report = {name: {"same_solver_max": float(repeated[:, columns].amax()),
                     "cross_solver_pair_max": float(cross[:, columns].amax()),
                     "resumed": float(resumed[columns].max())} for name, columns in DELTA_SLICES.items()}
    print("Warp checkpoint next-interval solver envelope", report)
    # Physics positions and orientations should stay within the repeat envelope
    # from all separately replayed branches, up to quaternion roundoff. Report
    # velocities in their own physical units rather than mixing them with pose.
    calibration = torch.cat((repeated, cross)).amax(0)
    roundoff = 8. * torch.finfo(resumed.dtype).eps
    torch.testing.assert_close((resumed - calibration).clamp_min(0.), torch.zeros_like(resumed),
                               rtol=0., atol=roundoff)
