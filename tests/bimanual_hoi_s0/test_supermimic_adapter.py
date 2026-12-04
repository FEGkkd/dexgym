"""V1-E observation, command, memory and R0 reward parity on physical Cube1 solves."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_train import to_observation
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import R0_REWARD, load_teacher, make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import CubeTask, MEMORY_DIM, task_memory


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "data/hoi/processed/cube1_1085186d_000165_000543"
TEACHER = ROOT / "models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt"
BASELINE = ROOT / "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000/recovery.json"


@pytest.fixture(scope="module")
def cube():
    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(LIBRARY, model)
    starts = shared_starts(LIBRARY / "rsi_qualification.json", reference)
    return model, reference, starts


def physical_task(cube, horizon=150):
    env = make_physical_env(*cube, num_envs=2, device="cpu", horizon=horizon)
    return env, CubeTask(env)


def test_r0_and_ppo_deterministic_normalized_action(cube):
    assert asdict(R0_REWARD) == json.loads(BASELINE.read_text(encoding="utf-8"))["reward"]
    env, task = physical_task(cube)
    teacher, payload = load_teacher(TEACHER, env.reference, env.device)
    task.teacher = teacher
    actor = task.make_actor()
    assert actor.model is not teacher and payload["update"] == 6000
    obs = env.reset(frames=torch.tensor([0, 118]))
    expected = teacher(to_observation(obs))
    torch.testing.assert_close(actor(obs), expected, atol=0., rtol=0.)
    torch.testing.assert_close(actor(to_observation(obs)), expected, atol=0., rtol=0.)


def test_native_observation_command_reward_and_single_step_memory(cube):
    env, task = physical_task(cube)
    obs = env.reset(frames=torch.tensor([0, 118]))
    x, memory, auxiliary = task.read()
    rebuilt = task.policy_observation(x, memory, auxiliary)
    assert rebuilt.shape == (2, 757)
    torch.testing.assert_close(rebuilt, obs, atol=2.5e-5, rtol=2e-5)
    assert task.dynamics(x, task.simulator_context, auxiliary).shape == (2, 168)
    # The remembered reference index may differ while a measured dynamics input stays fixed.
    alternate = {**memory, "cursor": memory["cursor"] + 1}
    assert not torch.equal(task.current_goal(memory).object_pose, task.current_goal(alternate).object_pose)
    torch.testing.assert_close(task.auxiliary(alternate), auxiliary)
    packed = task.encode_memory(memory)
    assert packed.shape == (2, MEMORY_DIM)
    rebased = task.decode_memory(packed)
    for key in memory:
        torch.testing.assert_close(rebased[key], memory[key], atol=0., rtol=0.)

    action = torch.linspace(-.18, .18, 52).repeat(2, 1)
    decoded = task.decode(action, memory)
    target, issued = task.control_target(action, memory, task.encoder_bias)
    step = env.step(action, auto_reset=True)
    for name in ("raw_action", "bounded_action", "command_infeasible", "issued_wrist_twist"):
        torch.testing.assert_close(getattr(decoded, name), getattr(step.action, name))
    for name in ("requested", "issued"):
        torch.testing.assert_close(task.commands.encode(getattr(decoded, name)),
                                   task.commands.encode(getattr(step.action, name)))
    torch.testing.assert_close(issued, task.commands.encode(step.action.issued))

    next_x = task.codec.encode(step.state).requires_grad_()
    measured = task.evaluate_transition(next_x, memory, decoded, step.contacts)
    torch.testing.assert_close(measured.scores.total, step.reward.total, atol=2.5e-5, rtol=2e-5)
    for name in step.reward.regularizers:
        torch.testing.assert_close(measured.scores.regularizers[name], step.reward.regularizers[name])
    for name in ("failure", "reference_end", "truncated", "bootstrap", "numerical_failure"):
        torch.testing.assert_close(getattr(measured.transition, name), getattr(step.transition, name))

    imagined_reward, outcome, _ = task.reward(next_x, memory, action, target, None, None)
    torch.testing.assert_close(imagined_reward, step.reward.total, atol=2.5e-5, rtol=2e-5)
    next_memory = task.advance_memory(next_x, memory, action, target, outcome, None)
    torch.testing.assert_close(next_memory["cursor"], memory["cursor"] + 1)
    torch.testing.assert_close(next_memory["steps"], memory["steps"] + 1)
    torch.testing.assert_close(next_memory["previous_previous_action"], memory["previous_action"])
    torch.testing.assert_close(task.replay_auxiliary(auxiliary, issued), task.auxiliary(next_memory),
                               atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(task.policy_observation(next_x, next_memory, auxiliary),
                               step.terminal_observation, atol=2.5e-5, rtol=2e-5)
    (grad_x,) = torch.autograd.grad(imagined_reward.sum(), next_x)
    assert torch.isfinite(grad_x).all() and grad_x[..., 116:119].abs().max() > 0

    raw = action.requires_grad_()
    _, differentiable_issued = task.control_target(raw, memory, task.encoder_bias)
    (grad_a,) = torch.autograd.grad(differentiable_issued.sum(), raw)
    assert torch.isfinite(grad_a).all() and grad_a[:, :40].abs().sum() > 0

    new_config = replace(R0_REWARD, position_m=.045)
    task.set_reward_config(new_config)
    assert env.config.reward == task.reward_config == new_config
    revised = task.evaluate_transition(next_x, memory, decoded, step.contacts).scores
    assert (revised.object_tracking > measured.scores.object_tracking).all()
    torch.testing.assert_close(revised.hand_tracking, measured.scores.hand_tracking)


def test_grouped_state_loss_has_equal_finger_and_object_group_weight():
    delta = torch.zeros(2, 116)
    delta[0, :40] = 1.
    delta[1, 104:107] = 1.
    loss, groups = CubeTask.world_model_state_loss(delta, torch.ones(116))
    torch.testing.assert_close(groups["finger_position"], torch.tensor([1., 0.]))
    torch.testing.assert_close(groups["object_position"], torch.tensor([0., 1.]))
    torch.testing.assert_close(loss, torch.tensor([.1, .1]))


def test_terminal_pre_reset_state_and_bootstrap(cube):
    env, task = physical_task(cube, horizon=1)
    env.reset(frames=torch.tensor([0, env.num_states - 2]))
    _, memory, _ = task.read()
    action = torch.zeros(2, 52)
    assert not task.imagination_start_mask(memory, reserve=1).any()
    step = env.step(action, auto_reset=True)
    assert step.transition.reference_end.tolist() == [False, True]
    assert step.transition.truncated.tolist() == [True, False]
    assert step.transition.terminated.tolist() == [False, True]
    assert step.transition.bootstrap.tolist() == [True, False]
    next_x = task.codec.encode(step.state)
    terminal = task.evaluate_transition(next_x, memory, step.action, step.contacts)
    assert task.imagination_done(terminal).tolist() == [0., 1.]
    before_reset = task_memory(terminal.transition.progress, terminal.history)
    torch.testing.assert_close(task.policy_observation(next_x, before_reset, None),
                               step.terminal_observation, atol=2.5e-5, rtol=2e-5)
    assert not torch.equal(task.codec.encode(env._state), next_x)
