from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import RewardConfig
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_task_version import (
    apply_reward_revision, critic_recalibration_fraction, prepare_reward_revision,
)


ITERATIONS = (5000, 6500, 50000)


class GraphWitness:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


@pytest.fixture
def reviewed_checkpoint(tmp_path):
    iteration = 5000
    checkpoint = tmp_path / "checkpoint_05000.pt"
    content = b"test checkpoint"
    checkpoint.write_bytes(content)
    checkpoint_hash = sha256(content).hexdigest()
    evidence = tmp_path / "evaluations" / "05000"
    evidence.mkdir(parents=True)
    (evidence / "completed.json").write_text(json.dumps({
        "iteration": iteration, "checkpoint": checkpoint.name, "task_version": "Task-R0",
        "checkpoint_sha256": checkpoint_hash,
    }), encoding="utf-8")
    (evidence / "evaluation.json").write_text(json.dumps({
        "backend": "Native MuJoCo", "gravity_g": 1, "reference_sha256": "fixture",
        "full": {"start_frame": 0, "planned_control_intervals": 640,
                 "observed_control_intervals": 640, "complete": True},
    }), encoding="utf-8")
    reward = RewardConfig(angular_velocity_rad_s=5)
    physical = SimpleNamespace(config=SimpleNamespace(reward=reward), reference=SimpleNamespace(sha256="fixture"))
    task = SimpleNamespace(reward_config=reward, physical=physical)

    def set_reward_config(config):
        task.reward_config = config
        physical.config.reward = config

    task.set_reward_config = set_reward_config
    engine = SimpleNamespace(
        task=task, task_version="Task-R0", iteration=iteration, cfg=SimpleNamespace(max_iterations=50000),
        buffer=SimpleNamespace(steps_added=10064), policy_updates=4500, critic_calibration_steps=100,
        actor_gradient_graph=GraphWitness(), critic_gradient_graph=GraphWitness(), wm_gradient_graph=GraphWitness(),
        real_critic_batch=object(),
    )
    proposal = {
        "iteration": iteration, "from_version": "Task-R0", "version": "Task-R0.1",
        "checkpoint_sha256": checkpoint_hash, "reward_patch": {"angular_velocity_rad_s": 4.},
        "observed_problem": "Excess rotation", "hypothesis": "Improve angular velocity alignment",
        "expected_effect": "Lower excess rotation", "primary_metric": "Excess rotation ratio",
        "acceptable_regression": "Preserve completion and tracking qualification",
        "rollback_condition": "Fail either preserved qualification",
    }
    return checkpoint, engine, proposal


def test_reward_change_keeps_dynamics_and_rebases_value(reviewed_checkpoint):
    checkpoint, engine, proposal = reviewed_checkpoint
    previous_buffer = engine.buffer
    previous_reward = engine.task.reward_config
    revision = prepare_reward_revision(engine, proposal, checkpoint, formal_iterations=ITERATIONS)
    assert revision.reward == replace(previous_reward, angular_velocity_rad_s=4.)
    assert revision.audit["first_iteration"] == 5001
    assert revision.audit["native_full_observed_controls"] == 640
    assert critic_recalibration_fraction(engine) == 1.

    apply_reward_revision(engine, revision)
    assert engine.task.reward_config == engine.task.physical.config.reward == revision.reward
    assert engine.task_version == "Task-R0.1"
    assert engine.buffer is previous_buffer
    assert engine.real_critic_batch is None
    assert engine.policy_updates == 4500
    assert engine.actor_gradient_graph.resets == 1
    assert engine.critic_gradient_graph.resets == engine.wm_gradient_graph.resets == 0
    assert critic_recalibration_fraction(engine) == 0.
    engine.policy_updates += 25
    assert critic_recalibration_fraction(engine) == .25
    engine.policy_updates += 100
    assert critic_recalibration_fraction(engine) == 1.
    with pytest.raises(ValueError, match="exact audited control boundary"):
        apply_reward_revision(engine, revision)


@pytest.mark.parametrize("new_fields", [
    {"checkpoint_sha256": "wrong"},
    {"from_version": "wrong"},
    {"reward_patch": {"angular_velocity_rad_s": 4., "linear_velocity_m_s": .2}},
    {"reward_patch": {"angular_velocity_rad_s": float("nan")}},
    {"reward_patch": {"angular_velocity_rad_s": True}},
    {"reward_patch": {"object_weight": .55}},
    {"rollback_condition": ""},
])
def test_rejects_unregistered_or_non_scalar_change(reviewed_checkpoint, new_fields):
    checkpoint, engine, proposal = reviewed_checkpoint
    proposal.update(new_fields)
    with pytest.raises(ValueError):
        prepare_reward_revision(engine, proposal, checkpoint, formal_iterations=ITERATIONS)
    assert engine.task_version == "Task-R0"
    assert engine.actor_gradient_graph.resets == 0
    assert engine.real_critic_batch is not None


def test_requires_a_completed_formal_evaluation(reviewed_checkpoint):
    checkpoint, engine, proposal = reviewed_checkpoint
    with pytest.raises(ValueError, match="formal milestone"):
        prepare_reward_revision(engine, proposal, checkpoint, formal_iterations=(6500,))
    marker = checkpoint.parent / "evaluations" / "05000" / "completed.json"
    marker.unlink()
    with pytest.raises(FileNotFoundError):
        prepare_reward_revision(engine, proposal, checkpoint, formal_iterations=ITERATIONS)
