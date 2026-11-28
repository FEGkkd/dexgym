"""Focused controls for the independent-intent candidate's task boundary."""

from pathlib import Path

import torch

from dexgym.tasks.direct.wholebody_s05.p02.model import RobotModel
from dexgym.tasks.direct.wholebody_s05.v1.learning.readiness_preflight import synthetic_cases
from dexgym.tasks.direct.wholebody_s05.v1.task.intent_candidate import IntentResidualTask
from dexgym.tasks.direct.wholebody_s05.v1.task.observation import geometry_mask, velocity_mask
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import ServoProfile
from dexgym.tasks.direct.wholebody_s05.v1.task.smoke import make_task


MODEL = (Path(__file__).resolve().parents[3] /
         "source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml")


def make_candidate():
    return make_task(RobotModel(MODEL), 1, ServoProfile(), "B54", "cpu", task_type=IntentResidualTask)


def test_explicit_pinch_target_does_not_come_from_world_or_local_coordinates():
    task, home, _ = make_candidate()
    ref = synthetic_cases(task, home).target(torch.tensor([0]))
    nominal = task.geometry(home)
    valid = torch.ones(1, dtype=torch.bool)
    control = torch.zeros_like(home)
    gap = torch.tensor([task.reward.clearance + task.reward.margin_band])

    def evaluate(goal):
        return task.reward(nominal, ref.velocity, geometry_mask(valid), velocity_mask(valid), goal,
                           control, control, control, task.guard.scale, valid, valid, gap * 0, gap, valid)

    raw = evaluate(ref)
    aligned = evaluate(ref._replace(geometry=ref.geometry._replace(pinch=nominal.pinch)))
    assert aligned.terms["pinch"].item() > raw.terms["pinch"].item()
    for component in ("local_hand", "world_tip", "wrist_orientation", "cross_hand"):
        torch.testing.assert_close(aligned.terms[component], raw.terms[component], rtol=0, atol=0)


def test_actor_features_keep_wrist_position_when_orientation_is_ineligible():
    task, home, reset = make_candidate()
    ref = synthetic_cases(task, home).target(torch.tensor([0]))
    mask = ref.geometry_mask._replace(wrist_orientation=torch.zeros_like(ref.geometry_mask.wrist_orientation))
    original = ref._replace(geometry_mask=mask)
    observed = task.observe(original).clone()
    task.abort_observation()
    reset()
    unknown_rotation = torch.full_like(ref.geometry.rotation, float("nan"))
    mutated = original._replace(geometry=ref.geometry._replace(rotation=unknown_rotation))
    torch.testing.assert_close(task.observe(mutated), observed, rtol=0, atol=0)
    task.abort_observation()
    reset()
    moved = mutated._replace(geometry=mutated.geometry._replace(wrist=ref.geometry.wrist + .01))
    assert not torch.equal(task.observe(moved), observed)
