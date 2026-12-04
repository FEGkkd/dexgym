import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed.actor_parameterization import (
    BoundedResidualActor, audit_boundaries, project_action,
)


def test_zero_correction_and_true_projection_gradients():
    teacher = torch.nn.Linear(3, mdp.ACTION_DIM)
    with torch.no_grad():
        teacher.weight.zero_()
        teacher.bias[0] = 1.5
        teacher.bias[1] = -1.75
    actor = BoundedResidualActor(teacher, observation_dim=3, correction_limit=.05)
    actor.train()
    assert not actor.teacher.training
    assert teacher.training and teacher.bias.requires_grad
    assert not any(param.requires_grad for param in actor.teacher.parameters())
    state = torch.ones((2, 3))
    assert torch.equal(actor(state), teacher(state).clamp(-1., 1.))
    actor(state)[:, :2].mean(dim=0).sum().backward()
    assert torch.allclose(actor.head.bias.grad[:2], torch.full((2,), .025))
    assert all(param.grad is None for param in actor.teacher.parameters())

    with torch.no_grad():
        actor.head.bias[0] = -8.
        actor.head.bias[1] = -8.
    result = actor(state)
    assert torch.allclose(result[:, 0], torch.full((2,), .95))
    assert torch.equal(result[:, 1], torch.full((2,), -1.))
    assert (result - actor.teacher_action(state)).abs().amax() <= .050001


def test_boundary_has_inward_outward_and_central_slopes():
    base = torch.tensor([1., -1.])
    inward = torch.tensor([-1., 1.])
    epsilon = 2.e-3
    at_zero, gradient = torch.func.jvp(
        lambda amplitude: project_action(base + amplitude * inward), (torch.tensor(0.),), (torch.tensor(1.),))
    step_in = (project_action(base + epsilon * inward) - at_zero) / epsilon
    step_out = (at_zero - project_action(base - epsilon * inward)) / epsilon
    assert torch.allclose(step_in, inward, atol=1.e-4)
    assert torch.equal(step_out, torch.zeros_like(inward))
    assert torch.equal(gradient, inward / 2.)


def test_issued_decoder_audit_separates_projection_and_joint_limits():
    q = torch.zeros((1, 40))
    q[:, 1] = .7
    wrist = torch.zeros((1, 2, 7))
    wrist[..., 6] = 1.
    object_pose = wrist[:, 0]
    points = torch.zeros((1, 2, 21, 3))
    goal = mdp.TrackingGoal(q, wrist, object_pose, torch.zeros((1, 6)), points)
    state = mdp.TrackingState(q, torch.zeros_like(q), wrist, torch.zeros((1, 2, 6)),
                              object_pose, torch.zeros((1, 6)), points, torch.zeros((1, 2, 6)))
    history = mdp.reset_history(state)
    lower, upper = torch.full((40,), -.5), torch.full((40,), .9)
    upper[1] = .5
    raw = torch.zeros((1, mdp.ACTION_DIM))
    raw[:, [0, 1]] = 1.5
    raw[:, 20] = -1.5
    result, detail = audit_boundaries(
        [{"raw_action": raw, "goal": goal, "history": history, "frame": 10}],
        lower, upper, mdp.ActionScales(), max_per_group_sign=2)
    assert result["projected_contract_pass"]
    assert result["results"]["exact_teacher_raw"]["issued_inward_changed_sites"] == 0
    assert result["results"]["bounded_residual"]["issued_inward_changed_sites"] == 2
    index = np.flatnonzero(detail["action_channel"] == 1)[0]
    assert np.allclose(detail["bounded_residual_inward_projection"][index], 1., atol=1.e-4)
    assert np.array_equal(detail["bounded_residual_inward_issued_tangent"][index], np.zeros(52))
