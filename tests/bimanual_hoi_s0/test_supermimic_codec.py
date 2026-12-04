"""SO(3) and issued-command round trips, including real PPO endpoint evidence."""

from dataclasses import replace
from math import pi
from pathlib import Path

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command, TrackingState, exp_so3, log_so3, orientation_error
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import (
    COMMAND_DIM,
    DELTA_DIM,
    DELTA_SLICES,
    HYBRID_DELTA_DIM,
    STATE_DIM,
    STATE_SLICES,
    CommandCodec,
    HybridStateCodec,
    StateCodec,
    matrix_to_quat,
    predict_wrist_endpoint,
    quat_to_matrix,
    wrist_endpoint_errors,
)


def _state(angle, offset):
    q = torch.arange(40, dtype=torch.float64).unsqueeze(0) * .01 + offset
    position = torch.tensor([[[.13, .24, .35], [.46, .57, .68]]], dtype=q.dtype) + offset
    vectors = torch.tensor([[[angle, 0., 0.], [0., 0., angle]]], dtype=q.dtype)
    wrists = torch.cat((position, exp_so3(vectors)), dim=-1)
    object_pose = torch.cat((position[:, 0] + 1., exp_so3(vectors[:, 0] / 2)), dim=-1)
    velocity = q[:, :12].reshape(1, 2, 6) + 1.
    return TrackingState(q, q * 2, wrists, velocity, object_pose, velocity[:, 1] + 2., None, None)


def test_state_codec_encodes_tangent_deltas_and_integrates():
    before = _state(.3, .1)
    after = _state(2.9, .2)
    codec = StateCodec()
    x0, x1 = codec.encode(before), codec.encode(after)
    delta = codec.difference(x0, x1).requires_grad_()
    assert x0.shape == (1, STATE_DIM)
    assert delta.shape == (1, DELTA_DIM)
    torch.testing.assert_close(x0[..., STATE_SLICES["finger_qd"]], before.finger_qd)
    torch.testing.assert_close(x0[..., STATE_SLICES["wrist_angular_velocity"]], before.wrist_twist[..., 3:].flatten(-2))
    torch.testing.assert_close(delta[..., DELTA_SLICES["object_position"]], after.object_pose[..., :3] - before.object_pose[..., :3])
    result = codec.integrate(x0, delta)
    torch.testing.assert_close(result, x1, atol=1e-11, rtol=1e-11)
    rotation = result[..., STATE_SLICES["wrist_rotation"]].unflatten(-1, (2, 3, 3))
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones_like(rotation[..., 0, 0]))
    grad, = torch.autograd.grad(result[..., STATE_SLICES["wrist_rotation"]].sum(), delta)
    assert grad.isfinite().all()
    assert grad[..., DELTA_SLICES["wrist_rotation"]].norm() > 0


def test_rotation_and_command_near_pi_and_quaternion_signs():
    vectors = torch.tensor([[0., 0., 0.], [torch.pi - 1e-8, 0., 0.], [0., -torch.pi, 0.],
                            [0., 0., torch.pi]], dtype=torch.float64)
    rotations = quat_to_matrix(exp_so3(vectors))
    reconstructed = quat_to_matrix(matrix_to_quat(rotations))
    torch.testing.assert_close(reconstructed, rotations, atol=1e-12, rtol=1e-12)
    leaf = rotations[0].clone().requires_grad_()
    identity_gradient, = torch.autograd.grad(matrix_to_quat(leaf)[1], leaf)
    assert identity_gradient.isfinite().all()
    assert identity_gradient.norm() > 0

    before = _state(torch.pi - 1e-8, .1)
    command = Command(before.finger_q, before.wrist_pose)
    flipped = Command(command.finger_q, torch.cat((command.wrist_pose[..., :3], -command.wrist_pose[..., 3:]), dim=-1))
    encoded = CommandCodec.encode(command)
    assert encoded.shape == (1, COMMAND_DIM)
    torch.testing.assert_close(CommandCodec.encode(flipped), encoded, atol=0., rtol=0.)
    decoded = CommandCodec.decode(encoded)
    torch.testing.assert_close(decoded.finger_q, command.finger_q)
    torch.testing.assert_close(quat_to_matrix(decoded.wrist_pose[..., 3:]), quat_to_matrix(command.wrist_pose[..., 3:]))


def test_analytic_wrist_baseline_reports_real_solver_response():
    root = Path(__file__).resolve().parents[2]
    trace = root / "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000/evaluation/update_06000/native_full_ppo.npz"
    with np.load(trace, allow_pickle=False) as data:
        actual = torch.from_numpy(data["actual_wrist_pose"]).double()
        actual_twist = torch.from_numpy(data["actual_wrist_twist"]).double()
        issued = torch.from_numpy(data["issued_wrist_pose"]).double()
    previous = torch.cat((actual[:1], issued[:-1]), dim=0)
    pose, twist = predict_wrist_endpoint(previous, issued)
    assert len(issued) == 640 and len(actual) == len(actual_twist) == len(issued) + 1
    errors = torch.stack((
        torch.linalg.vector_norm(pose[..., :3] - actual[1:, ..., :3], dim=-1) * 1000,
        torch.rad2deg(torch.linalg.vector_norm(orientation_error(pose[..., 3:], actual[1:, ..., 3:]), dim=-1)),
        torch.linalg.vector_norm(twist[..., :3] - actual_twist[1:, ..., :3], dim=-1),
        torch.linalg.vector_norm(twist[..., 3:] - actual_twist[1:, ..., 3:], dim=-1),
    ), dim=-1).flatten(0, 1)
    assert errors.isfinite().all()
    # The prescribed analytic command is useful as a baseline. Actual wrist dynamics are observable.
    assert errors.amax(0).gt(0.).all()
    print("Analytic wrist endpoint errors (mm, deg, m/s, rad/s)",
          "p95", torch.quantile(errors, .95, dim=0).tolist(), "max", errors.amax(0).tolist())


def test_identity_so3_hessian_and_preserved_v1d_rotation_outputs():
    zero = torch.zeros(3, dtype=torch.float64)
    expected_hessian = -.25 * torch.eye(3, dtype=zero.dtype)
    hessian = torch.autograd.functional.hessian(lambda v: exp_so3(v)[3], zero)
    torch.testing.assert_close(hessian, expected_hessian, atol=0., rtol=0.)
    direction = zero.new_tensor([.18, .6, -.25])
    _, sensitivity = torch.autograd.functional.jvp(lambda v: log_so3(exp_so3(v)), zero, direction)
    torch.testing.assert_close(sensitivity, direction, atol=0., rtol=0.)

    root = Path(__file__).resolve().parents[2]
    trace = root / "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000/evaluation/update_06000/native_full_ppo.npz"
    with np.load(trace, allow_pickle=False) as data:
        wrist_rates = torch.from_numpy(data["actual_wrist_twist"][..., 3:]).reshape(-1, 3)
        sampled = torch.from_numpy(data["sampled_action"][..., 46:]).reshape(-1, 3)
        wrist_rotations = torch.from_numpy(data["issued_wrist_pose"][..., 3:]).reshape(-1, 4)
    vectors = torch.cat((wrist_rates * .02, sampled * (pi / 18), wrist_rates.new_zeros(1, 3)))
    half = torch.linalg.vector_norm(vectors, dim=-1, keepdim=False).unsqueeze(-1) * .5
    original_exp = torch.cat((vectors * (.5 * torch.sinc(half / pi)), half.cos()), dim=-1)
    assert torch.equal(exp_so3(vectors), original_exp)
    q = torch.cat((wrist_rotations, original_exp), dim=0)
    eps = torch.finfo(q.dtype).eps
    q = q / torch.linalg.vector_norm(q, dim=-1).clamp_min(eps).unsqueeze(-1)
    q = torch.where(q[..., 3:] < 0, -q, q)
    v = q[..., :3]
    magnitude = torch.linalg.vector_norm(v, dim=-1).unsqueeze(-1)
    original_log = v * torch.where(magnitude > eps, 2 * torch.atan2(magnitude, q[..., 3:]) / magnitude.clamp_min(eps), 2.)
    assert torch.equal(log_so3(torch.cat((wrist_rotations, original_exp), dim=0)), original_log)


def test_hybrid_integrates_learned_state_and_keeps_issued_wrist_gradient():
    before, target = _state(.3, .1), _state(.35, .15)
    codec = HybridStateCodec()
    x = codec.encode(before)
    previous = CommandCodec.encode(Command(before.finger_q, before.wrist_pose))
    issued = CommandCodec.encode(Command(target.finger_q, target.wrist_pose)).requires_grad_()
    context = torch.cat((x, previous[..., 40:]), dim=-1)
    _, expected_twist = predict_wrist_endpoint(before.wrist_pose, target.wrist_pose)
    expected = codec.encode(replace(target, wrist_twist=expected_twist))
    learned = codec.prediction_components(codec.difference(x, expected))
    assert learned.shape == (1, HYBRID_DELTA_DIM)
    inferred = codec.integrate_issued(x, learned, issued, context)
    torch.testing.assert_close(inferred, expected, rtol=1e-10, atol=1e-10)
    for error in wrist_endpoint_errors(expected, issued, context).values():
        torch.testing.assert_close(error, torch.zeros_like(error), rtol=0., atol=1e-10)
    grad, = torch.autograd.grad(inferred[..., STATE_SLICES["wrist_linear_velocity"]].sum(), issued)
    torch.testing.assert_close(grad[..., 40:46], torch.full_like(grad[..., 40:46], 50.))
