"""Independent math fixtures for V1-E's gradient and qualification protocols."""

import math

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import exp_so3
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import DELTA_DIM, DELTA_SLICES, STATE_SLICES, StateCodec, quat_to_matrix
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.qualification import (
    HORIZONS, _directions, _physical_derivative, _response_metrics, _world_rotation_tangent,
    constant_velocity, qualification_report,
)


def _state():
    state = torch.zeros(1, 134, dtype=torch.float64)
    state[..., STATE_SLICES["wrist_rotation"]] = torch.eye(3, dtype=state.dtype).flatten().repeat(2)
    state[..., STATE_SLICES["object_rotation"]] = quat_to_matrix(
        exp_so3(torch.tensor([.3, -.45, .2], dtype=state.dtype)),
    ).flatten()
    return state


def test_world_tangent_jvp_and_central_difference_in_nonidentity_frame():
    state = _state()
    direction = torch.tensor([.18, .6, -.25], dtype=state.dtype)
    fixed = state[..., STATE_SLICES["object_rotation"]].reshape(-1, 3, 3)
    def trajectory(amount):
        return quat_to_matrix(exp_so3(amount * direction)) @ fixed

    matrix, derivative = torch.func.jvp(
        trajectory, (state.new_zeros(()),), (state.new_ones(()),),
    )
    torch.testing.assert_close(_world_rotation_tangent(matrix, derivative), direction[None])
    eps = 0.025
    delta = torch.zeros(1, DELTA_DIM, dtype=state.dtype)
    delta[0, DELTA_SLICES["object_rotation"]] = eps * direction
    delta[0, DELTA_SLICES["object_position"]] = eps * torch.tensor([.3, -.1, .7], dtype=state.dtype)
    plus = StateCodec.integrate(state, delta)
    minus = StateCodec.integrate(state, -delta)
    variants = torch.stack((state, state, plus, minus), 1).unsqueeze(0)
    actual, repeats = _physical_derivative(StateCodec, variants, eps)
    torch.testing.assert_close(actual[0], delta / eps, atol=1e-12, rtol=0)
    torch.testing.assert_close(repeats, torch.zeros_like(repeats), atol=1e-12, rtol=0)


def test_constant_velocity_uses_world_rotation_and_preserves_velocity():
    before = _state()
    before[..., STATE_SLICES["object_linear_velocity"]] = torch.tensor([.2, 0., -.1])
    before[..., STATE_SLICES["object_angular_velocity"]] = torch.tensor([.5, -2., .3])
    after = constant_velocity(StateCodec, before, .16)
    delta = StateCodec.difference(before, after)
    torch.testing.assert_close(delta[..., DELTA_SLICES["object_position"]],
                               .16 * before[..., STATE_SLICES["object_linear_velocity"]])
    torch.testing.assert_close(delta[..., DELTA_SLICES["object_rotation"]],
                               .16 * before[..., STATE_SLICES["object_angular_velocity"]])
    assert delta[..., DELTA_SLICES["object_linear_velocity"]].count_nonzero() == 0


def test_gradient_coverage_does_not_count_zero_noise_or_invalid_as_success():
    truth = torch.tensor([[1., 0., 0.], [0., 0., 0.], [.01, 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    predicted = truth.clone()
    predicted[-1] = -truth[-1]
    measured_repeat = torch.zeros_like(truth)
    measured_repeat[2, 0] = .1
    include = torch.tensor([True, True, True, False, True])
    result = _response_metrics(predicted, truth, measured_repeat, include, .001, epsilon=.05)
    assert result["eligible"] == 4
    assert result["compared"] == 2
    assert result["direction_agreement"] == .5
    assert math.isclose(result["cosine_median"], 0.)


def test_gate_requires_both_predictions_and_gradients_at_same_actual_horizon():
    p = {"horizons": {str(h): {"pass": h != 8} for h in HORIZONS}}
    g = {"horizons": {str(h): {"pass": h != 4} for h in HORIZONS}}
    assert qualification_report(p, g)["qualified_horizon"] == 1
    g["horizons"]["1"]["pass"] = False
    assert qualification_report(p, g)["qualified_horizon"] is None
    values, cases = _directions("cpu")
    torch.testing.assert_close(values[:52], torch.eye(52))
    torch.testing.assert_close(values.norm(dim=-1), torch.ones(len(cases)))
    assert len(cases) > 52 and all(row["axis"] is None for row in cases[52:])
    with pytest.raises(ValueError, match="Supplemental contact probes"):
        qualification_report(p, g | {"dynamic_contact_diagnostic": {"prefix_steps": 6}})
