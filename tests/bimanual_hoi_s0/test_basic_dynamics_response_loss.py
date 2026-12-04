"""Measured-pair objective conventions, continuity masks, and gradient parity."""

import torch
from torch import nn

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.delta_codec import DeltaCodec
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.response_loss import (
    RESPONSE_FIELDS, object_response, paired_response_loss, targeted_rollout_loss,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import rollout_loss
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES, integrate_rotation


def _initial_state():
    state = torch.zeros(134)
    state[STATE_SLICES["wrist_rotation"]] = torch.eye(3).flatten().repeat(2)
    state[STATE_SLICES["object_rotation"]] = integrate_rotation(torch.eye(3), torch.tensor([.6, -.3, .2])).flatten()
    return state


class _ContactResponseFixture(nn.Module):
    """Differentiable, recursive response with an orientation away from identity."""

    def __init__(self, gain):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(gain))
        self.codec = DeltaCodec("d0")
        self.register_buffer("error_scale", torch.ones(92))
        self.register_buffer("_invalid_state_placeholder", _initial_state())
        self.register_buffer("_invalid_aux_placeholder", torch.cat((torch.zeros(6), torch.eye(3).flatten().repeat(2))))

    def forward(self, state, issued, _auxiliary, _physics):
        motion = (self.gain * issued[..., :1]) * state.new_tensor([.5, -.7, .9])
        rotation = STATE_SLICES["object_rotation"]
        predicted = state.clone()
        predicted[..., STATE_SLICES["object_position"]] = state[..., STATE_SLICES["object_position"]] + motion
        predicted[..., rotation] = integrate_rotation(state[..., rotation].unflatten(-1, (3, 3)), motion).flatten(-2)
        predicted[..., STATE_SLICES["object_linear_velocity"]] = motion * 5
        predicted[..., STATE_SLICES["object_angular_velocity"]] = motion * 10
        return predicted


def _pair():
    count, steps = 4, 4
    physics = _ContactResponseFixture(1.)
    state = _initial_state().repeat(count, 1)
    aux = physics._invalid_aux_placeholder.repeat(count, 1)
    sim = torch.zeros(count, 10)
    issued = torch.cat((torch.zeros(count, 40), aux), dim=-1)[:, None, None].expand(-1, steps, 2, -1).clone()
    issued[..., 0] = torch.tensor([[.10, -.03], [.06, -.02], [.05, .04], [.05, -.01]])
    current = state[:, None].expand(-1, 2, -1)
    measured = []
    with torch.no_grad():
        for command in issued.unbind(1):
            current = physics(current, command, aux, sim)
            measured.append(current)
    mask = torch.ones((count, steps), dtype=torch.bool)
    smooth = mask.clone()
    smooth[1, 1:] = False
    switch = ~smooth
    excited = mask.clone()
    excited[2] = False
    strong = torch.ones((count, steps, len(RESPONSE_FIELDS)), dtype=torch.bool)
    strong[0, 0, 3] = False
    return dict(x=state, aux=aux, sim=sim, u=issued, x1=torch.stack(measured, dim=1), mask=mask,
                smooth=smooth, switch=switch, excited=excited, strong=strong)


def _ordinary(pair):
    steps = pair["u"].shape[1]
    return dict(x=pair["x"][:, None].expand(-1, steps, -1), aux=pair["aux"][:, None].expand(-1, steps, -1),
                sim=pair["sim"], u=pair["u"][..., 0, :], x1=pair["x1"][..., 0, :], mask=pair["mask"])


def test_response_rotation_is_world_relative_and_reverses_with_branches():
    before = _initial_state().double()
    after = before.clone()
    response = after.new_tensor([[.003, -.001, .007], [.17, -.3, .04], [-.2, .1, .04], [.4, -.1, .8]])
    for index in (0, 2, 3):
        after[STATE_SLICES[RESPONSE_FIELDS[index]]] += response[index]
    rotation = STATE_SLICES["object_rotation"]
    after[rotation] = integrate_rotation(before[rotation].reshape(3, 3), response[1]).flatten()
    torch.testing.assert_close(object_response(after, before), response, atol=5e-8, rtol=0.)
    torch.testing.assert_close(object_response(before, after), -response, atol=5e-8, rtol=0.)


def test_response_is_branch_order_invariant_and_has_finite_difference_gradients():
    model = _ContactResponseFixture(.35)
    batch = _pair()
    weight = .1

    def objective():
        return paired_response_loss(model, batch, keypoint_weight=0., response_weight=weight)[0]

    loss = objective()
    reversed_pair = {**batch, "u": batch["u"].flip(2), "x1": batch["x1"].flip(2)}
    reversed_loss, _ = paired_response_loss(model, reversed_pair, keypoint_weight=0., response_weight=weight)
    torch.testing.assert_close(loss, reversed_loss, atol=1e-7, rtol=0.)
    gradient, = torch.autograd.grad(loss, model.gain)
    epsilon = .001
    with torch.no_grad():
        model.gain.add_(epsilon)
        positive = objective()
        model.gain.add_(-2 * epsilon)
        negative = objective()
    torch.testing.assert_close(gradient, (positive - negative) / (2 * epsilon), atol=1e-5, rtol=2e-3)


def test_pair_validity_is_cumulative_and_does_not_confuse_switch_with_local_gradient():
    model = _ContactResponseFixture(.35)
    batch = _pair()
    batch["u"][3, 1, 0, 0] = float("nan")
    # A failed physical branch cannot make a valid pair again at H4.
    batch["smooth"][1, 2] = True  # Both labels at H3 are never accepted as a response mode.
    loss, stats = paired_response_loss(model, batch, keypoint_weight=0., horizons=(1, 2, 3, 4))
    assert stats["pair_valid_steps"].item() == 26
    assert stats["pair_count/smooth/h1/object_angular_velocity"].item() == 2
    assert stats["pair_count/smooth/h2/object_position"].item() == 1
    assert stats["pair_count/smooth/h3/object_position"].item() == 1
    assert stats["pair_count/switch/h3/object_position"].item() == 0
    assert stats["pair_count/switch/h4/object_position"].item() == 1
    loss.backward()
    assert torch.isfinite(model.gain.grad)


def test_factorial_arms_share_absolute_objective_and_zero_weight_disables_only_response():
    model = _ContactResponseFixture(.35)
    pair = _pair()
    ordinary = _ordinary(pair)
    ordinary_loss, ordinary_stats, predicted, valid = rollout_loss(model, ordinary, return_rollout=True)
    assert predicted.shape == ordinary["x1"].shape
    assert valid.all()
    torch.testing.assert_close(ordinary_loss, rollout_loss(model, ordinary)[0])
    base, base_stats = targeted_rollout_loss(model, ordinary, pair, keypoint_weight=0., response_weight=0.)
    full, full_stats = targeted_rollout_loss(model, ordinary, pair, keypoint_weight=0., response_weight=.1)
    paired_absolute, pair_stats = paired_response_loss(model, pair, keypoint_weight=0., response_weight=0.)
    ordinary_count, pair_count = ordinary_stats["valid_steps"], pair_stats["pair_valid_steps"]
    expected = (ordinary_loss * ordinary_count + paired_absolute * pair_count) / (ordinary_count + pair_count)
    torch.testing.assert_close(base, expected)
    torch.testing.assert_close(full - base, .1 * full_stats["pair_response_loss"])
    torch.testing.assert_close(base_stats["pair_response_loss"], full_stats["pair_response_loss"])
    assert base_stats["pair_response_applied"].item() == 0.
    assert base_stats["valid_steps"].item() == 48
    response_grad, = torch.autograd.grad(full - base, model.gain)
    assert response_grad < 0.


def test_nonexcited_pairs_still_supervise_absolute_state():
    model = _ContactResponseFixture(.35)
    batch = _pair()
    batch["excited"].zero_()
    loss, stats = paired_response_loss(model, batch, keypoint_weight=0.)
    assert stats["pair_response_loss"].item() == 0.
    assert stats["pair_smooth_responses"].item() == stats["pair_switch_responses"].item() == 0
    assert stats["pair_valid_steps"].item() == 32
    assert loss > 0.
    loss.backward()
    assert torch.isfinite(model.gain.grad)
