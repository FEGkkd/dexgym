"""Basic model algebra, fixed normalization, and recorded Native wrist contract."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command, TrackingState, exp_so3
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.delta_codec import DeltaCodec
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import (
    BasicWorldModel, fit_normalizers, rollout_loss,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import (
    STATE_SLICES, CommandCodec, StateCodec, predict_wrist_endpoint, quat_to_matrix,
)


class _SmallFeatures(nn.Module):
    feature_dim = 6
    mode = "object"
    control_error = True

    def forward(self, state, issued, auxiliary, physics):
        return torch.cat((state[..., :2], issued[..., :2], physics[..., :2]), -1)


def _tracking(offset=0., *, dtype=torch.float32):
    q = torch.arange(40, dtype=dtype)[None, :] * .01 + offset
    wrist_twist = torch.tensor([[[.02, .5, -.21, .3, .4, -.5], [.07, -.1, .03, .4, -.2, .1]]], dtype=dtype)
    position = torch.tensor([[[.1, .2, .3], [.4, .5, .6]]], dtype=dtype) + offset
    wrist = torch.cat((position, exp_so3(position * 1.7)), -1)
    object_rotvec = torch.tensor([[.93, -.34, .6]], dtype=dtype) - .5 * offset
    object_pose = torch.cat((position[:, 0] + .07, exp_so3(object_rotvec)), -1)
    return TrackingState(q, 2. * q - .4, wrist, wrist_twist * (1. + offset),
                         object_pose, wrist_twist[:, 0] * (1. + 2. * offset), None, None)


@pytest.mark.parametrize("variant,integrator", [("baseline", "semi_implicit"), ("d0", "semi_implicit"),
                                                ("d1", "semi_implicit"), ("d1", "substep")])
def test_targets_invert_in_nonidentity_frames(variant, integrator):
    before, after = _tracking(.05, dtype=torch.float64), _tracking(.16, dtype=torch.float64)
    x0, x1 = StateCodec.encode(before), StateCodec.encode(after)
    issued = CommandCodec.encode(Command(after.finger_q, after.wrist_pose))
    aux = CommandCodec.encode(Command(before.finger_q, before.wrist_pose))[..., 40:]
    codec = DeltaCodec(variant, integrator)
    delta = codec.target(x0, x1).requires_grad_()
    assert delta.shape == (1, 92)
    reconstructed = codec.integrate(x0, delta, issued, aux)
    torch.testing.assert_close(reconstructed[..., :80], x1[..., :80], rtol=0., atol=2.e-12)
    torch.testing.assert_close(reconstructed[..., -18:], x1[..., -18:], rtol=0., atol=2.e-12)
    rotation = reconstructed[..., STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3))
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(1, dtype=rotation.dtype))
    grad, = torch.autograd.grad(reconstructed[..., -18:].square().sum(), delta)
    assert torch.isfinite(grad).all() and grad[..., -12:].abs().max() > 0.


@pytest.mark.parametrize("variant", ["d0", "d1"])
def test_local_targets_are_invariant_under_a_common_rigid_scene_transform(variant):
    x, target = [StateCodec.encode(_tracking(value, dtype=torch.float64)) for value in (.04, .14)]
    basis = quat_to_matrix(exp_so3(x.new_tensor([.24, -.19, 1.09])))
    offset = x.new_tensor([.45, -.23, .12])

    def scene_transform(state):
        updated = state.clone()
        for name in ("object_position", "object_linear_velocity", "object_angular_velocity"):
            field = STATE_SLICES[name]
            updated[..., field] = state[..., field] @ basis.T
        updated[..., STATE_SLICES["object_position"]] += offset
        field = STATE_SLICES["object_rotation"]
        updated[..., field] = (basis @ state[..., field].unflatten(-1, (3, 3))).flatten(-2)
        return updated

    codec = DeltaCodec(variant)
    torch.testing.assert_close(codec.target(x, target), codec.target(scene_transform(x), scene_transform(target)),
                               rtol=0., atol=1.e-12)


def _windows(size=2, steps=3):
    record = _tracking()
    x = StateCodec.encode(record).expand(size, -1)
    issued = CommandCodec.encode(Command(record.finger_q, record.wrist_pose)).expand(size, -1)
    return dict(x=x[:, None].expand(-1, steps, -1).clone(), x1=x[:, None].expand(-1, steps, -1).clone(),
                u=issued[:, None].expand(-1, steps, -1).clone(),
                aux=issued[:, None, 40:].expand(-1, steps, -1).clone(), sim=torch.zeros(size, 10),
                mask=torch.ones(size, steps, dtype=torch.bool), split="train")


def test_frozen_stats_are_train_only_with_shared_physical_loss_scales():
    data = _windows()
    data["x1"][0, :, 0] += .02
    data["x1"][1, :, 0] -= .04
    data["mask"][0, -1] = False
    model_d0 = BasicWorldModel(_SmallFeatures(), variant="d0", hidden=(16,))
    model_d1 = BasicWorldModel(_SmallFeatures(), variant="d1", hidden=(16,))
    with pytest.raises(ValueError, match="Only the train split"):
        fit_normalizers(model_d0, [{**data, "split": "development"}])
    assert fit_normalizers(model_d0, [data])["fitted_transitions"] == 5
    fit_normalizers(model_d1, [data])
    torch.testing.assert_close(model_d0.error_scale, model_d1.error_scale, rtol=0., atol=0.)
    assert not torch.equal(model_d1.delta_mean, model_d0.delta_mean)
    before = model_d0.input_mean.clone()
    model_d0(data["x"][:, 0], data["u"][:, 0], data["aux"][:, 0], data["sim"])
    torch.testing.assert_close(model_d0.input_mean, before, rtol=0., atol=0.)
    with pytest.raises(ValueError, match="Normalization is already frozen"):
        fit_normalizers(model_d0, [data])


def test_rollout_uses_only_initial_state_and_rolls_its_own_history():
    batch = _windows()
    model = BasicWorldModel(_SmallFeatures(), hidden=(16,))
    with torch.no_grad():
        model.net[-1].bias[0] = .015
        batch["x1"][..., 0] += torch.tensor([.015, .030, .045])
    batch["x"][:, 1:] = float("nan")
    batch["aux"][:, 1:] = float("nan")
    batch["mask"][0, 1] = False
    batch["x1"][0, 2] = float("nan")
    loss, metrics = rollout_loss(model, batch)
    loss.backward()
    assert int(metrics["valid_steps"]) == 4
    assert loss < 1.e-9
    assert torch.isfinite(model.net[-1].bias.grad).all()


def test_new_codecs_keep_the_native_trace_analytic_wrist_contract():
    trace = (Path(__file__).resolve().parents[2] /
             "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000/evaluation/update_06000/native_full_ppo.npz")
    with np.load(trace, allow_pickle=False) as data:
        q = torch.from_numpy(data["actual_finger_q"][:7]).double()
        actual = torch.from_numpy(data["actual_wrist_pose"][:7]).double()
        actual_twist = torch.from_numpy(data["actual_wrist_twist"][:7]).double()
        object_pose = torch.from_numpy(data["actual_object_pose"][:7]).double()
        object_twist = torch.from_numpy(data["actual_object_twist"][:7]).double()
        issued_pose = torch.from_numpy(data["issued_wrist_pose"][:6]).double()
        issued_q = torch.from_numpy(data["issued_finger_q"][:6]).double()
    # The historical physical trace omits qdot. It is immaterial to the
    # common wrist path, so retain an explicit zero fixture for that channel.
    tracked = TrackingState(q, torch.zeros_like(q), actual, actual_twist, object_pose, object_twist, None, None)
    x = StateCodec.encode(tracked)
    previous = torch.cat((actual[:1], issued_pose[:-1]))
    encoded = CommandCodec.encode(Command(issued_q, issued_pose))
    aux = CommandCodec.encode(Command(issued_q, previous))[..., 40:]
    pose, speed = predict_wrist_endpoint(previous, issued_pose)
    for name in ("baseline", "d0", "d1"):
        codec = DeltaCodec(name)
        endpoint = codec.integrate(x[:-1], codec.target(x[:-1], x[1:]), encoded, aux)
        torch.testing.assert_close(endpoint[..., -18:], x[1:, -18:], rtol=0., atol=2.e-10)
        torch.testing.assert_close(endpoint[..., STATE_SLICES["wrist_position"]], pose[..., :3].flatten(-2))
        torch.testing.assert_close(endpoint[..., STATE_SLICES["wrist_angular_velocity"]], speed[..., 3:].flatten(-2))
