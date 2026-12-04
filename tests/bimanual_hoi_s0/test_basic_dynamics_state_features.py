from pathlib import Path

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command, exp_so3
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import NativeBatch, WarpBatch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.state_features import (
    FEATURE_DIM, FEATURE_SLICES, StateFeatures,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import (
    STATE_SLICES, CommandCodec, StateCodec, quat_to_matrix,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry


ROOT = Path(__file__).resolve().parents[2]
FRAMES = [0, 218, 460]


def _reset(batch, reference):
    with batch.stream():
        arrays = [torch.tensor(np.array(getattr(reference, key)[FRAMES], copy=True), device=batch.device,
                              dtype=torch.float32)
                  for key in ("q_ref", "qd_ref", "wrist_pose_ref", "wrist_twist_ref", "object_pose_ref", "object_twist_ref")]
        batch.reset(torch.ones(len(FRAMES), device=batch.device, dtype=torch.bool), *arrays)
        return batch.state()


@pytest.fixture(scope="module")
def fixture():
    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(ROOT / "data/hoi/processed/cube1_1085186d_000165_000543", model)
    native = NativeBatch(model, len(FRAMES))
    start = _reset(native, reference)
    with native.stream():
        native.step(Command(start.finger_q, start.wrist_pose))
        state = native.state()
    issued = CommandCodec.encode(Command(start.finger_q, start.wrist_pose))
    body, geom = native.layout.object_body_id, native.layout.object_geom_id
    sim = torch.tensor([*model.opt.gravity, model.body_mass[body], *model.body_inertia[body], *model.geom_friction[geom]],
                       dtype=torch.float32)
    return model, reference, native, state, StateCodec.encode(state), issued, sim


def _rotate(rotation, vector):
    return (rotation @ vector.unsqueeze(-1)).squeeze(-1)


def _rot_from6(feature):
    first, second = feature.unbind(-2)
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)


@pytest.mark.parametrize("mode", ["object", "palm"])
def test_landmarks_surface_relative_pose_and_inertial_context_match_native(fixture, mode):
    model, _, native, state, x, issued, sim = fixture
    features = StateFeatures(HandObjectGeometry(model), mode=mode)(x, issued, issued[..., 40:], sim)
    assert features.shape == (len(x), FEATURE_DIM) == (len(x), 370)
    local = features[..., FEATURE_SLICES["landmark_position"]].unflatten(-1, (2, 21, 3))
    pose = features[..., FEATURE_SLICES["relative_wrist_pose"]].unflatten(-1, (2, 9))
    relative_r = _rot_from6(pose[..., 3:].unflatten(-1, (2, 3)))
    object_r = quat_to_matrix(state.object_pose[..., 3:])
    wrist_r = quat_to_matrix(state.wrist_pose[..., 3:])
    if mode == "object":
        points = _rotate(object_r[:, None, None], local) + state.object_pose[:, None, None, :3]
        recovered = _rotate(object_r[:, None], pose[..., :3]) + state.object_pose[:, None, :3]
        torch.testing.assert_close(recovered, state.wrist_pose[..., :3], atol=5e-7, rtol=0)
        torch.testing.assert_close(object_r[:, None] @ relative_r, wrist_r, atol=6e-7, rtol=0)
    else:
        points = _rotate(wrist_r[:, :, None], local) + state.wrist_pose[:, :, None, :3]
        recovered = _rotate(wrist_r, pose[..., :3]) + state.wrist_pose[..., :3]
        torch.testing.assert_close(recovered, state.object_pose[:, None, :3].expand_as(recovered), atol=5e-7, rtol=0)
        torch.testing.assert_close(wrist_r @ relative_r, object_r[:, None].expand_as(relative_r), atol=6e-7, rtol=0)
    torch.testing.assert_close(points, state.hand_points, atol=2e-6, rtol=0)
    sdf = features[..., FEATURE_SLICES["surface_distance"]].unflatten(-1, (2, 21))
    digits = sdf[..., 1:].unflatten(-1, (5, 4))
    closest = digits.gather(-1, digits.abs().argmin(-1, keepdim=True)).squeeze(-1)
    torch.testing.assert_close(torch.cat((closest, sdf[..., :1]), dim=-1), state.surface_distance, atol=2e-6, rtol=0)

    body = native.layout.object_body_id
    measured_com = torch.tensor(np.stack([data.xipos[body] for data in native.physics.data]), dtype=torch.float32)
    expected_com = state.object_pose[..., :3] + _rotate(object_r, x.new_tensor(model.body_ipos[body]))
    torch.testing.assert_close(expected_com, measured_com, atol=2e-7, rtol=0)
    context = features[..., FEATURE_SLICES["physics_context"]]
    torch.testing.assert_close(_rotate(object_r, context[..., :3]), sim[:3].expand_as(context[..., :3]), atol=3e-6, rtol=0)
    torch.testing.assert_close(context[..., 3:], sim[3:].expand_as(context[..., 3:]), atol=0., rtol=0)


def _change_frame(x, issued, previous, rotation, translation):
    transformed = x.clone()
    for field in ("wrist_position", "wrist_linear_velocity", "wrist_angular_velocity",
                  "object_position", "object_linear_velocity", "object_angular_velocity"):
        values = x[..., STATE_SLICES[field]].unflatten(-1, (-1, 3))
        rotate = _rotate(rotation, values)
        if field.endswith("position"):
            rotate += translation
        transformed[..., STATE_SLICES[field]] = rotate.flatten(-2)
    for field in ("wrist_rotation", "object_rotation"):
        transformed[..., STATE_SLICES[field]] = (rotation @ x[..., STATE_SLICES[field]].unflatten(-1, (-1, 3, 3))).flatten(-3)

    def wrists(values):
        position, matrix = values.split((6, 18), dim=-1)
        p = _rotate(rotation, position.unflatten(-1, (2, 3))) + translation
        r = rotation @ matrix.unflatten(-1, (2, 3, 3))
        return torch.cat((p.flatten(-2), r.flatten(-3)), dim=-1)

    return transformed, torch.cat((issued[..., :40], wrists(issued[..., 40:])), dim=-1), wrists(previous)


@pytest.mark.parametrize(("mode", "control_error"), [(m, e) for m in ("object", "palm") for e in (False, True)])
def test_joint_frame_change_is_invariant_and_only_gravity_depends_on_external_frame(fixture, mode, control_error):
    model, _, _, _, x, command, ctx = fixture
    x, command, ctx = x.double(), command.double(), ctx.double()
    previous = command[..., 40:]
    f = StateFeatures(HandObjectGeometry(model).double(), mode=mode, control_error=control_error)
    basis = quat_to_matrix(exp_so3(x.new_tensor([.43, -.29, .15])))
    origin = x.new_tensor([.17, -.31, .26])
    moved = _change_frame(x, command, previous, basis, origin)
    moved_sim = torch.cat((_rotate(basis, ctx[:3]), ctx[3:]))
    original = f(x, command, previous, ctx)
    torch.testing.assert_close(f(*moved, moved_sim), original, atol=2e-7, rtol=0.)
    unchanged_gravity = f(*moved, ctx)
    gravity = FEATURE_SLICES["physics_context"].start
    assert (unchanged_gravity[..., gravity:gravity + 3] - original[..., gravity:gravity + 3]).abs().max() > .1
    unchanged_gravity[..., gravity:gravity + 3] = original[..., gravity:gravity + 3]
    torch.testing.assert_close(unchanged_gravity, original, atol=2e-7, rtol=0.)


@pytest.mark.parametrize("mode", ["object", "palm"])
def test_relative_velocity_transports_rotating_frame_instead_of_subtracting_velocities(fixture, mode):
    model, _, _, _, current, command, sim = fixture
    x = current.double().clone()
    omega = x.new_tensor([.43, -.7, 1.15]).expand(len(x), 3)
    object_v = x.new_tensor([.01, .14, -.06]).expand_as(omega)
    displacement = (x[..., STATE_SLICES["wrist_position"]].reshape(-1, 2, 3)
                    - x[..., STATE_SLICES["object_position"]].unsqueeze(-2))
    wrist_v = object_v.unsqueeze(-2) + torch.linalg.cross(omega.unsqueeze(-2).expand_as(displacement), displacement)
    x[..., STATE_SLICES["object_linear_velocity"]] = object_v
    x[..., STATE_SLICES["object_angular_velocity"]] = omega
    x[..., STATE_SLICES["wrist_linear_velocity"]] = wrist_v.flatten(-2)
    x[..., STATE_SLICES["wrist_angular_velocity"]] = omega.unsqueeze(-2).expand_as(wrist_v).flatten(-2)
    f = StateFeatures(HandObjectGeometry(model).double(), mode=mode)
    relative = f(x, command.double(), command[..., 40:].double(), sim.double())[:, FEATURE_SLICES["relative_wrist_twist"]]
    assert (wrist_v - object_v.unsqueeze(-2)).norm(dim=-1).max() > .02
    torch.testing.assert_close(relative, torch.zeros_like(relative), atol=2e-16, rtol=0.)


def test_control_error_and_differentiable_fk_depend_on_current_inputs(fixture):
    model, _, _, state, x, _, sim = fixture
    x = x.double().clone()
    qslice = STATE_SLICES["finger_q"]
    x[..., STATE_SLICES["object_position"]] += x.new_tensor([.0037, -.00021, .00019])
    cmd = CommandCodec.encode(Command(state.finger_q.double(), state.wrist_pose.double()))
    previous = cmd[..., 40:].clone()
    f = StateFeatures(HandObjectGeometry(model).double())
    exact = f(x, cmd, previous, sim.double())
    assert not exact[..., FEATURE_SLICES["finger_control"]].any()
    changed = cmd.clone()
    changed[:, 0] += .04
    changed[:, 40] += .002
    changed_features = f(x, changed, previous, sim.double())
    begin = FEATURE_SLICES["finger_control"].start
    torch.testing.assert_close(exact[..., :begin], changed_features[..., :begin], atol=0., rtol=0.)
    torch.testing.assert_close(changed_features[..., begin], x.new_full((len(x),), .04), atol=1e-14, rtol=0.)
    assert changed_features[..., FEATURE_SLICES["wrist_history"].start:][:, :3].norm(dim=-1).min() > .099

    x.requires_grad_()
    u = changed.requires_grad_()
    direction = torch.zeros_like(x)
    direction[..., qslice] = torch.sin(torch.arange(40, dtype=x.dtype))
    command_direction = torch.zeros_like(u)
    command_direction[..., 40] = .5
    weights = torch.cos(torch.arange(FEATURE_DIM, dtype=x.dtype))

    def loss(current, issued):
        return (f(current, issued, previous, sim.double()) * weights).sum()

    dx, du = torch.autograd.grad(loss(x, u), (x, u))
    assert dx.isfinite().all() and du.isfinite().all() and dx[..., qslice].norm() > .01
    analytical = (dx * direction).sum() + (du * command_direction).sum()
    numerical = (loss(x + 1e-6 * direction, u + 1e-6 * command_direction)
                 - loss(x - 1e-6 * direction, u - 1e-6 * command_direction)) / 2e-6
    torch.testing.assert_close(analytical, numerical, atol=3e-6, rtol=2e-5)
    _, jvp = torch.func.jvp(loss, (x.detach(), u.detach()), (direction, command_direction))
    torch.testing.assert_close(jvp, numerical, atol=3e-6, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native/Warp parity requires the actual CUDA Warp backend")
def test_actual_native_and_warp_state_conversion_at_same_legal_starts(fixture):
    model, reference, _, _, _, command, sim = fixture
    native, warp = NativeBatch(model, len(FRAMES)), WarpBatch(model, len(FRAMES), "cuda:0")
    x_native = StateCodec.encode(_reset(native, reference))
    x_warp = StateCodec.encode(_reset(warp, reference))
    torch.testing.assert_close(x_warp.cpu(), x_native, atol=2e-6, rtol=2e-6)
    f = StateFeatures(HandObjectGeometry(model))
    expected = f(x_native, command, command[..., 40:], sim)
    measured = f.cuda()(x_warp, command.cuda(), command[..., 40:].cuda(), sim.cuda())
    torch.testing.assert_close(measured.cpu(), expected, atol=5e-6, rtol=3e-6)
