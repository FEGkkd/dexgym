"""Structured dynamics contracts, with a real contact-free Cube1 control step."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import InitialState
from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import CONTROL_DT, PHYSICS_DT, SUBSTEPS
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import (
    DELTA_DIM,
    DELTA_SLICES,
    HYBRID_DELTA_DIM,
    STATE_DIM,
    STATE_SLICES,
    STRUCTURED_VELOCITY_WEIGHT,
    HybridStructuredStateCodec,
    StateCodec,
    StructuredStateCodec,
    integrate_rotation,
)


def _sample():
    state = torch.zeros(2, STATE_DIM, dtype=torch.float64)
    eye = torch.eye(3, dtype=state.dtype).expand(2, 2, 3, 3)
    state[..., STATE_SLICES["wrist_rotation"]] = eye.flatten(-3)
    attitude = integrate_rotation(eye[:, 0], state.new_tensor([[.3, -.2, .4], [-.15, .45, -.2]]))
    state[..., STATE_SLICES["object_rotation"]] = attitude.flatten(-2)
    state[..., STATE_SLICES["finger_qd"]] = torch.linspace(-.9, 1.3, 80, dtype=state.dtype).reshape(2, 40)
    state[..., STATE_SLICES["object_linear_velocity"]] = state.new_tensor([[.05, -.7, .28], [-.2, .5, .09]])
    state[..., STATE_SLICES["object_angular_velocity"]] = state.new_tensor([[.3, 1.5, -.9], [1.1, -.4, .5]])
    return state


def test_linear_velocity_ramp_matches_ten_semi_implicit_substeps():
    state = _sample()
    target = torch.zeros(2, DELTA_DIM, dtype=state.dtype)
    target[..., DELTA_SLICES["finger_qd"]] = .34
    target[..., DELTA_SLICES["object_linear_velocity"]] = state.new_tensor([[.2, .4, .9], [-.1, .4, .5]])
    assert SUBSTEPS == 10 and STRUCTURED_VELOCITY_WEIGHT == .55
    predicted = StructuredStateCodec.integrate_issued(state, target, None, None)
    for field, velocity in (("finger_q", "finger_qd"), ("object_position", "object_linear_velocity")):
        initial_velocity = state[..., STATE_SLICES[velocity]]
        delta_velocity = target[..., DELTA_SLICES[velocity]]
        step_velocities = torch.stack([initial_velocity + k / SUBSTEPS * delta_velocity for k in range(1, SUBSTEPS + 1)])
        expected = state[..., STATE_SLICES[field]] + PHYSICS_DT * step_velocities.sum(0)
        torch.testing.assert_close(predicted[..., STATE_SLICES[field]], expected, atol=1e-12, rtol=1e-12)


def test_structured_targets_inverse_and_physical_error_units():
    x = _sample()
    d = torch.linspace(-.13, .15, steps=2 * DELTA_DIM, dtype=x.dtype).reshape(2, DELTA_DIM)
    measured = StateCodec.integrate(x, d)
    target = StructuredStateCodec.prediction_difference(x, measured)
    assert target.shape[-1] == DELTA_DIM
    assert not torch.allclose(target[..., DELTA_SLICES["object_rotation"]], d[..., DELTA_SLICES["object_rotation"]])
    assert not torch.allclose(target[..., DELTA_SLICES["finger_q"]], d[..., DELTA_SLICES["finger_q"]])
    torch.testing.assert_close(StructuredStateCodec.integrate_issued(x, target, None, None), measured,
                               rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(StructuredStateCodec.integrate(x, d), measured, rtol=0., atol=0.)
    torch.testing.assert_close(StructuredStateCodec.difference(x, measured), d, rtol=1e-10, atol=1e-10)


def test_hybrid_structured_uses_issued_pose_and_learned_finger_object_targets():
    x = _sample()
    d = torch.linspace(-.08, .07, steps=2 * DELTA_DIM, dtype=x.dtype).reshape(2, DELTA_DIM)
    measured = StateCodec.integrate(x, d)
    previous_wrist = x[..., STATE_SLICES["wrist_position"].start:STATE_SLICES["wrist_rotation"].stop]
    issued_wrist = measured[..., STATE_SLICES["wrist_position"].start:STATE_SLICES["wrist_rotation"].stop]
    command = torch.cat((x[..., STATE_SLICES["finger_q"]], issued_wrist), dim=-1).requires_grad_()
    context = torch.cat((x, previous_wrist, x.new_zeros(2, 10)), dim=-1)
    codec = HybridStructuredStateCodec()
    target = codec.prediction_difference(x, measured)
    assert target.shape[-1] == DELTA_DIM and codec.prediction_dim == HYBRID_DELTA_DIM
    learned = codec.prediction_components(target)
    inferred = codec.integrate_issued(x, learned, command, context)
    for name, columns in STATE_SLICES.items():
        if name not in ("wrist_linear_velocity", "wrist_angular_velocity"):
            torch.testing.assert_close(inferred[..., columns], measured[..., columns], atol=1e-10, rtol=1e-10)
    grad, = torch.autograd.grad(inferred[..., STATE_SLICES["wrist_linear_velocity"]].sum(), command)
    torch.testing.assert_close(grad[..., 40:46], torch.full_like(grad[..., 40:46], 1 / CONTROL_DT))


def test_native_cube_free_motion_exposes_world_omega_and_correct_composition():
    asset = load_object_asset("cube1")
    physics = NativePhysics(asset.load_model(), object_asset=asset)
    basis = Rotation.from_rotvec([.4, -.5, .2])
    pos = np.array([.1, -.2, 1.8])
    initial_velocity = np.array([.06, -.08, .12])
    local_omega = np.array([0., 0., 2.3])  # principal axis of the pinned box inertia
    world_omega = basis.apply(local_omega)
    physics.reset(initial_state=InitialState(
        object_pose=np.concatenate((pos, basis.as_quat()))[None],
        object_twist=np.concatenate((initial_velocity, world_omega))[None],
    ))
    before = physics.read_state()
    np.testing.assert_allclose(before.object_twist[0, 3:], world_omega, rtol=0., atol=1e-12)
    np.testing.assert_allclose(physics.data[0].qvel[physics.layout.object_qvel[3:]], local_omega, rtol=0., atol=1e-12)
    after = physics.step_control()
    assert after.physics_substeps[0] == SUBSTEPS
    assert all(hit.object_geom is None for contacts in physics.read_contacts().substeps for hit in contacts[0])
    displacement = CONTROL_DT * (before.object_twist[0, :3] + .55 * (after.object_twist[0, :3] - before.object_twist[0, :3]))
    np.testing.assert_allclose(after.object_pose[0, :3] - pos, displacement, atol=2e-9, rtol=0.)

    measured = Rotation.from_quat(after.object_pose[0, 3:])
    increment_world = Rotation.from_rotvec(CONTROL_DT * world_omega)
    correct_error = (measured * (increment_world * basis).inv()).magnitude()
    wrong_error = (measured * (basis * increment_world).inv()).magnitude()
    assert correct_error < 2e-7
    assert wrong_error > 1000 * max(correct_error, 1e-9)
