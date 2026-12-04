"""Native Cube1 physical states as an oracle for differentiable geometry."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import NativeBatch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import StateCodec, quat_to_matrix
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry, box_signed_distance


def _reference_state(reference, frames, key):
    return torch.as_tensor(np.array(getattr(reference, key)[frames], copy=True), dtype=torch.float32)


def test_fk_box_and_state_decode_match_real_native_cube1():
    root = Path(__file__).resolve().parents[2]
    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(root / "data/hoi/processed/cube1_1085186d_000165_000543", model)
    frames = [0, 218, 460]
    batch = NativeBatch(model, len(frames))
    batch.reset(torch.ones(len(frames), dtype=torch.bool), *(
        _reference_state(reference, frames, key) for key in ("q_ref", "qd_ref", "wrist_pose_ref", "wrist_twist_ref",
                                                           "object_pose_ref", "object_twist_ref")
    ))
    state0 = batch.state()
    next_frames = [frame + 1 for frame in frames]
    batch.step(Command(_reference_state(reference, next_frames, "q_ref"),
                       _reference_state(reference, next_frames, "wrist_pose_ref")))
    state1 = batch.state()
    geometry = HandObjectGeometry(model)
    codec = StateCodec(geometry)
    x0 = codec.encode(state0)
    x1 = codec.encode(state1)
    torch.testing.assert_close(codec.integrate(x0, codec.difference(x0, x1)), x1, atol=8e-7, rtol=0)
    for physical in (state0, state1):
        decoded = codec.decode(codec.encode(physical))
        torch.testing.assert_close(decoded.hand_points, physical.hand_points, atol=2e-6, rtol=0)
        torch.testing.assert_close(decoded.surface_distance, physical.surface_distance, atol=2e-6, rtol=0)
        torch.testing.assert_close(quat_to_matrix(decoded.wrist_pose[..., 3:]),
                                   quat_to_matrix(physical.wrist_pose[..., 3:]), atol=4e-7, rtol=0)
    print("Native post-solve FK/distance max absolute error (m)",
          (decoded.hand_points - state1.hand_points).abs().max().item(),
          (decoded.surface_distance - state1.surface_distance).abs().max().item())

    # Central difference on real post-solve states and smooth local FK branches.
    geometry = geometry.double()
    q = state1.finger_q.double().requires_grad_()
    target = replace(state1, wrist_pose=state1.wrist_pose.double(), object_pose=state1.object_pose.double())
    direction = torch.sin(torch.arange(q.numel(), dtype=q.dtype)).reshape(q.shape)
    direction = direction / torch.linalg.vector_norm(direction)

    def value(qpos):
        points, distance = geometry(qpos, target.wrist_pose, target.object_pose)
        return points.square().sum() + .2 * distance.square().sum()

    derivative = torch.autograd.grad(value(q), q)[0]
    finite_difference = (value(q + 1e-5 * direction) - value(q - 1e-5 * direction)) / 2e-5
    assert derivative.isfinite().all() and derivative.norm() > 1e-4
    torch.testing.assert_close((derivative * direction).sum(), finite_difference, atol=1e-6, rtol=1e-4)


def test_cube_signed_distance_sign_and_gradient():
    points = torch.tensor([[.031, .001, .002], [.021, .003, .002], [.025, .025, 0.]],
                          dtype=torch.float64, requires_grad=True)
    half_size = torch.tensor([.025, .025, .050], dtype=points.dtype)
    sdf = box_signed_distance(points, torch.zeros_like(half_size), half_size)
    torch.testing.assert_close(sdf, torch.tensor([.006, -.004, 0.], dtype=points.dtype))
    gradient, = torch.autograd.grad(sdf[:2].sum(), points)
    torch.testing.assert_close(gradient[:2], points.new_tensor([[1., 0., 0.], [1., 0., 0.]]))
