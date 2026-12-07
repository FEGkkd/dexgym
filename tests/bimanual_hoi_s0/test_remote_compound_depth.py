"""Regression from the frozen 39025 rollout, tick 16 of the Remote Controller task."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import wxyz_to_xyzw
from dexgym.tasks.direct.bimanual_hoi_s0.reference.loader import OBJECT_ASSET_ID
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.compound_depth import CompoundDepth
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_remote_contact_depth_and_witness_derivative(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = load_object_asset(OBJECT_ASSET_ID).load_model()
    layout = Layout(model)
    # Only the compiled hand FK is used by CompoundDepth.
    hand = HandObjectGeometry(model, mesh_distance=torch.nn.Identity())
    depth = CompoundDepth(model, hand).to(device)
    qpos = np.load(Path(__file__).parent / "fixtures" / "remote_wrist_depth_qpos.npy", allow_pickle=False)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    q = tensor(qpos[:, layout.finger_qpos]).requires_grad_()
    wrist = tensor(wxyz_to_xyzw(qpos[:, layout.wrist_qpos])).requires_grad_()
    obj = tensor(wxyz_to_xyzw(qpos[:, layout.object_qpos])).requires_grad_()
    result = depth(q, wrist, obj)
    # Independent full-forward solver readings at substeps 3, 10, and the integrated endpoint.
    expected = [7.05395, 6.14231, 4.87578] if device == "cpu" else [4.658256, 4.8368025, 4.875791]
    torch.testing.assert_close(1000 * result[:, 0], tensor(expected), atol=0.02, rtol=0)
    torch.testing.assert_close(result[:, 1], torch.zeros_like(result[:, 1]))
    grad_q, grad_w, grad_o = torch.autograd.grad(result.sum(), (q, wrist, obj))
    for g in (grad_q, grad_w, grad_o):
        assert torch.isfinite(g).all()
    # Vary rigid translation and a hinge participating in the deepest contact.
    with torch.no_grad():
        for inp, direction, g in ((obj, grad_o, grad_o), (q, grad_q, grad_q)):
            direction = direction.clone()
            if inp is obj:
                direction[:, 3:] = 0.0
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.0e-9)
            # The endpoint switches contact features over a 1e-3 rad perturbation.
            eps = 2.0e-5 if inp is obj else 2.0e-4
            plus, minus = inp + eps * direction, inp - eps * direction

            def value(candidate):
                return depth(q, wrist, candidate) if inp is obj else depth(candidate, wrist, obj)

            fd = (value(plus) - value(minus)).sum(-1) / (2 * eps)
            torch.testing.assert_close((g * direction).sum(-1), fd, atol=0.001, rtol=0.03)
        away = obj.clone()
        away[:, 0] += 1.0
        assert not depth(q, wrist, away).any()
    if device == "cuda":
        static = obj.detach().clone().requires_grad_()

        def work():
            value = depth(q, wrist, static)
            return value, torch.autograd.grad(value.sum(), static)[0]

        work()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result, grad = work()
        for target in (away, obj.detach()):
            with torch.no_grad():
                static.copy_(target)
            graph.replay()
            eager, g = work()
            torch.testing.assert_close(result, eager, atol=1.0e-5, rtol=0)
            torch.testing.assert_close(grad, g, atol=1.0e-4, rtol=0)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp batch comparison requires CUDA")
def test_remote_depth_across_warp_batch_boundaries():
    model = load_object_asset(OBJECT_ASSET_ID).load_model()
    layout = Layout(model)
    hand = HandObjectGeometry(model, mesh_distance=torch.nn.Identity())
    query = CompoundDepth(model, hand).cuda()
    fixture = np.load(Path(__file__).parent / "fixtures" / "remote_wrist_depth_qpos.npy", allow_pickle=False)
    rows = np.arange(515)
    poses = fixture[rows % len(fixture)].copy()
    # Include separating and penetrating states, and a partial final batch.
    poses[:, layout.object_qpos[0]] += 0.011 * np.sin(rows * 0.13)
    arrays = (poses[:, layout.finger_qpos], wxyz_to_xyzw(poses[:, layout.wrist_qpos]),
              wxyz_to_xyzw(poses[:, layout.object_qpos]))
    inputs = tuple(torch.tensor(v, device="cuda", dtype=torch.float32, requires_grad=True) for v in arrays)

    def measure(batch_size):
        query.warp_batch_size = batch_size
        depth = query(*inputs)
        return depth.detach(), torch.autograd.grad(depth.sum(), inputs)

    baseline, old_grad = measure(128)
    candidate, new_grad = measure(512)
    torch.testing.assert_close(candidate, baseline, atol=1e-7, rtol=0)
    for threshold in (0.002, 0.003, 0.005):
        torch.testing.assert_close(candidate > threshold, baseline > threshold)
    for actual, expected in zip(new_grad, old_grad):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU contact reduction requires CUDA")
def test_active_contact_reduction_preserves_witness_order_and_ignores_padding():
    import warp as wp
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.query_witness import first_witness, max_depth

    stream = wp.stream_from_torch(torch.cuda.current_stream())
    def field(values, dtype):
        return torch.tensor(values, dtype=dtype, device="cuda")

    # Equal peaks with opposite geom order must keep the earlier witness.
    pairs = field([[0, 1], [1, 0], [2, 0], [1, 2], [0, 3], [0, 1], [2, 0]], torch.int32)
    owners = field([-2, 0, 21, -1], torch.int32)
    worlds = field([0, 0, 1, 0, 1, 0, 1], torch.int32)
    distance = field([-.004, -.004, -.006, -.04, -.035, .002, -.025], torch.float32)
    count = field([6], torch.int32)
    peaks = torch.zeros(4, device="cuda")
    winners = torch.full((4,), len(distance), dtype=torch.int32, device="cuda")
    inputs = [wp.from_torch(count), wp.from_torch(worlds), wp.from_torch(pairs, dtype=wp.vec2i),
              wp.from_torch(distance), wp.from_torch(owners)]
    wp.launch(max_depth, dim=len(distance), inputs=inputs, outputs=[wp.from_torch(peaks)], stream=stream)
    wp.launch(first_witness, dim=len(distance), inputs=inputs + [wp.from_torch(peaks)],
              outputs=[wp.from_torch(winners)], stream=stream)
    torch.testing.assert_close(peaks, field([.004, 0., 0., .006], torch.float32))
    assert winners.tolist() == [0, 7, 7, 2]
