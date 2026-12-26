"""A registered object mesh loads as an asset, with a table, without changing the cube scene."""
from dataclasses import replace
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import load_model
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.object_clip import is_object_library
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference

LIBRARY = Path(os.environ.get("DEXGYM_OBJECT_CLIPS", Path(__file__).parents[2] / "artifacts/object_clips"))
pytestmark = pytest.mark.skipif(not (LIBRARY / "manifest.json").is_file(), reason="no local object clip library")


@pytest.fixture(scope="module", params=["hocap_bottle", "hocap_bottle_grip", "hocap_bottle_auto"])
def opened(request):
    ids = [clip["id"] for clip in json.loads((LIBRARY / "manifest.json").read_text())["clips"]]
    if request.param not in ids:
        pytest.skip(f"{request.param} is not in the local library")
    return open_reference(LIBRARY, request.param)


def test_scene_has_the_object_parts_the_mass_and_a_table(opened):
    asset, model, _, _ = opened
    layout = Layout(model, object_asset=asset)
    declared = json.loads((asset.library_directory / "asset.json").read_text())
    assert is_object_library(LIBRARY)
    assert model.body_mass[layout.object_body_id] == pytest.approx(declared["mass_kg"], rel=1e-6)
    planes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    assert len(planes) == 1 and model.geom_pos[planes[0], 2] == 0
    without = replace(asset, table=False).load_model()
    assert not (without.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).any()


def test_reference_is_finite_and_starts_with_the_object_on_the_table(opened):
    asset, model, reference, _ = opened
    for value in (reference.q_ref, reference.wrist_pose_ref, reference.object_pose_ref):
        assert np.isfinite(value).all()
    data = mujoco.MjData(model)
    layout = Layout(model, object_asset=asset)
    assert np.allclose(np.linalg.norm(reference.object_pose_ref[:, 3:], axis=1), 1, atol=1e-5)
    lift = reference.object_pose_ref[:, 2] - reference.object_pose_ref[0, 2]
    assert abs(lift[:20]).max() < .005 and lift.max() > .1
    assert data.qpos.size == model.nq and len(layout.object_geom_ids) > 1


def test_repaired_grip_does_not_slide_while_one_hand_carries(opened):
    from scipy.spatial.transform import Rotation
    _, _, reference, audit = opened
    if "hocap_bottle_grip" not in json.dumps(audit, default=str):
        pytest.skip("only the repaired clip fixes the grip")
    stretch = audit["time_stretch"]
    rows = slice(int(70 * stretch), int(280 * stretch))
    obj, wrist = reference.object_pose_ref[rows], reference.wrist_pose_ref[rows, 0]
    relative = Rotation.from_quat(obj[:, 3:]).inv().apply(wrist[:, :3] - obj[:, :3])
    assert np.linalg.norm(relative - relative[0], axis=1).max() < .001


def test_cube_scene_has_no_table():
    assert not (load_model().geom_type == mujoco.mjtGeom.mjGEOM_PLANE).any()


def test_reset_disturbances_keep_the_object_on_or_above_the_table(opened):
    import torch
    from types import SimpleNamespace
    from dexgym.tasks.direct.bimanual_hoi_s0.env import TrackingEnv
    from dexgym.tasks.direct.bimanual_hoi_s0.support import TableSupport

    asset, model, reference, _ = opened
    support = TableSupport(model, Layout(model, object_asset=asset), reference, torch.device("cpu"))
    pose = torch.as_tensor(np.array(reference.object_pose_ref), dtype=torch.float32)
    frames = torch.arange(len(pose)).repeat(8)
    env = SimpleNamespace(num_envs=len(frames), rng=torch.Generator().manual_seed(0), device=torch.device("cpu"),
                          table_support=support, reset_object_noise=None, _disturbance_scale=lambda: 1.,
                          reset_rigid=(20., 10., 1., 0, len(pose)))
    moved = TrackingEnv._perturbed_object_pose(env, pose[frames], (.006, .1, 1.), frames=frames)
    wrist = torch.as_tensor(np.array(reference.wrist_pose_ref), dtype=torch.float32)[frames]
    zero = torch.zeros(len(frames), 1)
    rigid = TrackingEnv._rigid_excursion(env, [zero, zero, wrist, zero, pose[frames], zero], frames)
    allowed = support.lowest_ref[frames].clamp_max(0.)
    resting = support.resting[frames]
    assert resting.any() and (~resting).any()
    for result in (moved, rigid[4]):
        assert (result[:, :3] - pose[frames][:, :3]).norm(dim=-1).max() > .004
        assert (support.lowest(result) >= allowed - 1e-5).all()
        assert (result[resting, 2] - pose[frames][resting, 2]).abs().max() < 2e-3
    # The hands follow a rigid excursion with the object.
    before = (wrist[..., :3] - pose[frames][:, None, :3]).norm(dim=-1)
    assert torch.allclose((rigid[2][..., :3] - rigid[4][:, None, :3]).norm(dim=-1), before, atol=1e-4)


def test_depth_query_scene_drops_only_pairs_the_query_ignores(opened):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.compound_depth import CompoundDepth, depth_query_model

    _, model, ref, _ = opened
    frames = np.linspace(0, len(ref.q_ref) - 1, 60).astype(int)
    q, wrist, obj = (torch.as_tensor(np.array(x)[frames], dtype=torch.float32)
                     for x in (ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref))
    q = q + .05 * torch.randn(q.shape, generator=torch.Generator().manual_seed(0))
    full, query = (CompoundDepth(m, torch.nn.Identity())(q, wrist, obj) for m in (model, depth_query_model(model)))
    assert (full > 0).any()
    assert torch.equal(full, query)


@pytest.mark.parametrize("poses", [10, 5])
def test_interval_depth_and_gradient_equal_the_maximum_over_every_pose(opened, poses, monkeypatch):
    from types import SimpleNamespace

    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import compound_depth
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry

    monkeypatch.setattr(compound_depth, "DEPTH_POSES", poses)
    _, model, ref, _ = opened
    frames = np.linspace(0, len(ref.q_ref) - 2, 80).astype(int)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda x, k: torch.as_tensor(np.array(x)[frames + k], dtype=torch.float32, device=device)
    noise = .05 * torch.randn(80, 40, generator=torch.Generator().manual_seed(1)).to(device)
    before = [load(ref.q_ref, 0) + noise, load(ref.object_pose_ref, 0), load(ref.wrist_pose_ref, 0)]
    after = [load(ref.q_ref, 1) + noise.flip(0), load(ref.object_pose_ref, 1), load(ref.wrist_pose_ref, 1)]
    query = compound_depth.CompoundDepth(compound_depth.depth_query_model(model),
                                         HandObjectGeometry(model, mesh_distance=torch.nn.Identity())).to(device)

    def every_pose(a, b, wrist_a, wrist_b):
        t = torch.arange(poses, device=device, dtype=torch.float32)[None, :, None] / poses
        lerp = compound_depth._pose_lerp
        return query(torch.lerp(a.finger_q[:, None], b.finger_q[:, None], t), lerp(wrist_a[:, None], wrist_b[:, None], t[..., None]),
                     lerp(a.object_pose[:, None], b.object_pose[:, None], t)).amax(1)

    results = []
    for compute in (query.interval, every_pose):
        leaves = [x.clone().requires_grad_() for x in before + after]
        a, b = (SimpleNamespace(finger_q=x[0], object_pose=x[1]) for x in (leaves[:3], leaves[3:]))
        depth = compute(a, b, leaves[2], leaves[5])
        weight = torch.linspace(1, 2, depth.numel(), device=device).reshape(depth.shape)
        results.append((depth.detach(), torch.autograd.grad((depth * weight).sum(), leaves)))
    assert (results[0][0] > 0).sum() > 40
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=2e-6)
    for fast, full in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(fast, full, rtol=2e-3, atol=2e-4)
