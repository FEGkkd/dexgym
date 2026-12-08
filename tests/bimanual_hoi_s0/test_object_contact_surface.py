"""Hand-object distances follow the selected Remote Controller collision model.

The world-model SDF features, Round 3 contact guidance and physical surface observations all
query ``ObjectSurface``. On the hard-shell scene they must measure the shell the solver collides
with, not the visual mesh whose buttons stand up to 1.6 mm proud of it. Cube1 and the 165-part
compound keep their historical visual surface.
"""

import mujoco
import numpy as np
import pytest
import torch
from dexgym.tasks.direct.bimanual_hoi_s0.assets import (
    REMOTE_CONTROL_ASSET_ID,
    REMOTE_CONTROL_SHELL_ASSET_ID,
    load_object_asset,
)
from dexgym.tasks.direct.bimanual_hoi_s0.physics import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import ObjectSurface, surface_geom_id, surface_identity
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _scene(asset_id):
    asset = load_object_asset(asset_id)
    model = asset.load_model()
    return model, Layout(model, object_asset=asset)


def _mesh_vertices(model, geom):
    mesh = int(model.geom_dataid[geom])
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    return Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(vertices) + model.geom_pos[geom]


@pytest.fixture(scope="module")
def shell():
    return _scene(REMOTE_CONTROL_SHELL_ASSET_ID)


def test_shell_scene_measures_its_collision_shell(shell):
    model, layout = shell
    (collider,) = layout.object_geom_ids
    assert surface_geom_id(model, layout) == collider != layout.object_visual_geom_id
    assert surface_geom_id(model, layout, "visual") == layout.object_visual_geom_id
    assert surface_identity(model, layout) == "collision:cube1_collision"
    surface = ObjectSurface(model, layout, "cpu")
    assert (surface.geom_id, surface.source) == (collider, "collision")
    assert ObjectSurface(model, layout, "cpu", source="visual").source == "visual"
    with pytest.raises(ValueError, match="surface source"):
        surface_geom_id(model, layout, "buttons")


def test_shell_distances_match_the_convex_shell_planes(shell):
    model, layout = shell
    vertices = _mesh_vertices(model, surface_geom_id(model, layout))
    hull = ConvexHull(vertices)
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    surface = ObjectSurface(model, layout, "cpu")
    # Inside a convex polytope the signed distance is exactly the largest plane value.
    rng = np.random.default_rng(0)
    weights = rng.dirichlet(np.ones(len(vertices)) * .2, size=512)
    inside = weights @ vertices
    expected = (inside @ normals.T + offsets).max(-1)
    measured = surface.signed_distances_local(torch.as_tensor(inside, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(measured, expected, atol=2e-6)
    assert (measured < 0).all()
    # Just outside a face centre the nearest feature is that face.
    face = rng.choice(len(hull.simplices), 64, replace=False)
    centres = vertices[hull.simplices[face]].mean(1)
    outside = centres + .002 * normals[face]
    measured = surface.signed_distances_local(torch.as_tensor(outside, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(measured, .002, atol=5e-5)
    on_vertices = surface.signed_distances_local(torch.as_tensor(vertices, dtype=torch.float32)).numpy()
    assert np.abs(on_vertices).max() < 1e-5


def test_visual_buttons_are_no_longer_measured_on_the_shell(shell):
    model, layout = shell
    visual = _mesh_vertices(model, layout.object_visual_geom_id)
    points = torch.as_tensor(visual, dtype=torch.float32)
    on_shell = ObjectSurface(model, layout, "cpu").signed_distances_local(points).numpy()
    on_visual = ObjectSurface(model, layout, "cpu", source="visual").signed_distances_local(points).numpy()
    assert np.abs(on_visual).max() < 1e-5
    # The registered shell design: buttons stand at most 1.63 mm outside, the rest at most 0.43 mm.
    assert 1.0e-3 < on_shell.max() < 1.7e-3
    assert np.quantile(on_shell, .9) < .5e-3


def test_differentiable_features_and_guidance_use_the_same_shell(shell):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.mesh_distance import MeshSignedDistance

    model, layout = shell
    surface = ObjectSurface(model, layout, "cpu")
    geometry = HandObjectGeometry(model, mesh_distance=MeshSignedDistance(surface))
    rng = np.random.default_rng(1)
    lower, upper = surface.bounds
    points = torch.as_tensor(rng.uniform(lower - .01, upper + .01, (2048, 3)), dtype=torch.float32)
    exact = surface.signed_distances_local(points)
    # The 1 mm trilinear grid reproduces the exact shell query to grid accuracy.
    assert (geometry.signed_distance_local(points) - exact).abs().max() < 1e-3
    # Contact guidance reads landmark_distances in the object's pose.
    pose = torch.tensor([[.1, -.2, .3, *Rotation.from_euler("xyz", [.3, -.4, .5]).as_quat()]], dtype=torch.float32)
    world = pose[:, None, :3] + torch.as_tensor(
        Rotation.from_quat(pose[0, 3:].numpy()).apply(points.numpy()), dtype=torch.float32)[None]
    guided = geometry.landmark_distances(world[:, None], pose)[0, 0]
    assert (guided - exact.clamp_max(1.)).abs().max() < 1e-3


@pytest.mark.parametrize("asset_id", ["cube1", REMOTE_CONTROL_ASSET_ID])
def test_box_and_compound_scenes_keep_the_visual_surface(asset_id):
    model, layout = _scene(asset_id)
    assert surface_geom_id(model, layout) == layout.object_visual_geom_id
    assert surface_identity(model, layout) is None
    assert ObjectSurface(model, layout, "cpu").source == "visual"
    if asset_id == "cube1":
        assert model.geom_type[layout.object_geom_id] == mujoco.mjtGeom.mjGEOM_BOX
    else:
        assert len(layout.object_geom_ids) == 165
