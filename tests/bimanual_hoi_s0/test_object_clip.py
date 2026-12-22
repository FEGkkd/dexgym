"""A registered object mesh loads as an asset, with a table, without changing the cube scene."""
from dataclasses import replace
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import load_model
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.object_clip import is_object_library
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference

LIBRARY = Path(os.environ.get("DEXGYM_OBJECT_CLIPS", Path(__file__).parents[2] / "artifacts/object_clips"))
pytestmark = pytest.mark.skipif(not (LIBRARY / "manifest.json").is_file(), reason="no local object clip library")


@pytest.fixture(scope="module", params=["hocap_bottle", "hocap_bottle_grip"])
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
