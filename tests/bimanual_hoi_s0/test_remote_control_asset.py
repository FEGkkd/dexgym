"""Exercise the frozen remote-control asset through the shared physics contract."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.assets import REMOTE_CONTROL_ASSET_ID, load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.assets.object_assets import REMOTE_CONTROL_SCENE_SHA256
from dexgym.tasks.direct.bimanual_hoi_s0.physics import (
    CONTROL_DT,
    HAND_REGIONS,
    PHYSICS_DT,
    SUBSTEPS,
    InitialState,
    Layout,
    NativePhysics,
    object_contact_regions,
)


@pytest.fixture(scope="module")
def asset_and_model():
    asset = load_object_asset(REMOTE_CONTROL_ASSET_ID)
    return asset, asset.load_model()


def test_frozen_asset_identity_and_inertial_frame(asset_and_model):
    asset, model = asset_and_model
    assert REMOTE_CONTROL_SCENE_SHA256 == "a80c4a4d1bd92133a0c665c60124476bad9f14d5d184e63c9ff933cbf52bdece"
    layout = Layout(model, object_asset=asset)
    body = layout.object_body_id
    metadata = asset.metadata
    assert len(layout.object_geom_ids) == 165
    assert {model.geom(geom).name for geom in layout.object_geom_ids} == {
        "cube1_collision", *(f"cube1_collision_{i:03d}" for i in range(1, 165)),
    }
    assert model.geom_bodyid[layout.object_visual_geom_id] == body
    assert model.geom_contype[layout.object_visual_geom_id] == model.geom_conaffinity[layout.object_visual_geom_id] == 0
    assert model.body_parentid[body] == model.neq == 0
    assert model.jnt_bodyid[layout.object_joint_id] == body
    assert model.jnt_type[layout.object_joint_id] == mujoco.mjtJoint.mjJNT_FREE
    assert layout.cube_body_id == body
    assert np.array_equal(layout.cube_qpos, layout.object_qpos)
    assert np.array_equal(layout.cube_qvel, layout.object_qvel)
    assert model.body_mass[body] == pytest.approx(metadata["mass_kg"], abs=1e-12)
    assert np.allclose(model.body_ipos[body], metadata["center_of_mass_m"], rtol=0, atol=1e-12)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
    rotation = rotation.reshape(3, 3)
    inertia = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
    assert np.allclose(inertia, metadata["inertia_kg_m2_at_com_in_object_axes"], rtol=0, atol=1e-10)
    object_geoms = np.array(sorted(layout.object_geom_ids))
    assert np.all(layout.hand_side[object_geoms] == -1)
    assert np.all(layout.hand_region[object_geoms] == -1)
    assert np.allclose(model.geom_friction[object_geoms], [.6, .005, .0001])
    assert set(layout.hand_region[layout.hand_side == 0]) == set(range(len(HAND_REGIONS)))
    assert set(layout.hand_region[layout.hand_side == 1]) == set(range(len(HAND_REGIONS)))


def test_wrong_asset_count_and_changed_scene_fail(asset_and_model, tmp_path):
    asset, model = asset_and_model
    with pytest.raises(ValueError, match="collider count"):
        Layout(model, object_asset=load_object_asset("cube1"))
    wrong = tmp_path / asset.scene_path.name
    wrong.write_bytes(asset.scene_path.read_bytes() + b"\n")
    # Keep the original digest manifest beside an altered scene fixture.
    manifest = tmp_path / asset.manifest_path.name
    manifest.write_bytes(asset.manifest_path.read_bytes())
    with pytest.raises(ValueError, match="hash mismatch"):
        replace(asset, scene_path=wrong, manifest_path=manifest).verify_files()


def test_control_cycle_integrates_free_object_under_gravity(asset_and_model):
    asset, model = asset_and_model
    physics = NativePhysics(model, num_envs=2, object_asset=asset)
    pose = np.array([1.0, -0.2, 0.8, 0.0, 0.0, 0.0, 1.0])
    twist = np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.1])
    physics.reset(initial_state=InitialState(object_pose=pose, object_twist=twist))
    before = physics.read_state()
    assert np.allclose(before.object_twist, twist)
    after = physics.step_control(capture_substeps=True)
    delta_z = twist[2] * CONTROL_DT - 9.81 * PHYSICS_DT**2 * SUBSTEPS * (SUBSTEPS + 1) / 2
    assert len(physics.last_substeps) == SUBSTEPS
    assert np.all(after.physics_substeps == SUBSTEPS)
    assert np.allclose(after.object_pose[:, :3], pose[:3] + np.array([twist[0] * CONTROL_DT, twist[1] * CONTROL_DT, delta_z]))
    assert np.allclose(after.object_twist[:, 2], twist[2] - 9.81 * CONTROL_DT)
    np.testing.assert_array_equal(after.object_pose, after.cube_pose)
    physics.reset([0], InitialState(cube_pose=pose))
    np.testing.assert_array_equal(physics.read_state().object_pose[1], after.object_pose[1])
    with pytest.raises(ValueError, match="either object_pose or cube_pose"):
        physics.reset(initial_state=InitialState(cube_pose=pose, object_pose=pose))


def test_actual_constraints_classify_each_digit_once(asset_and_model):
    asset, model = asset_and_model
    physics = NativePhysics(model, object_asset=asset)
    path = Path(__file__).resolve().parents[2] / "data/hoi/processed/remote_control_0820_take01/reference.npz"
    with np.load(path, allow_pickle=False) as reference:
        frame = 25
        physics.reset(initial_state=InitialState(
            finger_q=reference["q_ref"][frame],
            finger_qd=reference["qd_ref"][frame],
            wrist_pose=reference["wrist_pose_ref"][frame],
            object_pose=reference["object_pose_ref"][frame],
        ))
    physics.step_control()
    contacts = [contact for contact in physics.read_contacts().end[0] if contact.hand_side is not None]
    collisions = {contact.object_geom for contact in contacts}
    active = object_contact_regions(contacts)
    assert collisions <= physics.layout.object_geom_ids
    assert len(collisions) > 1
    assert active.shape == (2, 6)
    assert np.all(active.any(axis=1))
    np.testing.assert_array_equal(active, object_contact_regions(contacts * 2))


def test_hard_shell_variant_is_the_default_and_keeps_the_object(asset_and_model, monkeypatch):
    from dexgym.tasks.direct.bimanual_hoi_s0.assets import (
        REMOTE_CONTROL_SHELL_ASSET_ID, load_remote_control_asset)

    original, original_model = asset_and_model
    monkeypatch.delenv("DEXGYM_REMOTE_COLLISION", raising=False)
    shell = load_remote_control_asset()
    assert shell.asset_id == REMOTE_CONTROL_SHELL_ASSET_ID
    assert shell.tracks_reference_asset_id == REMOTE_CONTROL_ASSET_ID
    model = shell.load_model()
    layout = Layout(model, object_asset=shell)
    assert [model.geom(geom).name for geom in layout.object_geom_ids] == ["cube1_collision"]
    geom = next(iter(layout.object_geom_ids))
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
    assert np.allclose(model.geom_friction[geom], [.6, .005, .0001])
    body, before = layout.object_body_id, Layout(original_model, object_asset=original).object_body_id
    assert model.body_mass[body] == original_model.body_mass[before]
    assert np.array_equal(model.body_inertia[body], original_model.body_inertia[before])
    assert np.array_equal(model.body_ipos[body], original_model.body_ipos[before])
    assert model.nq == original_model.nq and model.nu == original_model.nu
    monkeypatch.setenv("DEXGYM_REMOTE_COLLISION", "convex165")
    assert load_remote_control_asset().asset_id == REMOTE_CONTROL_ASSET_ID
