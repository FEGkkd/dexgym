"""Inputs audited on one Remote Controller collision model are refused on the other."""

from types import SimpleNamespace

import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.assets import (
    REMOTE_CONTROL_ASSET_ID, REMOTE_CONTROL_SHELL_ASSET_ID, load_object_asset)
from dexgym.tasks.direct.bimanual_hoi_s0.reference import collision_geometry
from dexgym.tasks.direct.bimanual_hoi_s0.round3_task import _check_collision_model


def _reference(n=4):
    return SimpleNamespace(object_asset_id=REMOTE_CONTROL_ASSET_ID, sha256="ab" * 32,
                           native_geometry_peak_depth_m=np.zeros((n, 3)))


@pytest.mark.parametrize("variant, legacy_ok", [("shell", False), ("convex165", True)])
def test_masks_without_asset_id_belong_to_the_165_part_scene(monkeypatch, variant, legacy_ok):
    monkeypatch.setenv("DEXGYM_REMOTE_COLLISION", variant)
    reference = _reference()
    selected = REMOTE_CONTROL_SHELL_ASSET_ID if variant == "shell" else REMOTE_CONTROL_ASSET_ID
    _check_collision_model({"asset_id": np.asarray(selected)}, reference)
    if legacy_ok:
        _check_collision_model({}, reference)
    else:
        with pytest.raises(ValueError, match="another Remote Controller collision model"):
            _check_collision_model({}, reference)


def test_shell_geometry_is_bound_to_reference_and_asset(tmp_path, monkeypatch):
    shell = load_object_asset(REMOTE_CONTROL_SHELL_ASSET_ID)
    monkeypatch.setattr(collision_geometry, "geometry_path", lambda asset, sha: tmp_path / "geometry.npz")
    reference = _reference()
    with pytest.raises(FileNotFoundError):
        collision_geometry.apply(reference, shell)
    depths = np.full((4, 3), .001)
    np.savez(tmp_path / "geometry.npz", native_geometry_peak_depth_m=depths,
             reference_sha256=np.asarray(reference.sha256), asset_id=np.asarray(shell.asset_id))
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Ref:
        object_asset_id: str
        sha256: str
        native_geometry_peak_depth_m: np.ndarray

    applied = collision_geometry.apply(Ref(**vars(reference)), shell)
    assert np.array_equal(applied.native_geometry_peak_depth_m, depths)
    np.savez(tmp_path / "geometry.npz", native_geometry_peak_depth_m=depths,
             reference_sha256=np.asarray("cd" * 32), asset_id=np.asarray(shell.asset_id))
    with pytest.raises(ValueError, match="another reference"):
        collision_geometry.apply(Ref(**vars(reference)), shell)
    original = load_object_asset(REMOTE_CONTROL_ASSET_ID)
    assert collision_geometry.apply(reference, original) is reference


def test_orientation_curriculum_returns_to_the_normal_rule():
    import math

    import torch

    from dexgym.tasks.direct.bimanual_hoi_s0.round3_task import (
        OrientationCurriculum, OrientationRelaxation, orientation_limits)

    curriculum = OrientationCurriculum(anneal_start=500, anneal_end=4000)
    assert curriculum.at(0) == (120., 15) and curriculum.at(500) == (120., 15)
    assert curriculum.at(2250) == (105., 12) or curriculum.at(2250) == (105., 13)
    assert curriculum.at(4000) == (90., 10) and curriculum.at(6000) == (90., 10)
    active = torch.tensor([False, True, True])
    relaxation = OrientationRelaxation(active, curriculum)
    cursor = torch.tensor([0, 1, 2])
    limit, steps = orientation_limits(relaxation, cursor, math.pi / 2, 10)
    assert torch.allclose(limit, torch.tensor([math.pi / 2, math.radians(120.), math.radians(120.)]))
    assert steps.tolist() == [10, 15, 15]
    radians = relaxation.radians
    relaxation.set_iteration(5000)
    assert relaxation.radians is radians  # updated in place for captured graphs
    limit, steps = orientation_limits(relaxation, cursor, math.pi / 2, 10)
    assert torch.allclose(limit, torch.full((3,), math.pi / 2)) and steps.tolist() == [10, 10, 10]
    legacy, legacy_steps = orientation_limits(active, cursor, math.pi / 2, 10)
    assert torch.allclose(legacy[1], torch.tensor(math.radians(150.))) and legacy_steps.tolist() == [10, 20, 20]
    with pytest.raises(ValueError):
        OrientationCurriculum(start_degrees=80.)
