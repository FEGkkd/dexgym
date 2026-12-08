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
