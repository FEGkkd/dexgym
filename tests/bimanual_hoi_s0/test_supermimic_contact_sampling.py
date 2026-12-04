"""Negative controls for active-contact split integrity and response attribution."""

from types import SimpleNamespace

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import DELTA_DIM, DELTA_SLICES
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.contact_sampling import (
    BRANCH_STEPS,
    _check_manifest,
    _score,
    freeze_contact_manifest,
)


def test_frozen_ranges_and_original_episodes_are_disjoint(tmp_path):
    physical = SimpleNamespace(starts=torch.arange(491), num_states=641, config=SimpleNamespace(horizon=150),
                               reference=SimpleNamespace(sha256="reference"))
    path = tmp_path / "active_contact_splits.json"
    manifest = freeze_contact_manifest(physical, path, episodes_per_split=24)
    assert manifest == freeze_contact_manifest(physical, path, episodes_per_split=24)
    _check_manifest(physical, manifest)
    with pytest.raises(ValueError, match="immutable"):
        freeze_contact_manifest(physical, path, seed=92, episodes_per_split=24)
    manifest["splits"]["development"]["original_episode_id_start"] = (
        manifest["splits"]["train"]["original_episode_id_start"]
    )
    with pytest.raises(ValueError, match="overlapping original episode"):
        _check_manifest(physical, manifest)


def test_executed_right_hand_is_required_for_rotation_support():
    directions = torch.zeros(2, 52)
    directions[:, 50] = 1.
    flags = torch.zeros(2, BRANCH_STEPS, 4, 5, dtype=torch.bool)
    flags[..., 0] = True
    contact = torch.full((2, BRANCH_STEPS, 4, 2, 6), .25)
    contact[0, -1, 2, 1, 0] = 0.
    command = torch.zeros(2, BRANCH_STEPS, 4, 52)
    command[0, 0, 2, 50], command[0, 0, 3, 50] = .08, -.08
    command[1, 0, 2, 46], command[1, 0, 3, 46] = .08, -.08
    state = torch.zeros(2, BRANCH_STEPS, 4, DELTA_DIM)
    state[:, :, 2, DELTA_SLICES["object_rotation"].start] = .003
    task = SimpleNamespace(codec=SimpleNamespace(difference=lambda before, after: after - before))
    trace = dict(flags=flags, contact_fraction=contact, normalized_issued_residual=command, state=state,
                 controller_signature=torch.zeros(2, BRANCH_STEPS, 4, 7, dtype=torch.bool))
    score = _score(task, trace, directions, torch.ones(2, dtype=torch.bool))
    assert score["strong_response"][0, :, 1].tolist() == [True, True, True]
    assert score["smooth_strong_response"][0, :, 1].tolist() == [True, True, False]
    assert not score["strong_response"][1].any()


def test_historical_anchor_ids_are_excluded_from_registered_resets(tmp_path):
    physical = SimpleNamespace(starts=torch.arange(491), num_states=641, config=SimpleNamespace(horizon=150),
                               reference=SimpleNamespace(sha256="reference"))
    path = tmp_path / "fresh.json"
    historical = [0, 18, 98, 261, 408]
    manifest = freeze_contact_manifest(physical, path, excluded_anchor_frames=historical,
                                       exclusion_source="historical qualification fixture")
    _check_manifest(physical, manifest)
    assert manifest["anchor_exclusions"]["applies_to"] == ["episode_reset_frame", "sampled_candidate_cursor"]
    assert all(not set(historical).intersection(row["episode_start_frames"]) for row in manifest["splits"].values())
    manifest["splits"]["train"]["episode_start_frames"][0] = 0
    with pytest.raises(ValueError, match="invalid frames"):
        _check_manifest(physical, manifest)


def test_local_contact_frame_and_geometry_order_resolve_correct_force_and_torque():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.contact_wrench import resolve_object_wrench

    frame = torch.tensor([[[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]]).expand(2, -1, -1)
    contact = torch.tensor([[2., 3., 0., 1., 2., 0.], [2., 3., 0., 1., 2., 0.]])
    point = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
    wrench = resolve_object_wrench(frame, contact, point, torch.zeros_like(point), torch.tensor([True, False]))
    torch.testing.assert_close(wrench["force_on_object_world_n"], torch.tensor([[0., 2., 3.], [0., -2., -3.]]))
    torch.testing.assert_close(wrench["direct_torsional_torque_world_nm"], torch.tensor([[0., 1., 0.], [0., -1., 0.]]))
    torch.testing.assert_close(wrench["direct_rolling_torque_world_nm"], torch.tensor([[0., 0., 2.], [0., 0., -2.]]))
    torch.testing.assert_close(wrench["total_torque_at_object_com_world_nm"],
                               torch.tensor([[0., -2., 4.], [0., 2., -4.]]))
