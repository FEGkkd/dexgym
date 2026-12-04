"""Guard mirrored Warp response labels before fitting the shared D0 model."""

import json

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics import paired_dataset as pairs
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES, integrate_rotation


def physical_case():
    batch, horizon, lanes = 4, 8, 4
    state = torch.zeros(batch, horizon, lanes, 134)
    matrix = torch.eye(3)
    state[..., STATE_SLICES["wrist_rotation"]] = matrix.flatten().repeat(2)
    state[..., STATE_SLICES["object_rotation"]] = matrix.flatten()
    start = state[:, 0].clone()
    state[:, :, 2, STATE_SLICES["object_position"]] = torch.tensor([.0002, 0., 0.])
    state[:, :, 3, STATE_SLICES["object_position"]] = torch.tensor([-.0002, 0., 0.])
    for lane, sign in ((2, 1.), (3, -1.)):
        state[:, :, lane, STATE_SLICES["object_rotation"]] = integrate_rotation(
            matrix, torch.tensor([0., 0., sign * .003])).flatten()
        state[:, :, lane, STATE_SLICES["object_angular_velocity"]] = torch.tensor([0., 0., sign * .1])
    issued = torch.zeros(batch, horizon, lanes, 64)
    issued[0, 2, 2, 20] = .03
    valid = torch.ones(batch, horizon, dtype=torch.bool)
    stable_contact = valid.clone()
    stable_contact[1, 2:] = False
    stable_controller = valid.clone()
    stable_controller[3, 2:] = False
    exact = torch.ones(batch, lanes, dtype=torch.bool)
    exact[2, 1] = False
    initial_contact = torch.ones(batch, 2, 6)
    return dict(start=start, auxiliary=torch.zeros(batch, lanes, 24), state=state, issued=issued,
                solver_match=exact, valid=valid, action_excited=torch.ones(batch, dtype=torch.bool),
                stable_contact=stable_contact, temporal_stable_contact=valid.clone(),
                stable_controller=stable_controller, initial_contact=initial_contact,
                contact=initial_contact[:, None, None].expand(-1, horizon, lanes, -1, -1),
                expected_hand=torch.tensor([[1, 0], [0, 1], [0, 1], [1, 1]], dtype=torch.bool),
                episode=torch.tensor([1, 2, 3, 4]), start_frame=torch.tensor([9, 9, 9, 9]),
                direction_id=torch.tensor([0, 20, 21, 56]))


def test_labels_keep_physical_switch_separate_from_controller_switch():
    labeled = pairs._physical_labels(physical_case())
    assert labeled["mask"][:, 0].tolist() == [True, True, False, True]
    assert labeled["smooth"][:, 3].tolist() == [True, False, False, False]
    assert labeled["switch"][:, 3].tolist() == [False, True, False, False]
    assert labeled["strong"][0, 0].tolist() == [True, True, False, True]
    assert not labeled["strong"][2].any()
    assert labeled["followup_issued_same"][0].tolist() == [True, True, False, False, False, False, False, False]
    assert labeled["u"][0, 2, 0, 20] == .03


def test_world_rotation_and_translation_swap_sign():
    state = physical_case()["state"]
    supported = torch.ones(4, 8, dtype=torch.bool)
    measured, noise, mask = pairs.object_response_covariates(state, supported)
    reversed_, other_noise, other_mask = pairs.object_response_covariates(state[:, :, [0, 1, 3, 2]], supported)
    assert torch.allclose(measured, -reversed_, atol=1.e-7)
    assert torch.equal(noise, other_noise)
    assert torch.equal(mask, other_mask)
    assert measured[0, 0, 1, 2] == pytest.approx(.003, abs=1.e-7)


def test_schedule_uses_right_axes_bilateral_and_all_representative_directions():
    directions = torch.zeros(60, 52)
    samples = [torch.nn.functional.one_hot(torch.full((300,), mode), 4) for mode in (0, 1, 2, 3)]
    snapshots = []
    for mode in samples:
        fraction = torch.stack((mode[:, 1] + mode[:, 3], mode[:, 2] + mode[:, 3]), dim=-1)
        snapshots.append((None, None, {"contact_fraction": fraction.float()[..., None].expand(-1, -1, 6)}))
    scheduled = list(pairs.targeted_direction_schedule(snapshots, directions, 20))
    assert set(torch.cat([direction for _, _, direction in scheduled]).tolist()) == set(range(60))
    right_axes = set(pairs.ACTION_GROUPS[1])
    right_only = [chosen.tolist() for group, _, chosen in scheduled if group is snapshots[2]]
    assert sum(axis in right_axes for chosen in right_only for axis in chosen) > 200


def test_sampler_is_train_only_and_resumes_identical_pairs(monkeypatch, tmp_path):
    source = tmp_path / "paired"
    source.mkdir()
    lineage = dict(reference_sha256="reference", scene_sha256="scene", teacher_sha256="ppo",
                   physics_context=[0.] * 10)
    for name, values in (("campaign_manifest", dict(scene_identity=lineage, seed=17)),
                         ("collection_report", dict(attempted_controls=640)),
                         ("registration", {})):
        (source / f"{name}.json").write_text(json.dumps(values), encoding="utf-8")
    (source / "branches-0000.pt").write_bytes(b"fake test receipt")
    monkeypatch.setattr(pairs, "load_contact_cases", lambda *args, **kwargs: physical_case())
    kwargs = dict(manifest=dict(reference_sha256="reference"), sim=torch.zeros(10), device="cpu", seed=17)
    dataset = pairs.PairedResponseDataset([source], **kwargs)
    dataset.sample(16)
    state = dataset.state_dict()
    future = dataset.sample(16)
    restored = pairs.PairedResponseDataset([source], **kwargs)
    restored.load_state_dict(state)
    replayed = restored.sample(16)
    assert all(torch.equal(future[k], replayed[k]) for k in future)
    assert restored.draw_report() == dataset.draw_report()
    held_out = pairs.PairedResponseDataset([source], split="qualification", **kwargs)
    assert held_out.all()["u"].shape == (4, 8, 2, 64)
    with pytest.raises(ValueError, match="train pairs"):
        held_out.sample(16)
