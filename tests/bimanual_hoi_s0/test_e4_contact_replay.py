"""Checks for contact-directed acquisition and the V1-E.4 matched replay sampler."""

from types import SimpleNamespace

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.contact_exploration import ContactExploration
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.contact_sampler import (
    ContactReplay, STRATA, chronological_strata, classify_windows,
)


def _data():
    horizon, lanes = 12, 6
    initial = torch.tensor((0, 1, 2, 3, 1, 2), dtype=torch.uint8).expand(horizon, lanes).clone()
    endpoint = initial.clone()
    endpoint[2:, 4:] = torch.tensor([3, 1], dtype=torch.uint8)
    initial[3:, 4:] = endpoint[3:, 4:]
    valid = torch.ones((horizon, lanes), dtype=torch.bool)
    done = torch.zeros_like(valid)
    done[2, 0] = True
    episode = torch.arange(lanes).repeat(horizon, 1)
    cursor = torch.arange(horizon)[:, None].repeat(1, lanes)
    episode[3:, 0] += lanes
    cursor[3:, 0] -= 3
    return dict(current_contact_mode=initial, current_contact_known=valid.clone(), end_contact_mode=endpoint,
                contact_label_valid=valid.clone(), valid=valid, done=done, episode_id=episode, cursor=cursor)


def _window(data, horizon):
    batch = {key: value[:horizon].T for key, value in data.items()}
    batch["mask"] = batch["valid"]
    batch["mask"][0, -1] = False
    return batch


def test_strata_distinguish_right_onset_release_and_reset():
    data = _data()
    actual = chronological_strata(data, 4)[0]
    assert actual.tolist() == [-1, 1, 2, 3, 4, 5]
    assert torch.equal(classify_windows(_window(_data(), 4)), actual)
    data["current_contact_known"][0, 4] = False
    assert chronological_strata(data, 4)[0, 4] == STRATA.index("ordinary")
    assert chronological_strata(data, 13).shape == (0, 6)


class _Replay:
    def __init__(self, split="train"):
        self.split = split
        data = _data()
        valid = int(data["valid"].sum())
        self.runs = [SimpleNamespace(
            data=data, start_ids=data["valid"].flatten().nonzero().flatten(), valid_count=valid,
            meta=dict(split=split, run_id=7, reference_ranges=[[0, 55]])
        )]
        self.cumulative = [0, valid]
        self.receipts = [{"manifest_sha256": "sealed"}]

    def windows(self, starts, horizon):
        return {"starts": starts, "horizon": horizon}


def test_uniform_and_balanced_share_complete_pools_and_cap_rare_draws():
    with pytest.raises(ValueError, match="sealed train"):
        ContactReplay(_Replay("qualification"), balanced=True)
    replay = _Replay()
    horizon = 4
    uniform = ContactReplay(replay, balanced=False, horizons=(horizon,))
    balanced = ContactReplay(replay, balanced=True, repetition_cap=2, horizons=(horizon,))
    assert torch.equal(uniform.indices[horizon].starts, balanced.indices[horizon].starts)
    generator = torch.Generator().manual_seed(42)
    for sampler in (uniform, balanced):
        for _ in range(8):
            rows = sampler.training_batch(20, horizon, generator)["starts"]
            assert (rows >= 0).all() and len(rows) == 20
            assert (chronological_strata(replay.runs[0].data, horizon).flatten()[rows] >= 0).all()
        rows = sampler.report()["horizons"][horizon]["strata"]
        totals = sum(group["actual_draws"] for group in rows.values())
        positions = sum(group["effective_supervised_positions"] for group in rows.values())
        assert (totals, positions) == (160, 640)
    stats = balanced.report()["horizons"][horizon]
    assert stats["strata"]["right_stable"]["max_draws_per_start"] == 2
    assert stats["redistributed_draws"] > 0


def test_contact_replay_resume_uses_next_identical_deck_and_generator():
    replay = _Replay()
    first = ContactReplay(replay, balanced=True, horizons=(4,))
    second = ContactReplay(replay, balanced=True, horizons=(4,))
    rng = torch.Generator().manual_seed(13)
    for _ in range(4):
        first.training_batch(16, 4, rng)
    saved_rng = rng.get_state()
    second.load_state_dict(first.state_dict())
    resumed_rng = torch.Generator().set_state(saved_rng)
    for _ in range(4):
        a = first.training_batch(16, 4, rng)["starts"]
        b = second.training_batch(16, 4, resumed_rng)["starts"]
        assert torch.equal(a, b)
    assert first.report() == second.report()


def test_contact_exploration_releases_only_after_measured_right_load():
    explorer = ContactExploration(3, "cpu", 49)
    n = 3
    episode = torch.arange(n)
    explorer.episode.copy_(episode)
    explorer.profile[:] = 1
    raw = torch.full((n, 52), .03)
    teacher = torch.zeros_like(raw)
    wrist = torch.zeros(n, 2, 7)
    wrist[..., 6] = 1.
    wrist[:, 0, 0], wrist[:, 1, 0] = -.1, .1
    obj = torch.zeros(n, 7)
    enabled = torch.tensor([True, True, False])
    mode = torch.tensor([2, 2, 2])
    known = torch.tensor([True, False, True])
    action = explorer(raw, teacher, episode, enabled, wrist, obj, wrist, mode, known)
    assert action[0, 40] < 0 and action[0, 43] < 0
    assert action[1, 40] == 0 and action[1, 43] < 0
    assert explorer.target.tolist() == [1, 1, 0]
    assert action.abs().amax() <= 1.
    assert torch.equal(action[2], raw[2])
