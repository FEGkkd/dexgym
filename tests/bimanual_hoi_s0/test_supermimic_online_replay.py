"""Online replay boundary and resume regressions for V1-F."""

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import COMMAND_DIM, STATE_DIM
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import MEMORY_DIM, WRIST_CONTEXT_DIM


def _row(tick, num_envs, device="cpu"):
    integers = torch.arange(num_envs, device=device)
    stamp = (tick * 10 + integers).float()
    falses = torch.zeros(num_envs, dtype=torch.bool, device=device)
    return dict(x=stamp[:, None].repeat(1, STATE_DIM), x1=stamp[:, None].repeat(1, STATE_DIM) + .25,
                u=stamp[:, None].repeat(1, COMMAND_DIM), aux=stamp[:, None].repeat(1, WRIST_CONTEXT_DIM),
                m=stamp[:, None].repeat(1, MEMORY_DIM), reward=stamp * .25, valid=~falses,
                done=falses.clone(), terminated=falses.clone(), truncated=falses.clone(),
                safety_failure=falses.clone(), imagination_valid=~falses, episode_id=integers,
                reference_cursor=torch.full_like(integers, tick), next_reference_cursor=torch.full_like(integers, tick + 1))


def test_online_windows_keep_terminal_truth_and_never_cross_reset_cursor_or_ring():
    replay = OnlineReplay(4, 2, "cpu", seed=11)
    for tick in range(7):
        row = _row(tick, 2)
        if tick == 3:
            row["terminated"][0] = True
            row["safety_failure"][0] = True
        if tick >= 4:
            row["episode_id"][0] = 4
        if tick == 4:
            row["truncated"][1] = True
        if tick >= 5:
            row["reference_cursor"][0] += 11
            row["next_reference_cursor"][0] += 11
            row["episode_id"][1] = 5
        if tick == 6:
            row["valid"][1] = False
        replay.add(row)

    sampled = replay.sample(256, 4)
    expectations = {30.: [30.], 31.: [31., 41.], 40.: [40.], 41.: [41.],
                    50.: [50., 60.], 51.: [51.], 60.: [60.]}
    assert set(sampled["x"][:, 0, 0].tolist()) == set(expectations)
    for source, expected in expectations.items():
        matches = sampled["x"][:, 0, 0] == source
        assert torch.all(sampled["mask"][matches].sum(1) == len(expected))
        torch.testing.assert_close(sampled["x"][matches, :len(expected), 0],
                                   torch.tensor(expected).expand(int(matches.sum()), -1))
    terminal = sampled["terminated"][:, 0]
    assert terminal.any() and sampled["safety_failure"][terminal, 0].all()
    assert torch.all(sampled["x1"][terminal, 0, 0] == 30.25)
    assert not sampled["safety_failure"][~sampled["mask"]].any()
    assert sampled["truncated"].dtype == torch.bool
    assert replay.counts()["valid_transitions"] == 7


@pytest.mark.parametrize("rows", [2, 6])
def test_online_resume_restores_physical_order_counts_and_exact_sampler_rng(tmp_path, rows):
    replay = OnlineReplay(4, 2, "cpu", seed=23)
    for tick in range(rows):
        row = _row(tick, 2)
        row["imagination_valid"][1] = False
        replay.add(row)
    replay.sample(19, 3)
    replay.sample_starts(13)
    path = tmp_path / "replay.pt"
    identity = {"hash": "fixture-1", "physics_hz": 500}
    replay.save(path, identity=identity)
    resumed = OnlineReplay.load(path, device="cpu", identity=identity)
    assert resumed.counts() == replay.counts()
    assert resumed.counts()["imagination_starts"] == min(4, rows)
    following = _row(rows, 2)
    replay.add(following)
    resumed.add(following)
    for expected, actual in ((replay.sample(41, 4), resumed.sample(41, 4)),
                             (replay.sample_starts(37), resumed.sample_starts(37))):
        assert expected.keys() == actual.keys()
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value, atol=0., rtol=0.)
    with pytest.raises(ValueError, match="physical identity"):
        OnlineReplay.load(path, device="cpu", identity={"hash": "fixture-2"})


def test_prefill_pass_visits_only_real_retained_rows_and_partial_checkpoint_has_no_unused_tail(tmp_path):
    replay = OnlineReplay(1000, 2, "cpu")
    replay.add(_row(0, 2))
    next_row = _row(1, 2)
    next_row["valid"][0] = False
    replay.add(next_row)
    batches = list(replay.prefill_batches(batch_size=3))
    assert torch.cat([batch["x"][:, 0] for batch in batches]).tolist() == [0., 1., 10., 11.]
    assert torch.cat([batch["mask"] for batch in batches]).tolist() == [True, True, False, True]
    path = tmp_path / "prefill.pt"
    replay.save(path, identity="prefill")
    assert path.stat().st_size < replay.capacity_bytes // 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transfer staging requires CUDA")
def test_cuda_replay_staging_does_not_reuse_a_row_before_copy():
    replay = OnlineReplay(4, 2, "cuda", seed=77)
    for tick in range(9):
        replay.add(_row(tick, 2, "cuda"))
    window = replay.sample(128, 4)
    assert window["x"].device.type == "cuda"
    valid_stamps = window["x"][..., 0][window["mask"]].cpu()
    assert set(valid_stamps.tolist()) == {50., 51., 60., 61., 70., 71., 80., 81.}
    assert replay.counts()["valid_transitions"] == 8
