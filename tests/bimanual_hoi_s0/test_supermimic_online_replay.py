"""Online replay boundary and resume regressions for V1-F."""

from itertools import accumulate

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import COMMAND_DIM, STATE_DIM
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import MEMORY_DIM, MEMORY_WIDTHS, WRIST_CONTEXT_DIM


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


def _legacy_archive(replay, path, identity):
    storage = {key: data[:replay.size].clone() for key, data in replay._storage.items()}
    torch.save(dict(format_version=1, identity=identity, capacity=replay.capacity, num_envs=replay.num_envs,
                    steps_added=replay.steps_added, sampler_state=replay.generator.get_state(), storage=storage,
                    sampled_wm_sequences=replay.sampled_wm_sequences,
                    sampled_wm_positions=replay.sampled_wm_positions,
                    sampled_imagination_starts=replay.sampled_imagination_starts), path)


def _correlated_replay(capacity=32, steps=40):
    replay = OnlineReplay(capacity, 4, "cpu", seed=41)
    rows = [_row(tick, replay.num_envs) for tick in range(steps + 1)]
    columns = list(accumulate(MEMORY_WIDTHS, initial=0))
    fingers, past, before = (slice(columns[component], columns[component + 1]) for component in (4, 7, 8))
    rows[18]["x"].view(torch.int32)[0, 0] = 0x7FC00003
    rows[18]["x"].view(torch.int32)[1, 0] = 0
    rows[19]["x"].view(torch.int32)[2, 0] = 0x7FC00005
    for tick, row in enumerate(rows[:-1]):
        row["x1"] = rows[tick + 1]["x"].clone()
        if tick:
            previous = rows[tick - 1]
            row["aux"] = previous["u"][..., -WRIST_CONTEXT_DIM:].clone()
            row["m"][..., fingers] = previous["u"][..., :-WRIST_CONTEXT_DIM]
            row["m"][..., before] = previous["m"][..., past]
        if tick == 17:
            row["x1"].view(torch.int32)[0, 0] = 0x7FC00004
            row["x1"].view(torch.int32)[1, 0] = -2147483648
            row["done"][0] = row["terminated"][0] = True
        if tick == 18:
            row["episode_id"][0] = 100
            row["aux"].view(torch.int32)[0, 0] = -2147483648
            row["m"][..., before][0, 0] = -5.
        replay.add(row)
    replay.sample(8, 4)
    replay.sample_starts(12)
    return replay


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


def test_compact_checkpoint_preserves_bit_patterns_and_reads_the_legacy_archive(tmp_path):
    replay = _correlated_replay()
    identity = {"contract": "same-run"}
    legacy = tmp_path / "immutable_v1.pt"
    compact = tmp_path / "compact_v2.pt"
    _legacy_archive(replay, legacy, identity)
    replay.save(compact, identity=identity)
    original = OnlineReplay.load(legacy, device="cpu", identity=identity)
    restored = OnlineReplay.load(compact, device="cpu", identity=identity)
    assert original.counts() == restored.counts() == replay.counts()
    torch.testing.assert_close(original.generator.get_state(), restored.generator.get_state())
    for name, expected in original._storage.items():
        actual = restored._storage[name]
        if expected.is_floating_point():
            # Signed zeros and distinct NaN payloads must survive the round trip.
            expected, actual = expected.view(torch.int32), actual.view(torch.int32)
        assert torch.equal(actual, expected), name

    encoded = torch.load(compact, map_location="cpu", weights_only=True)
    assert encoded["format_version"] == 2
    x1 = encoded["aliases"]["x1"]["identical"]
    assert not x1[17, :2].any()
    assert x1[18, 2]
    assert x1[replay.capacity - 1].all()  # Time still advances across the physical wrap.
    assert not x1[(replay.steps_added - 1) % replay.capacity].any()
    assert not encoded["aliases"]["aux"]["identical"][replay.steps_added % replay.capacity].any()
    assert compact.stat().st_size < .65 * legacy.stat().st_size


def test_legacy_archive_estimator_uses_actual_matches_and_retained_dimensions(tmp_path):
    replay = _correlated_replay()
    legacy = tmp_path / "legacy.pt"
    sample = tmp_path / "actual-probe.pt"
    _legacy_archive(replay, legacy, "estimate")
    report = OnlineReplay.estimate_legacy_archive(legacy, sample_steps=16, sample_path=sample)
    assert report["retained_steps"] == 32 and report["sample_steps"] == 16
    assert report["sample_serialized_bytes"] == sample.stat().st_size
    for relation in report["relations"].values():
        assert relation["sample_neighbours"] == 60
        assert .95 <= relation["match_rate"] <= 1.
    assert report["estimated_packed_tensor_bytes"] < .65 * legacy.stat().st_size


def test_compact_archive_rejects_alias_over_its_chronological_gap(tmp_path):
    replay = _correlated_replay()
    valid, invalid = (tmp_path / name for name in ("valid.pt", "corrupt.pt"))
    replay.save(valid, identity="check")
    payload = torch.load(valid, map_location="cpu", weights_only=True)
    x1 = payload["aliases"]["x1"]
    x1["identical"][(replay.steps_added - 1) % replay.capacity, 0] = True
    x1["literal"] = x1["literal"][1:].clone()
    torch.save(payload, invalid)
    with pytest.raises(ValueError, match="chronological gap"):
        OnlineReplay.load(invalid, device="cpu", identity="check")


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


def test_round3_replay_preserves_measured_training_wrench(tmp_path):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import _with_context

    identity = {"round3": {"assistance": {"fade_updates": 4000}}}
    replay = OnlineReplay(6, 2, "cpu", seed=49, assisted=True)
    for tick in range(4):
        row = _row(tick, 2)
        row["support_wrench"] = torch.arange(12, dtype=torch.float32).reshape(2, 6) + tick * 100
        replay.add(row)
    path = tmp_path / "actual_support.pt"
    replay.save(path, identity=identity)
    restored = OnlineReplay.load(path, device="cpu", identity=identity)
    batch = replay.sample(12, 3)
    other = restored.sample(12, 3)
    assert torch.equal(batch["support_wrench"], other["support_wrench"])
    context = _with_context(batch, torch.ones(2, 10))["sim"]
    valid = batch["mask"]
    values = batch["reference_cursor"][valid].float() * 100
    torch.testing.assert_close(context[..., 10][valid],
                               values + batch["env"][:, None].expand_as(valid)[valid] * 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_ring_samples_the_same_transitions_as_the_host_ring(monkeypatch):
    def filled():
        replay = OnlineReplay(6, 16, "cuda", seed=3)
        g = torch.Generator(device="cuda").manual_seed(0)
        for step in range(9):  # wraps around
            row = {}
            for name, (width, dtype) in replay._fields.items():
                shape = (16, width) if width else (16,)
                if dtype == torch.bool:
                    row[name] = torch.zeros(shape, dtype=dtype, device="cuda")
                elif dtype.is_floating_point:
                    row[name] = torch.rand(shape, generator=g, device="cuda", dtype=dtype)
                else:
                    row[name] = torch.zeros(shape, dtype=dtype, device="cuda")
            row["valid"] = torch.rand(16, generator=g, device="cuda") > .2
            row["imagination_valid"] = row["valid"].clone()
            row["reference_cursor"] = torch.full((16,), step, device="cuda", dtype=row["reference_cursor"].dtype)
            row["next_reference_cursor"] = row["reference_cursor"] + 1
            replay.add(row)
        replay.phase_weights, replay.phase_bin_width = torch.linspace(0, 1, 4), 3
        replay.phase_alpha = {True: .5, False: .5}
        return replay.sample(32, 4), replay.sample_starts(32), replay.counts()

    host = filled()
    monkeypatch.setenv("DEXGYM_REPLAY_DEVICE", "cuda")
    ring = filled()
    assert host[2] == ring[2]
    for a, b in zip(host[:2], ring[:2]):
        assert a.keys() == b.keys()
        for name in a:
            assert torch.equal(a[name], b[name].to(a[name].device)), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_ring_visits_the_prefill_like_the_host_ring(monkeypatch):
    def batches():
        replay = OnlineReplay(6, 16, "cuda", seed=3)
        g = torch.Generator(device="cuda").manual_seed(0)
        for _ in range(4):
            replay.add({name: (torch.rand((16, width) if width else (16,), generator=g, device="cuda") * 2).to(dtype)
                        for name, (width, dtype) in replay._fields.items()})
        return list(replay.prefill_batches(24))

    host = batches()
    monkeypatch.setenv("DEXGYM_REPLAY_DEVICE", "cuda")
    ring = batches()
    assert len(host) == len(ring) == 3
    for a, b in zip(host, ring):
        for name in a:
            assert torch.equal(a[name], b[name]), name
