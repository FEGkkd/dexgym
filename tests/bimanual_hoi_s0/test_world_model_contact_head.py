"""Auxiliary per-region contact head of the D0 world model, its replay labels and the A/B script."""

import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.contact_head import (
    CONTACT_HEAD,
    CONTACT_REGIONS,
    REGION_NAMES,
    horizon_metrics,
    positive_weight,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import fit_normalizers
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_DIM, STATE_SLICES
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import (
    OnlineDynamics,
    _with_context,
    d0_losses,
    has_contact_head,
    prediction_metrics,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import MEMORY_DIM

LABELLED = {"contact": {"labels": True, "head": CONTACT_HEAD.to_dict()}}
CONTEXT = torch.zeros(2, 10)


def _tick(tick, num_envs=2):
    identity = torch.eye(3).flatten()
    x = torch.zeros(num_envs, STATE_DIM)
    x[:, STATE_SLICES["object_rotation"]] = identity
    x[:, STATE_SLICES["wrist_rotation"]] = identity.repeat(2)
    x[:, 0] = torch.arange(num_envs) * .1 + tick * .02
    following = x.clone()
    following[:, 0] += .01 * (tick + 1)
    memory = torch.cat((torch.zeros(6), identity.repeat(2))).expand(num_envs, -1).clone()
    valid = torch.ones(num_envs, dtype=torch.bool)
    falses = torch.zeros_like(valid)
    fraction = torch.zeros(num_envs, CONTACT_REGIONS)
    fraction[0, tick % CONTACT_REGIONS] = .3
    fraction[1, 5] = 1.
    force = fraction * (10. + tick)
    return dict(x=x, x1=following, u=torch.cat((x[:, :40] + .03, memory), -1), aux=memory,
                m=torch.zeros(num_envs, MEMORY_DIM), reward=torch.zeros(num_envs), valid=valid, done=falses,
                terminated=falses.clone(), truncated=falses.clone(), safety_failure=falses.clone(),
                imagination_valid=valid.clone(), episode_id=torch.arange(num_envs),
                reference_cursor=torch.full((num_envs,), tick), next_reference_cursor=torch.full((num_envs,), tick + 1),
                contact_fraction=fraction, peak_normal_force=force)


def _labelled_replay(steps=6, capacity=8):
    replay = OnlineReplay(capacity, 2, "cpu", seed=5, contact_labels=True)
    for tick in range(steps):
        replay.add(_tick(tick))
    return replay


@pytest.fixture(scope="module")
def cube1_model():
    return load_object_asset("cube1").load_model()


def test_replay_stores_contact_labels_in_windows_prefill_and_archives(tmp_path):
    replay = _labelled_replay()
    assert replay._storage["contact_fraction"].dtype == torch.float16
    window = replay.sample(16, 3)
    valid = window["mask"]
    stamps = window["reference_cursor"][valid]
    expected = torch.stack([_tick(int(tick))["peak_normal_force"] for tick in stamps.unique()])
    assert window["peak_normal_force"].shape == (16, 3, CONTACT_REGIONS)
    for tick, row in zip(stamps.unique().tolist(), expected, strict=True):
        rows = window["peak_normal_force"][valid][stamps == tick]
        envs = window["env"][:, None].expand_as(valid)[valid][stamps == tick]
        torch.testing.assert_close(rows.float(), row[envs].half().float(), rtol=0., atol=0.)
    assert (window["contact_fraction"][~valid] == 0).all()
    prefill = next(replay.prefill_batches(64))
    assert prefill["contact_fraction"].shape == (12, CONTACT_REGIONS)

    path = tmp_path / "labelled.pt"
    replay.save(path, identity=LABELLED)
    restored = OnlineReplay.load(path, device="cpu", identity=LABELLED)
    assert restored.contact_labels
    for name in ("contact_fraction", "peak_normal_force"):
        assert torch.equal(restored._storage[name][:replay.size], replay._storage[name][:replay.size])
    replay.save(tmp_path / "unregistered.pt", identity={})
    with pytest.raises(ValueError, match="contact labels"):
        OnlineReplay.load(tmp_path / "unregistered.pt", device="cpu", identity={})
    unlabelled = OnlineReplay(4, 2, "cpu")
    plain = {name: value for name, value in _tick(0).items() if name not in ("contact_fraction", "peak_normal_force")}
    unlabelled.add(plain)
    unlabelled.save(tmp_path / "plain.pt", identity=LABELLED)
    with pytest.raises(ValueError, match="contact labels"):
        OnlineReplay.load(tmp_path / "plain.pt", device="cpu", identity=LABELLED)
    with pytest.raises(ValueError, match="floating-point"):
        bad = _tick(0)
        bad["contact_fraction"] = bad["contact_fraction"].bool()
        _labelled_replay(0).add(bad)


def test_contact_head_keeps_the_trunk_and_historical_weights(cube1_model):
    torch.manual_seed(3)
    plain = OnlineDynamics(cube1_model, "cpu")
    torch.manual_seed(3)
    headed = OnlineDynamics(cube1_model, "cpu", contact_head=True)
    assert not has_contact_head(plain.state_dict()) and has_contact_head(headed.state_dict())
    extra = set(headed.state_dict()) - set(plain.state_dict())
    assert extra == {"contact_head.weight", "contact_head.bias", "contact_pos_weight"}
    for name, value in plain.state_dict().items():
        assert torch.equal(value, headed.state_dict()[name]), name
    assert headed.export_config()["contact_head"]["regions"] == 12
    row = _tick(2)
    state = plain(row["x"], row["u"], row["aux"], CONTEXT)
    other, logits, log_force = headed.forward_with_contact(row["x"], row["u"], row["aux"], CONTEXT)
    torch.testing.assert_close(state, other, rtol=0., atol=0.)
    torch.testing.assert_close(headed(row["x"], row["u"], row["aux"], CONTEXT), state, rtol=0., atol=0.)
    assert logits.shape == log_force.shape == (2, CONTACT_REGIONS)
    with pytest.raises(RuntimeError, match="no contact head"):
        plain.forward_with_contact(row["x"], row["u"], row["aux"], CONTEXT)


def test_contact_loss_is_supervised_every_step_and_trains_head_and_trunk(cube1_model):
    torch.manual_seed(3)
    plain = OnlineDynamics(cube1_model, "cpu")
    torch.manual_seed(3)
    headed = OnlineDynamics(cube1_model, "cpu", contact_head=True)
    replay = _labelled_replay()
    batches = [_with_context(batch, CONTEXT) for batch in replay.prefill_batches(5)]
    fit_normalizers(plain, iter(deepcopy(batches)))
    report = fit_normalizers(headed, iter(batches))
    labels = replay._storage["contact_fraction"][:replay.size].float().gt(0).flatten(0, 1)
    rate = labels.float().mean(0)
    torch.testing.assert_close(headed.contact_pos_weight, positive_weight(rate))
    assert headed.contact_pos_weight.max() == CONTACT_HEAD.max_positive_weight
    assert report["contact_pos_weight"] == headed.contact_pos_weight.tolist()

    batch = replay.sample(8, 4)
    (plain_loss,), plain_stats = d0_losses(plain, None, batch, CONTEXT)
    (loss,), stats = d0_losses(headed, None, batch, CONTEXT)
    torch.testing.assert_close(stats["state_loss"], plain_stats["state_loss"])
    expected = (plain_loss + CONTACT_HEAD.contact_weight * stats["contact_loss"]
                + CONTACT_HEAD.force_weight * stats["contact_force_loss"])
    torch.testing.assert_close(loss, expected)
    assert float(stats["contact_loss"]) > 0. and float(stats["contact_force_loss"]) > 0.
    loss.backward()
    assert torch.count_nonzero(headed.contact_head.weight.grad)
    assert torch.count_nonzero(headed.net[0].weight.grad)

    unlabelled = {name: value for name, value in batch.items() if name not in ("contact_fraction", "peak_normal_force")}
    with pytest.raises(ValueError, match="contact labels"):
        d0_losses(headed, None, unlabelled, CONTEXT)
    (still,), _ = d0_losses(plain, None, unlabelled, CONTEXT)
    torch.testing.assert_close(still, plain_loss)

    metrics = prediction_metrics(headed, batch, CONTEXT, horizons=(1, 4))
    assert set(metrics["h4"]["contact"]["contact_f1_by_region"]) == set(REGION_NAMES)
    assert "contact" not in prediction_metrics(plain, batch, CONTEXT, horizons=(1,))["h1"]


def test_horizon_metrics_count_f1_onsets_and_force():
    labels = torch.zeros(1, 3, CONTACT_REGIONS)
    labels[0, 1:, 0] = 1.
    labels[0, :, 1] = 1.
    batch = dict(contact_fraction=labels, peak_normal_force=labels * (torch.e - 1.))
    logits = torch.full((1, 3, CONTACT_REGIONS), -1.)
    logits[0, 2, 0] = 1.
    logits[0, :, 1] = 1.
    force = torch.ones(1, 3, CONTACT_REGIONS) * .5
    mask = torch.ones(1, 3, dtype=torch.bool)
    rows = horizon_metrics(logits, force, batch, mask, (1, 2, 3))
    assert rows["h1"]["contact_f1"] == 1. and "onsets" not in rows["h1"]
    assert rows["h2"]["onsets"] == 1 and rows["h2"]["onset_recall"] == 0.
    assert rows["h2"]["contact_f1_by_region"]["left_thumb"] == 0.
    assert rows["h3"]["contact_f1"] == 1. and rows["h3"]["onsets"] == 0
    assert rows["h3"]["contact_f1_by_region"]["right_palm"] is None
    assert rows["h1"]["positive_log1p_force_mae"] == pytest.approx(.5)


def test_contact_options_follow_the_saved_run(tmp_path):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train import _contact_options

    args = SimpleNamespace(resume=None, contact_head=True, contact_labels=None, output=tmp_path)
    _contact_options(args)
    assert args.contact_head and args.contact_labels
    (tmp_path / "manifest.json").write_text(json.dumps({"identity": {"contact": {"labels": True, "head": None}}}))
    args = SimpleNamespace(resume="latest", contact_head=None, contact_labels=None, output=tmp_path)
    _contact_options(args)
    assert not args.contact_head and args.contact_labels
    (tmp_path / "manifest.json").write_text(json.dumps({"identity": {}}))
    args = SimpleNamespace(resume="latest", contact_head=None, contact_labels=None, output=tmp_path)
    _contact_options(args)
    assert not args.contact_head and not args.contact_labels


def test_native_collection_records_labels_and_trains_the_head(tmp_path, cube1_model):
    from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
    from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_learner_config, make_physical_env
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import fit_prefill_normalizers
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import OnlineCubeEngine

    library = Path(__file__).resolve().parents[2] / "data/hoi/processed/cube1_1085186d_000165_000543"
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        reference, _ = load_cube1_reference(library, cube1_model)
        starts = shared_starts(library / "rsi_qualification.json", reference)
        cfg = make_learner_config(seed=49, wm_only_iters=1, warmup_steps=12, buffer_steps=12, wm_window=3,
                                  wm_batch=4, pi_batch=4, horizon=4, critic_epochs=1, critic_minibatches=2,
                                  amp=False, compile=False)
        physical = make_physical_env(cube1_model, reference, starts, num_envs=2, device="cpu", horizon=640)
        replay = OnlineReplay(cfg.buffer_steps, physical.num_envs, physical.device, contact_labels=True)
        engine = OnlineCubeEngine(physical, cfg, tmp_path / "run", replay=replay,
                                  world_model=OnlineDynamics(cube1_model, physical.device, contact_head=True))
        engine.collect(cfg.warmup_steps)
        fraction = replay._storage["contact_fraction"].float()
        force = replay._storage["peak_normal_force"].float()
        assert ((fraction >= 0) & (fraction <= 1)).all()
        torch.testing.assert_close(fraction * 10, (fraction * 10).round(), rtol=0., atol=1e-2)
        assert (force >= 0).all() and ((fraction > 0) <= (force >= .05 - 1e-3)).all()
        assert (fraction > 0).any(), "Cube1 reference starts hold the object"
        report = fit_prefill_normalizers(engine.wm, engine.fail_head, replay, engine.task.simulator_context,
                                         expected_steps=cfg.warmup_steps)
        assert len(report["contact_pos_weight"]) == CONTACT_REGIONS
        engine.iteration = 1
        before = engine.wm.contact_head.weight.detach().clone()
        stats = engine.fit_world_model()
        assert float(stats["contact_loss"]) > 0.
        assert not torch.equal(before, engine.wm.contact_head.weight)
    finally:
        torch.set_num_threads(previous)


def test_ab_script_runs_on_a_labelled_cube1_replay(tmp_path, cube1_model, monkeypatch):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import contact_head_ab

    replay = OnlineReplay(12, 4, "cpu", contact_labels=True)
    for tick in range(12):
        first, second = _tick(tick), _tick(tick + 50)
        replay.add({name: torch.cat((first[name], second[name])) if name != "episode_id"
                    else torch.arange(4) for name in first})
    identity = dict(LABELLED, run_id="synthetic", physical=dict(asset_id="cube1", num_envs=4,
                                                                 physics_context=[0., 0., -9.81, *[.1] * 7]))
    path = tmp_path / "labelled.replay.pt"
    replay.save(path, identity=identity)
    output = tmp_path / "ab"
    monkeypatch.setattr(sys, "argv", ["contact_head_ab", "--replay", str(path), "--output", str(output),
                                      "--device", "cpu", "--updates", "2", "--eval-interval", "1", "--batch", "4",
                                      "--window", "3", "--eval-windows", "6", "--holdout-every", "2",
                                      "--normalizer-transitions", "40"])
    contact_head_ab.main()
    report = json.loads((output / "ab_report.json").read_text())
    assert report["final"]["update"] == 2 and len(report["history"]) == 2
    assert set(report["final"]["verdict"]["checks"]) == {"C1", "C2", "C3", "D1", "D2", "D3"}
    assert "contact" in report["final"]["B_contact_head"]["open_loop"]["h1"]
    assert "contact" not in report["final"]["A_baseline"]["open_loop"]["h1"]
    assert report["provenance"]["held_out_lanes"] == 2
    assert (output / "B_contact_head.pt").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real Warp, CUDA Graph and Inductor need CUDA")
def test_contact_head_eager_graph_and_compiled_parity_on_fresh_warp_transitions(tmp_path):
    from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.adaptive_reset import enable_full_reference
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.contact_repair import open_scene
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import fit_prefill_normalizers
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import OnlineCubeEngine
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import LIBRARY, config

    torch.manual_seed(49)
    device = torch.device("cuda:0")
    # V1-G trains without the failure head (its termination does not stop on penetration), so the
    # compiled WM loss has a single output, as in training.
    cfg = replace(config(smoke=True, seed=49), failure_head=False)
    _, model, reference, starts = open_scene(SimpleNamespace(library=LIBRARY))

    def new_engine(label):
        physical = make_physical_env(model, reference, starts, num_envs=8, device=device, seed=49)
        enable_full_reference(physical)
        replay = OnlineReplay(cfg.buffer_steps, physical.num_envs, device, seed=120, contact_labels=True)
        wm = OnlineDynamics(model, device, geometry=physical.hand_object_geometry, contact_head=True)
        return OnlineCubeEngine(physical, cfg, tmp_path / label, world_model=wm, replay=replay)

    eager_engine = new_engine("eager")
    buffer = eager_engine.buffer
    eager_engine.collect(cfg.warmup_steps)
    assert (buffer._storage["contact_fraction"][:buffer.size].float() > 0).any()
    fit_prefill_normalizers(eager_engine.wm, eager_engine.fail_head, buffer, eager_engine.task.simulator_context,
                            expected_steps=cfg.warmup_steps)
    names = eager_engine.wm_update_names
    assert names == ("wm",)
    initial = {name: deepcopy(eager_engine.modules()[name].state_dict()) for name in names}

    def matched(label):
        engine = new_engine(label)
        for name in names:
            engine.modules()[name].load_state_dict(initial[name])
        return engine

    graph_engine, compiled_engine = matched("graph"), matched("compiled")
    compiled_engine.use_compiled_world_model()
    graph = WorldModelGradientGraph(graph_engine, names=names)
    for _ in range(2):
        batch = buffer.sample(cfg.wm_batch, cfg.wm_window)
        eager_losses, eager_stats = eager_engine.world_model_losses(batch)
        assert float(eager_stats["contact_loss"]) > 0.
        eager_grads = tuple(torch.autograd.grad(loss, tuple(eager_engine.modules()[name].parameters()))
                            for name, loss in zip(names, eager_losses, strict=True))
        graph_stats, graph_grads = graph(batch)
        compiled_losses, compiled_stats = compiled_engine.world_model_losses(batch)
        compiled_grads = tuple(torch.autograd.grad(loss, tuple(compiled_engine.modules()[name].parameters()))
                               for name, loss in zip(names, compiled_losses, strict=True))
        for stats, grads in ((graph_stats, graph_grads), (compiled_stats, compiled_grads)):
            for name in eager_stats:
                torch.testing.assert_close(stats[name], eager_stats[name], rtol=1.e-4, atol=2.e-6)
            for eager, other in zip(eager_grads, grads, strict=True):
                for a, b in zip(eager, other, strict=True):
                    torch.testing.assert_close(b, a, rtol=2.e-4, atol=2.e-6)
    path = tmp_path / "warp_labels.pt"
    buffer.save(path, identity=LABELLED)
    restored = OnlineReplay.load(path, device=device, identity=LABELLED)
    for name in ("contact_fraction", "peak_normal_force"):
        assert torch.equal(restored._storage[name][:buffer.size], buffer._storage[name][:buffer.size])
