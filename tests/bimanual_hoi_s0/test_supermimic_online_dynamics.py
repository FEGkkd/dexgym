"""Scratch D0 normalization, physical labels, and CUDA Graph update parity."""

from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dexgym.algorithms.supermimic.dex_reference.networks import FailureHead
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import BasicWorldModel
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_DIM, STATE_SLICES
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import (
    OnlineDynamics, d0_losses, fit_prefill_normalizers, prediction_metrics,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import MEMORY_DIM
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.wm_breakdown import WorldModelBreakdown


class _Features(nn.Module):
    feature_dim = 6

    def forward(self, state, issued, auxiliary, physics):
        return torch.cat((state[..., :2], issued[..., :2], physics[..., :2]), -1)


def _prefill_tick(tick, num_envs=2):
    identity = torch.eye(3).flatten()
    x = torch.zeros(num_envs, STATE_DIM)
    x[:, STATE_SLICES["object_rotation"]] = identity
    x[:, STATE_SLICES["wrist_rotation"]] = identity.repeat(2)
    x[:, 0] = torch.arange(num_envs) * .1 + tick * .02
    following = x.clone()
    following[:, 0] += (torch.arange(num_envs) + 1) * (tick + 1) * .01
    memory = torch.cat((torch.zeros(6), identity.repeat(2))).expand(num_envs, -1)
    command = torch.cat((x[:, :40] + .03, memory), -1)
    valid = torch.ones(num_envs, dtype=torch.bool)
    failure = torch.arange(num_envs) == (tick % num_envs)
    return dict(x=x, x1=following, u=command, aux=memory, m=torch.zeros(num_envs, MEMORY_DIM),
                reward=torch.zeros(num_envs), valid=valid, done=failure, terminated=failure,
                truncated=torch.zeros_like(valid), safety_failure=failure, imagination_valid=valid,
                episode_id=torch.arange(num_envs), reference_cursor=torch.full((num_envs,), tick),
                next_reference_cursor=torch.full((num_envs,), tick + 1))


def test_replay_breakdown_keeps_every_window_and_sampler_state():
    ordinary, timed = (OnlineReplay(8, 3, "cpu", seed=19) for _ in range(2))
    for step in range(12):
        row = _prefill_tick(step, num_envs=3)
        if step % 3 == 1:
            row["valid"][1] = False
        ordinary.add(row)
        timed.add(row)

    timing = WorldModelBreakdown()
    started = perf_counter()
    for _ in range(10):
        expected = ordinary.sample(24, 8)
        actual = timed.sample(24, 8, timing=timing)
        assert expected.keys() == actual.keys()
        assert all(torch.equal(expected[key], actual[key]) for key in expected)
        assert ordinary.counts() == timed.counts()
        assert torch.equal(ordinary.generator.get_state(), timed.generator.get_state())
        with timing.measure_update(timed.device):
            pass

    measured = timing.metrics(perf_counter() - started)
    assert measured["updates"] == 10
    assert 0 < measured["coverage_fraction"] <= 1
    assert "cuda_event_seconds" not in measured


def test_prefill_normalization_and_losses_use_current_valid_records_and_separate_gradients():
    replay = OnlineReplay(4, 2, "cpu", seed=19)
    model = BasicWorldModel(_Features(), variant="d0", hidden=(8,))
    head = FailureHead(64, STATE_DIM)
    first = _prefill_tick(0)
    first["valid"][1] = False
    first["x1"][1] = float("nan")
    replay.add(first)
    replay.add(_prefill_tick(1))
    context = torch.zeros(2, 10)
    with pytest.raises(ValueError, match="configured physical prefill"):
        fit_prefill_normalizers(model, head, replay, context, expected_steps=3)
    fitted = fit_prefill_normalizers(model, head, replay, context, expected_steps=2, batch_size=3)
    assert fitted["source"] == "scratch_physical_prefill"
    assert fitted["physical_prefill_transitions"] == 4
    assert fitted["fitted_transitions"] == fitted["failure_positions"] == 3
    assert fitted["failure_positive"] == 2
    with pytest.raises(ValueError, match="already fitted"):
        fit_prefill_normalizers(model, head, replay, context)

    batch = replay.sample(24, 2)
    (wm_loss, failure_loss), stats = d0_losses(model, head, batch, context, keypoint_weight=0.)
    assert torch.isfinite(wm_loss) and torch.isfinite(failure_loss)
    assert int(stats["wm_state_positions"]) == int(stats["failure_positions"]) == int(batch["mask"].sum())
    assert int(stats["failure_positive"]) == int((batch["mask"] & batch["safety_failure"]).sum())
    failure_loss.backward()
    assert all(parameter.grad is None for parameter in model.parameters())
    assert any(parameter.grad.abs().sum() > 0 for parameter in head.parameters())
    wm_loss.backward()
    assert torch.isfinite(model.net[-1].weight.grad).all()
    assert torch.count_nonzero(model.net[-1].weight.grad)


def test_online_model_uses_actual_cube1_geometry_and_fixed_d0_contract():
    model = OnlineDynamics(load_object_asset("cube1").load_model(), "cpu")
    assert model.export_config()["input_dim"] == 370
    assert model.export_config()["output_dim"] == 92
    assert model.export_config()["hidden"] == [2048, 2048, 2048]
    row = _prefill_tick(0)
    issued = row["u"].clone().requires_grad_()
    context = torch.zeros(2, 10)
    prediction = model(row["x"], issued, row["aux"], context)
    wrist = prediction[:, STATE_SLICES["wrist_position"]]
    gradient, = torch.autograd.grad(wrist.square().sum() + wrist.sum(), issued)
    assert torch.isfinite(prediction).all() and torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[..., 40:])

    batch = {key: row[key][:, None] for key in ("x", "x1", "u", "aux")}
    batch.update(mask=torch.ones(2, 1, dtype=torch.bool), env=torch.arange(2))
    metrics = prediction_metrics(model, batch, context, horizons=(1,))
    assert metrics["h1"]["physical_windows"] == 2
    assert metrics["h1"]["object_position_mm"]["p95"] == 0.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real Warp and CUDA Graph require CUDA")
def test_online_d0_eager_graph_parity_on_fresh_warp_transitions(tmp_path):
    from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.adaptive_reset import enable_full_reference
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.contact_repair import open_scene
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import OnlineCubeEngine
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import LIBRARY, config

    torch.manual_seed(49)
    device = torch.device("cuda:0")
    cfg = config(smoke=True, seed=49)
    _, model, reference, starts = open_scene(SimpleNamespace(library=LIBRARY))

    def new_engine(label):
        physical = make_physical_env(model, reference, starts, num_envs=8, device=device, seed=49)
        enable_full_reference(physical)
        replay = OnlineReplay(cfg.buffer_steps, physical.num_envs, device, seed=120)
        return OnlineCubeEngine(physical, cfg, tmp_path / label, world_model=OnlineDynamics(model, device), replay=replay)

    eager_engine = new_engine("eager")
    buffer = eager_engine.buffer
    collection = eager_engine.collect(cfg.warmup_steps)
    assert int(collection["physical_solver_substeps"]) > 0
    fit = fit_prefill_normalizers(eager_engine.wm, eager_engine.fail_head, buffer, eager_engine.task.simulator_context,
                                 expected_steps=cfg.warmup_steps)
    assert fit["fitted_transitions"] > 0

    # Parameter autograd nodes can remember the stream of their first backward.
    # Keep eager and captured parameters distinct, as in separate experiment runs.
    graph_engine = new_engine("graph")
    names = ("wm", "fail_head")
    eager_modules = {name: eager_engine.modules()[name] for name in names}
    graph_modules = {name: graph_engine.modules()[name] for name in names}
    initial = {name: deepcopy(module.state_dict()) for name, module in eager_modules.items()}
    for name, module in graph_modules.items():
        module.load_state_dict(initial[name])
    graph = WorldModelGradientGraph(graph_engine)
    for _ in range(2):
        # A second independent replay draw checks graph input refresh on the same storage.
        batch = buffer.sample(cfg.wm_batch, cfg.wm_window)
        assert batch["mask"][:, -1].any()
        eager_losses, eager_stats = eager_engine.world_model_losses(batch)
        eager_grads = tuple(torch.autograd.grad(loss, tuple(eager_modules[name].parameters()))
                            for name, loss in zip(names, eager_losses, strict=True))
        graph_stats, graph_grads = graph(batch)
        for name in eager_stats:
            torch.testing.assert_close(graph_stats[name], eager_stats[name], rtol=1.e-4, atol=2.e-6)
        for eager, captured in zip(eager_grads, graph_grads, strict=True):
            for a, b in zip(eager, captured, strict=True):
                torch.testing.assert_close(b, a, rtol=2.e-4, atol=2.e-6)
        for name, module in graph_modules.items():
            for field, value in module.state_dict().items():
                torch.testing.assert_close(value, initial[name][field], rtol=0., atol=0.)
            assert graph_engine.optimizers[name].state_dict()["state"] == {}

    for name, loss, gradients in zip(names, eager_losses, eager_grads, strict=True):
        eager_engine._apply(name, loss, gradients)
    for name, module in eager_modules.items():
        assert any(not torch.equal(value, initial[name][field]) for field, value in module.named_parameters())
    graph_losses = graph_stats["wm_loss"], graph_stats["failure_loss"]
    for name, loss, gradients in zip(names, graph_losses, graph_grads, strict=True):
        graph_engine._apply(name, loss, gradients)
        eager_updated = eager_modules[name].state_dict()
        eager_optimizer = eager_engine.optimizers[name].state_dict()["state"]
        for field, value in graph_modules[name].state_dict().items():
            torch.testing.assert_close(value, eager_updated[field], rtol=2.e-4, atol=2.e-6)
        for parameter_id, state in graph_engine.optimizers[name].state_dict()["state"].items():
            for field, value in state.items():
                torch.testing.assert_close(value, eager_optimizer[parameter_id][field], rtol=2.e-4, atol=2.e-6)


def test_a_hand_that_is_nominal_in_the_prefill_keeps_its_known_scale(monkeypatch):
    """With DEXGYM_GAP_RAMP the prefill has no spread in the hand context; its inputs must not be divided by the floor later on."""
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import online_dynamics as dynamics
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.state_features import FEATURE_DIM, FEATURE_SLICES

    monkeypatch.setattr(dynamics.HandContextFeatures, "feature_dim", FEATURE_DIM + 102)
    wm = torch.nn.Module()
    wm.features, wm.input_std_floor = dynamics.HandContextFeatures.__new__(dynamics.HandContextFeatures), .01
    wm.input_mean, wm.input_std = torch.full((FEATURE_DIM + 102,), .3), torch.full((FEATURE_DIM + 102,), .01)
    wm.input_std[:FEATURE_DIM] = .5
    assert dynamics.fix_hand_context_scale(wm) == 102
    assert torch.equal(wm.input_mean[:FEATURE_DIM], torch.full((FEATURE_DIM,), .3)) and not wm.input_mean[FEATURE_DIM:].any()
    expected = torch.cat((torch.ones(60), wm.input_std[FEATURE_SLICES["finger_control"]], torch.ones(2)))
    assert torch.equal(wm.input_std[FEATURE_DIM:], expected) and torch.equal(wm.input_std[:FEATURE_DIM], torch.full((FEATURE_DIM,), .5))
    wm.features = _Features()
    assert dynamics.fix_hand_context_scale(wm) == 0
