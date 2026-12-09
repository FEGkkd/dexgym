"""CUDA update parity on the online Cube1 learner and its physical replay."""

import json
import math
import os
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch


_GRADIENT_TOL = 1e-5
_PARAMETER_TOL = 1e-4
_UPDATES = 10


def _named_parameters(engine):
    return {
        f"{module_name}.{name}": parameter
        for module_name in engine.wm_update_names
        for name, parameter in engine.modules()[module_name].named_parameters()
    }


def _relative_l2(numerator, denominator):
    if denominator:
        return math.sqrt(numerator / denominator)
    return 0. if numerator == 0. else math.inf


def _relative_errors(expected, actual, tolerance):
    assert expected.keys() == actual.keys()
    errors, numerators, denominators = {}, [], []
    for name, reference in expected.items():
        reference = reference.detach().to(device="cpu", dtype=torch.float64)
        candidate = actual[name].detach().to(device="cpu", dtype=torch.float64)
        assert candidate.shape == reference.shape, name
        numerator = (candidate - reference).square().sum().item()
        denominator = reference.square().sum().item()
        error = _relative_l2(numerator, denominator)
        assert math.isfinite(error) and error <= tolerance, (name, error, tolerance)
        errors[name] = error
        numerators.append(numerator)
        denominators.append(denominator)
    overall = _relative_l2(math.fsum(numerators), math.fsum(denominators))
    assert math.isfinite(overall) and overall <= tolerance, (overall, tolerance)
    return {"overall": overall, "per_parameter": errors}


def _assert_exact(expected, actual):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0., atol=0., check_device=False)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_exact(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(expected, actual, strict=True):
            _assert_exact(left, right)
    else:
        assert actual == expected


def _optimizer_steps(engine, names):
    steps = {}
    for name in names:
        optimizer = engine.optimizers[name]
        parameters = dict(engine.modules()[name].named_parameters())
        for parameter_name, parameter in parameters.items():
            state = optimizer.state.get(parameter, {})
            steps[f"{name}.{parameter_name}"] = int(state["step"].item()) if state else 0
    return steps


def _rng_state(engine):
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(engine.device),
        "collector": engine.generator.get_state(),
        "sampler": engine.buffer.generator.get_state(),
    }


def _unchanged_by_capture(engine, batch, cpu_tree):
    graph = engine._wm_update_graph
    assert graph is not None
    before = deepcopy(cpu_tree(engine.state_dict()))
    rng = _rng_state(engine)
    replay_counts = engine.buffer.counts()
    gradients = {name: None if parameter.grad is None else parameter.grad.detach().clone()
                 for name, parameter in _named_parameters(engine).items()}

    graph.capture(engine._world_model_graph_inputs(batch))
    torch.cuda.synchronize(engine.device)
    assert graph.graph is not None

    after = engine.state_dict()
    before.pop("wall_seconds")
    after.pop("wall_seconds")
    _assert_exact(before, after)
    _assert_exact(rng, _rng_state(engine))
    assert engine.buffer.counts() == replay_counts
    _assert_exact(gradients, {name: parameter.grad for name, parameter in _named_parameters(engine).items()})


def _unclipped_gradients(engine):
    result = {}
    for module_name in engine.wm_update_names:
        raw_norm = engine.last_gradients[module_name].item()
        assert math.isfinite(raw_norm) and raw_norm > 0.
        # The production clip uses clamp(1 / (total_norm + 1e-6), max=1).
        inverse_clip = max(1., raw_norm + 1e-6)
        for name, parameter in engine.modules()[module_name].named_parameters():
            assert parameter.grad is not None
            result[f"{module_name}.{name}"] = parameter.grad.detach().cpu().double() * inverse_clip
    return result


def _check_losses(eager, captured, loss_names):
    assert eager.keys() == captured.keys()
    errors = {}
    for name in loss_names:
        reference, actual = eager[name].item(), captured[name].item()
        assert math.isfinite(reference) and math.isfinite(actual) and reference != 0., name
        errors[name] = abs(actual - reference) / abs(reference)
        assert errors[name] <= _GRADIENT_TOL, (name, errors[name])
    for name, value in eager.items():
        if not value.is_floating_point():
            _assert_exact(value, captured[name])
    return errors


def _sample_without_advancing(engine):
    replay = engine.buffer
    state = replay.generator.get_state()
    sequences, positions = replay.sampled_wm_sequences, replay.sampled_wm_positions
    try:
        return replay.sample(engine.cfg.wm_batch, engine.cfg.wm_window)
    finally:
        replay.generator.set_state(state)
        replay.sampled_wm_sequences, replay.sampled_wm_positions = sequences, positions


@pytest.fixture
def fp32_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Cube1 WM update graph parity")
    device = torch.device("cuda:0")
    old_precision = torch.get_float32_matmul_precision()
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        try:
            assert not torch.backends.cuda.matmul.allow_tf32
            torch.manual_seed(49)
            yield device
        finally:
            torch.set_float32_matmul_precision(old_precision)
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


def test_cube1_wm_compiled_eager_graph_parity_and_resume(tmp_path, fp32_cuda):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.adaptive_reset import enable_full_reference
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import (
        DEFAULT_CLIP, DEFAULT_LIBRARY, open_cube1_scene,
    )
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import OnlineDynamics, fit_prefill_normalizers
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import OnlineCubeEngine
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1G_ACTOR_LR
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_physical_checkpoint import restore_physical_checkpoint
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import (
        config, cpu_tree, load_checkpoint, restore_rng, save_checkpoint,
    )
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import (
        ACTION_SCALES, EXPLORATION_ACTION_NOISE, REWARD_CONFIG, TERMINATION_CONFIG,
    )

    root = Path(__file__).resolve().parents[2]
    library = Path(os.environ.get("CUBE1_WM_PARITY_LIBRARY", DEFAULT_LIBRARY))
    default_qualification = root / "artifacts/cube1_v3/inputs_002030_002401/rsi_qualification.json"
    qualification = Path(os.environ.get("CUBE1_WM_PARITY_QUALIFICATION", default_qualification))
    if not library.is_dir() or not qualification.is_file():
        pytest.skip(f"Qualified Cube1 v3 fixture unavailable ({library}, {qualification})")
    cfg = replace(config(smoke=True, seed=49), actor_lr=V1G_ACTOR_LR,
                  action_noise=EXPLORATION_ACTION_NOISE, failure_head=TERMINATION_CONFIG.terminate_on_penetration,
                  wm_batches=_UPDATES, wm_batch=int(os.environ.get("CUBE1_WM_PARITY_BATCH", "256")))
    assert not cfg.failure_head and cfg.wm_window == 8
    _, model, reference, starts = open_cube1_scene(library, DEFAULT_CLIP, None, qualification)
    device = fp32_cuda

    def new_engine(name, *, capture):
        physical = make_physical_env(
            model, reference, starts, num_envs=8, device=device, seed=cfg.seed,
            reward_config=REWARD_CONFIG, termination_config=TERMINATION_CONFIG, action_config=ACTION_SCALES,
        )
        enable_full_reference(physical, adaptive=True)
        wm = OnlineDynamics(model, device, geometry=physical.hand_object_geometry)
        replay = OnlineReplay(cfg.buffer_steps, physical.num_envs, device, seed=cfg.seed + 71, graded_penetration=True)
        engine = OnlineCubeEngine(physical, cfg, tmp_path / name, world_model=wm, replay=replay, v1g=True,
                                  backend="cuda_graph" if capture else "eager")
        engine.use_compiled_world_model()
        if capture:
            engine.use_world_model_update_graph()
        return engine

    eager = new_engine("eager", capture=False)
    collection = eager.collect(cfg.warmup_steps)
    assert int(collection["physical_solver_substeps"]) > 0
    fitted = fit_prefill_normalizers(eager.wm, eager.fail_head, eager.buffer, eager.task.simulator_context,
                                    expected_steps=cfg.warmup_steps)
    assert fitted["fitted_transitions"] > 0
    assert eager.wm_update_names == ("wm",)
    identity = {"task_version": eager.task_version, "reward": asdict(eager.task.reward_config),
                "fresh_initialization": {"world_model": True}}

    def save(engine):
        return save_checkpoint(tmp_path, engine, identity, fitted, {}, [], None,
                               milestone=False, evaluation_pending=False)

    def load(engine):
        payload, engine.buffer = load_checkpoint(tmp_path, "latest", identity, device, exact_run=True)
        restore_physical_checkpoint(engine.env, payload["physical"])
        engine.load_state_dict(payload["engine"])
        restore_rng(payload["rng"])
        return payload

    save(eager)
    captured = new_engine("captured", capture=True)
    load(captured)
    initial = deepcopy(cpu_tree(eager.state_dict()))
    _assert_exact(initial["modules"], captured.state_dict()["modules"])
    _assert_exact(eager.task.simulator_context, captured.task.simulator_context)
    _assert_exact(_rng_state(eager), _rng_state(captured))
    batch = _sample_without_advancing(captured)
    _assert_exact(_sample_without_advancing(eager), batch)
    assert bool(batch["mask"][:, -1].any())
    _unchanged_by_capture(captured, batch, cpu_tree)
    native_graph = captured._wm_update_graph.graph

    for step in range(1, _UPDATES + 1):
        rng = _rng_state(eager)
        eager_stats = eager.fit_world_model()
        assert torch.equal(rng["torch"], torch.get_rng_state())
        assert torch.equal(rng["cuda"], torch.cuda.get_rng_state(device))
        captured_stats = captured.fit_world_model()
        assert captured._wm_update_graph.graph is native_graph
        assert torch.equal(rng["torch"], torch.get_rng_state())
        assert torch.equal(rng["cuda"], torch.cuda.get_rng_state(device))
        _assert_exact(_rng_state(eager), _rng_state(captured))
        assert eager.buffer.counts() == captured.buffer.counts()
        assert eager.wm_updates == captured.wm_updates == step
        assert eager.policy_updates == eager.critic_updates == captured.policy_updates == captured.critic_updates == 0
        eager_steps = _optimizer_steps(eager, ("wm", "fail_head"))
        assert eager_steps == _optimizer_steps(captured, ("wm", "fail_head"))
        assert set(value for name, value in eager_steps.items() if name.startswith("wm.")) == {step}
        assert set(value for name, value in eager_steps.items() if name.startswith("fail_head.")) == {0}
        loss_errors = _check_losses(eager_stats, captured_stats, eager.wm_loss_keys)
        if step == 1:
            first_loss = loss_errors
            first_gradients = _relative_errors(
                _unclipped_gradients(eager), _unclipped_gradients(captured), _GRADIENT_TOL,
            )
            eager_norm = eager.last_gradients["wm"].item()
            graph_norm = captured.last_gradients["wm"].item()
            first_gradients["preclip_norm_relative"] = abs(graph_norm - eager_norm) / eager_norm
            assert first_gradients["preclip_norm_relative"] <= _GRADIENT_TOL
            first_stats = captured_stats
            first_stats_snapshot = cpu_tree(captured_stats)

    # Graph metrics can be retained over future replays just like eager metrics.
    _assert_exact(first_stats_snapshot, first_stats)
    parameter_errors = _relative_errors(_named_parameters(eager), _named_parameters(captured), _PARAMETER_TOL)
    state_after_ten = captured.state_dict()
    for name in ("actor", "critic", "fail_head"):
        _assert_exact(initial["modules"][name], state_after_ten["modules"][name])
        _assert_exact(initial["optimizers"][name], state_after_ten["optimizers"][name])
    assert any(not torch.equal(initial["modules"]["wm"][name].to(device), parameter)
               for name, parameter in captured.wm.named_parameters())

    captured.iteration = 1
    save(captured)
    next_stats = cpu_tree(captured.fit_world_model())
    next_parameters = {name: value.detach().cpu() for name, value in _named_parameters(captured).items()}
    next_rng = _rng_state(captured)
    next_counts = captured.buffer.counts()
    captured._wm_update_graph.reset()
    del captured, eager, native_graph, state_after_ten

    resumed = new_engine("resumed", capture=True)
    checkpoint = load(resumed)
    checkpoint_state, restored_state = checkpoint["engine"], resumed.state_dict()
    for state in (checkpoint_state, restored_state):
        state.pop("wall_seconds")
    _assert_exact(checkpoint_state, restored_state)
    _assert_exact(checkpoint["rng"]["torch"], torch.get_rng_state())
    _assert_exact(checkpoint["rng"]["cuda"][device.index], torch.cuda.get_rng_state(device))
    assert resumed.wm_updates == _UPDATES
    _unchanged_by_capture(resumed, _sample_without_advancing(resumed), cpu_tree)
    resumed_stats = resumed.fit_world_model()
    resume_loss = _check_losses(next_stats, resumed_stats, resumed.wm_loss_keys)
    resume_parameters = _relative_errors(next_parameters, _named_parameters(resumed), _PARAMETER_TOL)
    assert resumed.wm_updates == _UPDATES + 1
    assert set(_optimizer_steps(resumed, ("wm",)).values()) == {_UPDATES + 1}
    _assert_exact(next_rng, _rng_state(resumed))
    assert next_counts == resumed.buffer.counts()

    resumed._wm_update_graph.reset()
    del resumed, restored_state

    # A graph checkpoint retains Adam steps and moment tensors in eager too.
    reverted = new_engine("reverted", capture=False)
    load(reverted)
    assert not any(group["capturable"] for group in reverted.optimizers["wm"].param_groups)
    reverted_stats = reverted.fit_world_model()
    reverted_loss = _check_losses(next_stats, reverted_stats, reverted.wm_loss_keys)
    reverted_parameters = _relative_errors(next_parameters, _named_parameters(reverted), _PARAMETER_TOL)
    assert set(_optimizer_steps(reverted, ("wm",)).values()) == {_UPDATES + 1}
    _assert_exact(next_rng, _rng_state(reverted))
    assert next_counts == reverted.buffer.counts()

    print("CUBE1_WM_GRAPH_PARITY " + json.dumps({
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "tf32": False,
        "reference_sha256": reference.sha256, "batch": cfg.wm_batch, "horizon": cfg.wm_window,
        "updates": _UPDATES, "capture_hidden_updates": 0, "first_loss_relative": first_loss,
        "first_gradient_relative": first_gradients, "ten_update_parameter_relative": parameter_errors,
        "checkpoint_next_loss_relative": resume_loss, "checkpoint_next_parameter_relative": resume_parameters,
        "checkpoint_graph_to_eager_loss_relative": reverted_loss,
        "checkpoint_graph_to_eager_parameter_relative": reverted_parameters,
    }, sort_keys=True))
