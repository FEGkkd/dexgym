"""Measure shared Cube1 WM fitting on a saved physical Replay and RTX GPU."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import time

import torch

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph

from ..assets import load_object_asset
from ..cube1_reward_ab import shared_starts
from ..reference.cube1 import load_cube1_reference
from .config import load_teacher, make_learner_config, make_physical_env
from .evaluate import write_json
from .replay import CubeReplay, PhysicalReplayEnv
from .task_adapter import CubeTask
from .train import LIBRARY, TEACHER, WM_CODECS, file_hash


def timed(work):
    torch.cuda.synchronize()
    start = time.perf_counter()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    work()
    last.record()
    submitted = time.perf_counter()
    last.synchronize()
    return dict(wall_ms=(time.perf_counter() - start) * 1000,
                submission_ms=(submitted - start) * 1000, stream_elapsed_ms=first.elapsed_time(last))


def summary(values, steps):
    return {key: statistics.median(row[key] for row in values) / steps for key in values[0]}


def build(args):
    meta = json.loads(args.checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["checkpoint_sha256"] != file_hash(args.checkpoint):
        raise ValueError("Benchmark checkpoint hash differs from metadata")
    identity = meta["identity"]
    source_identity = meta.get("replay_source_identity", identity)
    scene = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(args.library, scene)
    if identity["reference_sha256"] != reference.sha256:
        raise ValueError("Benchmark reference differs from recorded physical data")
    starts = shared_starts(args.library / "rsi_qualification.json", reference)
    teacher, _ = load_teacher(args.teacher, reference, "cuda:0")
    physical = make_physical_env(scene, reference, starts, num_envs=identity["num_envs"], device="cuda:0")
    wrapper = PhysicalReplayEnv(physical)
    task = CubeTask(physical, engine_env=wrapper, teacher=teacher,
                    replay_factory=lambda capacity: CubeReplay(capacity, wrapper))
    codec = identity["learned_codec"]
    if codec in WM_CODECS:
        task.codec = WM_CODECS[codec](task.codec.geometry)
    cfg = make_learner_config(wm_batch=args.batch, wm_hidden=tuple(meta["learner"]["wm_hidden"]),
                              kinematic_loss_weight=meta["learner"]["kinematic_loss_weight"],
                              optimizer=meta["learner"]["optimizer"], profile_training=False)
    engine = SuperMimicEngine(task, cfg, args.output)
    engine.load(args.checkpoint)
    engine.buffer = CubeReplay.load(args.replay, wrapper, identity=source_identity)
    return engine, meta


def equivalence(engine, inputs, reload_checkpoint):
    graph = WorldModelGradientGraph(engine)
    before = {name: deepcopy(module.state_dict()) for name, module in engine.modules().items()}
    rng = torch.cuda.get_rng_state()
    graph_stats, gradient = graph(inputs[0])
    captured_wm_grad = tuple(value.clone() for value in gradient[0])
    torch.testing.assert_close(torch.cuda.get_rng_state(), rng, atol=0, rtol=0)
    for name, values in before.items():
        for key, value in engine.modules()[name].state_dict().items():
            torch.testing.assert_close(value, values[key], atol=0, rtol=0)
    eager_losses, eager_stats = engine.world_model_losses(inputs[0])
    eager_wm_grad = torch.autograd.grad(eager_losses[0], tuple(engine.wm.parameters()))
    # Release the eager backward graph before requesting any later capture.
    del eager_losses
    for key in eager_stats:
        torch.testing.assert_close(graph_stats[key], eager_stats[key], atol=2e-5, rtol=1e-5)
    for actual, expected in zip(captured_wm_grad, eager_wm_grad, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)
    old_loss = graph_stats["wm_loss"].clone()
    graph(inputs[1])
    torch.testing.assert_close(old_loss, graph_stats["wm_loss"], atol=0, rtol=0)
    initial = graph.graph
    old_weight = engine.wm.net[0].weight
    engine.wm.net[0].weight = torch.nn.Parameter(old_weight.detach().clone())
    graph(inputs[0])
    assert graph.graph is not initial, "Replaced parameter storage did not invalidate graph"
    engine.wm.net[0].weight = old_weight
    engine.wm_gradient_graph = graph
    engine.load(reload_checkpoint)
    assert graph.graph is None, "Checkpoint reload did not invalidate graph"

    def compare_state(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=2e-5)
        elif isinstance(left, dict):
            assert set(left) == set(right)
            for key in left:
                compare_state(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            for a, b in zip(left, right, strict=True):
                compare_state(a, b)
        else:
            assert left == right

    def updates(captured):
        engine.wm_gradient_graph = graph if captured else None
        engine.load(reload_checkpoint)
        steps = []
        for batch in inputs[:3]:
            engine.fit_world_model_batch(batch)
            steps.append(deepcopy({name: (engine.modules()[name].state_dict(),
                                         engine.optimizers[name].state_dict())
                                   for name in ("wm", "fail_head")}))
        return steps

    compare_state(updates(False), updates(True))
    engine.load(reload_checkpoint)
    engine.wm_gradient_graph = None
    return dict(forward=True, wm_gradients=True, capture_preserves_parameters_buffers_rng=True,
                old_output_survives_replay=True, stale_weight_address_recaptured=True,
                checkpoint_reload_invalidates=True, model_and_adam_equal_after_three_updates=True)


def benchmark_learner(args, engine, inputs):
    modes = tuple(args.modes)
    results = {}
    network = engine.wm.net
    for mode in modes:
        engine.wm_gradient_graph = None
        engine.wm.net = network
        engine.load(args.checkpoint)
        torch.cuda.reset_peak_memory_stats()
        if mode == "compile":
            engine.wm.net = torch.compile(network, mode="default")
        elif mode == "cuda_graph":
            engine.wm_gradient_graph = WorldModelGradientGraph(engine)
        cold = timed(lambda: engine.fit_world_model_batch(inputs[0]))
        samples = []
        for _ in range(3):
            samples.append(timed(lambda: [engine.fit_world_model_batch(row) for row in inputs[1:]]))
        results[mode] = dict(cold=cold, runs=samples, median_per_step_ms=summary(samples, args.steps),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(args.output / "learner_results.json", results)
    engine.wm_gradient_graph = None
    engine.wm.net = network
    engine.load(args.checkpoint)
    return results


def benchmark_collection(args, engine):
    # Discard the benchmark's rollout data. It is not part of any training split.
    buffer = engine.buffer
    del engine.buffer
    del buffer
    reports = {}
    for name, masked in (("eager", False), ("masked_normalization", True)):
        engine.masked_normalization = masked
        runs, counts = [], []
        for run in range(3):
            engine.load(args.checkpoint)
            engine.env.physical_env.rng.manual_seed(349 + run)
            engine.buffer = CubeReplay(args.collect_steps + 2, engine.env)
            engine.obs = engine.env.reset()[0]["policy"]
            before = engine.sim_steps
            runs.append(timed(lambda: engine.collect(args.collect_steps)))
            counts.append(engine.sim_steps - before)
        reports[name] = dict(runs=runs, physical_transition_counts=counts,
                             median_per_step_ms=summary(runs, args.collect_steps))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--collect-steps", type=int, default=16)
    parser.add_argument("--modes", nargs="+", choices=("eager", "compile", "cuda_graph"), default=("eager", "cuda_graph"))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    engine, meta = build(args)
    generator = torch.Generator(device=engine.device).manual_seed(1949)
    inputs = [engine.buffer.sample(args.batch, engine.cfg.wm_window, generator=generator)
              for _ in range(args.steps + 1)]
    report = dict(checkpoint_sha256=meta["checkpoint_sha256"], identity=meta["identity"],
                  torch=torch.__version__, device=torch.cuda.get_device_name(), batch=args.batch,
                  wm_window=engine.cfg.wm_window, learner_steps_per_run=args.steps, precision="FP32",
                  formal_actor_updates=0)
    report["learner"] = benchmark_learner(args, engine, inputs)
    if "cuda_graph" in args.modes:
        report["equivalence"] = equivalence(engine, inputs, args.checkpoint)
    if args.profile:
        with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA)) as profile:
            engine.fit_world_model_batch(inputs[0])
            torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.output / "eager_wm_trace.json"))
        (args.output / "eager_wm_profile.txt").write_text(
            profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), encoding="utf-8")
    write_json(args.output / "results.json", report)
    if args.collect_steps:
        report["collection"] = benchmark_collection(args, engine)
        write_json(args.output / "results.json", report)


if __name__ == "__main__":
    main()
